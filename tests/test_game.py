import json
import re
from dataclasses import replace

import cv2
import numpy as np
import pytest
from PIL import Image
from test_buttons import draw_button
from test_compass import draw_compass
from test_sun import sky

from geoguessr_ai import game as game_module
from geoguessr_ai.buttons import button_region
from geoguessr_ai.camera import Camera
from geoguessr_ai.clock import NOTICE_WIDTH, notice_region, timer_region
from geoguessr_ai.config import Layout, Point, Region
from geoguessr_ai.game import BotSettings, OpenGuessrBot
from geoguessr_ai.knowledge.text import TextLine
from geoguessr_ai.mapcal import MapNotFound, MapProjection
from geoguessr_ai.minimap import Placement
from geoguessr_ai.model.predictor import Guess
from geoguessr_ai.ocr import Word
from geoguessr_ai.result import Answer, Reading, result_region

LAYOUT = Layout(
    view=Region(0, 100, 1600, 700),
    map_hover=Point(1800, 950),
    map_region=Region(1000, 300, 845, 633),
    guess_button=Point(1800, 1040),
    continue_button=Point(960, 1040),
)
DESKTOP = Region(0, 0, 2000, 1200)
LAGOS = (6.45, 3.39)


class FakeScreen:
    """Street View that stays black for the first ``blank_grabs`` looks, and is still blurred,
    its tiles loading, in the looks numbered in ``loading`` (from 1). No compass shows."""

    def __init__(self, blank_grabs=0, loading=()):
        self.blank_grabs, self.grabs, self.loading = blank_grabs, 0, set(loading)

    def virtual_desktop(self):
        return DESKTOP

    def grab(self, region):
        if region.left != LAYOUT.view.left:  # where the compass would be
            return Image.new("RGB", (region.width, region.height), (90, 110, 70))
        self.grabs += 1
        if self.blank_grabs:
            self.blank_grabs -= 1
            return Image.new("RGB", (region.width, region.height))
        if self.grabs in self.loading:  # light and dark, but no detail yet
            ramp = np.linspace(0, 255, region.width).astype(np.uint8)
            return Image.fromarray(np.tile(ramp, (region.height, 1))).convert("RGB")
        rng = np.random.default_rng(self.grabs)  # grey, so no blue sky to look up at
        noise = rng.integers(0, 256, (region.height, region.width, 1)).repeat(3, axis=2)
        return Image.fromarray(noise.astype(np.uint8))


class CornerSlam(Exception):
    """Stands in for what pyautogui raises when the mouse is slammed into a screen corner."""


class FakeControls:
    failsafe = CornerSlam

    def __init__(self, slam_on_click=None):
        self.clicks, self.drags, self.keys = [], [], []
        self.slam_on_click = slam_on_click

    def sleep(self, seconds):
        pass

    def press(self, key):
        self.keys.append(key)

    def reload(self):
        self.keys.append("reload")

    def move(self, p):
        pass

    def leave(self, p):
        self.move(p)

    def click(self, p):
        if self.slam_on_click is not None and len(self.clicks) == self.slam_on_click:
            raise CornerSlam("mouse in a corner")
        self.clicks.append(p)

    def drag(self, start, dx, dy=0):
        self.drags.append((start, dx, dy))


class TurningStreetView(FakeScreen, FakeControls):
    """Street View with Google's compass: pressing it faces north and levels the camera, its
    arrow turns 90 degrees and keeps the tilt, and dragging straight down tilts the camera up.
    The sun shows when facing ``sun_heading``: low in a level view, or with ``sun_high`` only
    once tilted up. With ``clear``, blue sky shows all round. The presses numbered in
    ``ignored`` (counting from 1) do nothing, as when Street View is busy."""

    def __init__(self, sun_heading=None, ignored=(), sun_high=False, clear=False):
        FakeScreen.__init__(self)
        FakeControls.__init__(self)
        self.heading, self.sun_heading, self.sun_high = 260.0, sun_heading, sun_high
        self.clear, self.looking_up = clear, False
        self.ignored, self.presses = set(ignored), 0

    def grab(self, region):
        if region.left != LAYOUT.view.left and region.height >= 420:
            self.compass_at = Point(region.left + 90, region.top + 355)
            rgb = np.full((region.height, region.width, 3), (90, 110, 70), np.uint8)
            rgb[300:420, :160] = draw_compass(self.heading)
            return Image.fromarray(rgb)
        sun = self.heading == self.sun_heading and self.looking_up == self.sun_high
        if not (sun or self.clear):
            return super().grab(region)
        if not sun:
            picture = sky()
        elif self.sun_high:  # glaring in the middle of the view
            picture = sky(sun_at=(700, 250), sun_radius=40, glow=90, ground=1.0)
        else:
            picture = sky(sun_at=(700, 150))
        rgb = np.full((region.height, region.width, 3), (70, 110, 60), np.uint8)
        rows = min(region.height, LAYOUT.view.height)
        rgb[:rows] = cv2.resize(picture, (region.width, LAYOUT.view.height))[:rows]
        return Image.fromarray(rgb)

    def drag(self, start, dx, dy=0):
        super().drag(start, dx, dy)
        if dx == 0 and dy:
            self.looking_up = dy > 0

    def click(self, p):
        super().click(p)
        self.presses += 1
        if self.presses in self.ignored:
            return
        if abs(p.x - self.compass_at.x) <= 3 and abs(p.y - self.compass_at.y) <= 3:
            self.heading, self.looking_up = 0.0, False
        elif self.compass_at.x + 15 < p.x < self.compass_at.x + 40:
            self.heading = (self.heading // 90 + 1) * 90 % 360  # on to the next quarter


class FakePredictor:
    """Guesses Lagos, expecting each of ``expected`` points in turn, then the last again."""

    def __init__(self, expected=(3000.0,)):
        self.view_counts, self.evidence, self.expected = [], [], list(expected)
        self.quick = []

    def predict(self, images, evidence=None, quick=False):
        self.view_counts.append(len(images))
        self.quick.append(quick)
        self.evidence.append(evidence)
        expected = self.expected.pop(0) if len(self.expected) > 1 else self.expected[0]
        return Guess(*LAGOS, expected_score=expected, top_cells=[], countries=[("NG", 0.8)])


class FakeGuessMap:
    """Stands in for the minimap, which has its own tests."""

    def __init__(self, screen, controls, region, hover, **settings):
        self.controls, self.region, self.guesses, self.scale = controls, region, [], 1.5
        self.early, self.unread = [], None

    def place(self, lat, lon, tries=2, quick=False):
        if quick:
            self.early.append((lat, lon))
        else:
            self.guesses.append((lat, lon))
        click = self.region.to_screen(400, 300)
        self.controls.click(click)
        image = Image.new("RGB", (self.region.width, self.region.height))
        projection = MapProjection(1600, -70, -260)
        return Placement(lat + 0.01, lon, click, image, projection, (400.0, 300.0), True)


class FakeSignReader:
    """Reads one Portuguese street sign among the scenes it is shown, and a road's name from
    above among ground views, which it's shown with a lower bar for finding text."""

    def __init__(self, *args, **kwargs):
        self.scenes, self.grounds = [], []

    def read(self, images, min_box_score=None):
        if min_box_score is not None:
            self.grounds.extend(image.size for image in images)
            return [TextLine("Avenida Paulista", "latin", 0.9)] if images else []
        self.scenes.extend(image.size for image in images)
        return [TextLine("Rua Augusta 12", "latin", 0.93)]

    def words(self, image):
        """On the result screen's row of buttons, Continue, 700 pixels from its left."""
        return [Word("Continue", Region(670, image.height // 2 - 10, 60, 20))]


class FakeReader:
    """Stands in for the result-screen reader, which has its own tests."""

    def __init__(self, screen, controls, region, **settings):
        self.region, self.placed, self.scale = region, [], None

    def read(self, lat, lon):
        self.placed.append((lat, lon))
        return Reading(Answer(6.52, 3.38, zoom_outs=2), screenshot=Image.new("RGB", (40, 20)))


@pytest.fixture(autouse=True)
def fakes(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # games saved to the default runs folder go here, not the repo's
    monkeypatch.setattr(game_module, "GuessMap", FakeGuessMap)
    monkeypatch.setattr(game_module, "SignReader", FakeSignReader)


class StickyGuess(FakeScreen, FakeControls):
    """A game where the first ``ignored`` presses of Guess don't take: until one does, the
    button stays red, with the pin down."""

    def __init__(self, ignored):
        FakeScreen.__init__(self)
        FakeControls.__init__(self)
        self.ignored, self.guessed = ignored, False

    def click(self, p):
        super().click(p)
        if p == LAYOUT.guess_button:
            self.guessed = self.clicks.count(p) > self.ignored

    def grab(self, region):
        if region.contains(LAYOUT.guess_button) and region.width < 200 and not self.guessed:
            return Image.new("RGB", (region.width, region.height), (230, 20, 25))
        return super().grab(region)


@pytest.mark.parametrize("ignored", [0, 1, 2])
def test_a_guess_press_that_doesnt_take_is_pressed_again(tmp_path, monkeypatch, ignored):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    game = StickyGuess(ignored)
    settings = BotSettings(rounds=1, views=4, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, game, game).play()

    assert game.clicks.count(LAYOUT.guess_button) == ignored + 1
    assert game.clicks[-1] == LAYOUT.continue_button


def test_round_looks_around_places_pin_reads_answer_and_advances(tmp_path, monkeypatch):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    controls, predictor = FakeControls(), FakePredictor()
    settings = BotSettings(rounds=2, views=4, debug_dir=tmp_path)
    bot = OpenGuessrBot(LAYOUT, predictor, settings, FakeScreen(), controls)

    bot.play()

    assert predictor.view_counts == [4, 4]
    assert len(controls.drags) == 6 and all(dx < 0 for _, dx, _ in controls.drags)  # no compass
    assert bot.guess_map.guesses == [LAGOS, LAGOS]
    assert controls.clicks[1:3] == [LAYOUT.guess_button, LAYOUT.continue_button]

    assert bot.reader.region == result_region(LAYOUT)
    assert bot.reader.placed[0] == pytest.approx((6.46, 3.39))  # where the pin really went
    assert bot.reader.scale == 1.5  # the minimap already showed how big pins are drawn
    folder = next(tmp_path.glob("*/round_01"))
    saved = json.loads((folder / "round.json").read_text(encoding="utf-8"))
    assert saved["guess"]["lat"] == 6.45 and saved["headings"] == [None] * 4
    assert (saved["placed"]["lat"], saved["placed"]["lon"]) == pytest.approx((6.46, 3.39))
    assert saved["answer"] == {
        "lat": 6.52,
        "lon": 3.38,
        "zoom_outs": 2,
        "rough": False,
        "zoom_ins": 0,
    }
    assert saved["pin_seen"] is True
    assert (folder / "result.png").exists() and (folder / "map.png").exists()
    assert Image.open(folder / "view_0.jpg").size == (1600, 700)


def test_says_how_far_off_each_guess_was_and_how_they_went_all_told(monkeypatch, capsys):
    answers = iter([(6.52, 3.38), (6.37, 2.39)])  # Lagos, then Cotonou, across the border

    class Reader(FakeReader):
        def read(self, lat, lon):
            return Reading(Answer(*next(answers), zoom_outs=0))

    monkeypatch.setattr(game_module, "ResultReader", Reader)
    settings = BotSettings(rounds=2, debug_dir=None)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), FakeControls()).play()

    out = capsys.readouterr().out
    assert re.search(r"in NG: our pin at [\d.]+, [\d.]+ was 7 km away, the right country", out)
    assert re.search(r"in BJ: our pin at [\d.]+, [\d.]+ was 111 km away, guessed NG", out)
    assert "2 rounds with the answer read: on average 59 km off" in out
    assert "the right country in 50% (1 of 2)" in out


def test_turns_north_east_south_and_west_with_the_compass():
    street_view = TurningStreetView()
    settings = BotSettings(rounds=1, views=4, record_answers=False, debug_dir=None)

    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, street_view, street_view)
    look = bot.look_around()

    assert [round(h) % 360 for h in look.headings] == [0, 90, 180, 270]
    assert len(look.views) == 4
    assert look.scenes[0].size == (1600, 860)  # the view plus the road below it


def test_looks_down_at_the_road_all_the_way_round_then_levels_the_camera(tmp_path):
    street_view = TurningStreetView()
    settings = BotSettings(
        rounds=1, record_answers=False, read_text=False, look_down=True, debug_dir=tmp_path
    )

    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, street_view, street_view)
    bot.play()

    tilts = [(start, dy) for start, dx, dy in street_view.drags if dx == 0]
    assert tilts and all(dy < 0 for _, dy in tilts)  # dragging up the screen looks down
    assert all(LAYOUT.view.contains(start) for start, _ in tilts)
    folder = next(tmp_path.glob("*/round_01"))
    saved = json.loads((folder / "round.json").read_text(encoding="utf-8"))
    assert [round(h) % 360 for h in saved["down_headings"]] == [0, 90, 180, 270]
    assert (folder / "down_3.jpg").exists()
    assert street_view.heading == 0  # the compass pressed at the end, which levels the camera


@pytest.mark.parametrize("ignored", [(1,), (3,), (1, 2)])
def test_presses_the_compass_again_when_street_view_ignores_it(ignored):
    street_view = TurningStreetView(ignored=ignored)
    settings = BotSettings(rounds=1, record_answers=False, look_down=False, debug_dir=None)

    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, street_view, street_view)
    look = bot.look_around()

    assert [round(h) % 360 for h in look.headings] == [0, 90, 180, 270]
    assert street_view.presses == 4 + len(ignored)


def test_walks_on_and_looks_again_when_unsure(tmp_path):
    controls, predictor = FakeControls(), FakePredictor(expected=(900.0, 3100.0))
    settings = BotSettings(rounds=1, record_answers=False, debug_dir=tmp_path)

    bot = OpenGuessrBot(LAYOUT, predictor, settings, FakeScreen(), controls)
    bot.play()

    assert controls.keys == ["up"] * settings.walk_steps
    sky = controls.clicks[0]  # gives Street View the keyboard
    assert LAYOUT.view.contains(sky) and sky.y < LAYOUT.view.top + LAYOUT.view.height // 10
    assert predictor.view_counts == [4, 8]  # the guess uses both spots
    assert len(bot.signs.scenes) == 4 + 4  # only the new spot's views: the first's were read
    saved = json.loads(next(tmp_path.glob("*/round_01/round.json")).read_text(encoding="utf-8"))
    assert saved["walked"] is True and len(saved["headings"]) == 8
    assert saved["walks"] == 1 and saved["expected_each_look"] == [900.0, 3100.0]


@pytest.mark.parametrize(
    "expected,looks",
    [
        ((600.0, 800.0, 2000.0), 3),  # still very unsure after walking: walks on once more
        ((600.0, 800.0, 700.0, 650.0), 3),  # but not a third time
        ((2400.0, 2300.0), 2),  # unsure, but not very unsure after walking
    ],
)
def test_walks_on_once_more_when_still_very_unsure(tmp_path, expected, looks):
    controls, predictor = FakeControls(), FakePredictor(expected=expected)
    settings = BotSettings(rounds=1, record_answers=False, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, predictor, settings, FakeScreen(), controls).play()

    assert predictor.view_counts == [4 * n for n in range(1, looks + 1)]
    assert controls.keys == ["up"] * settings.walk_steps * (looks - 1)
    saved = json.loads(next(tmp_path.glob("*/round_01/round.json")).read_text(encoding="utf-8"))
    assert saved["walks"] == looks - 1 and saved["expected_each_look"] == list(expected[:looks])


def test_sure_rounds_and_dry_runs_dont_walk():
    for settings, expected in (
        (BotSettings(rounds=1, record_answers=False, debug_dir=None), 2800.0),
        (BotSettings(rounds=1, dry_run=True, debug_dir=None), 900.0),
        (BotSettings(rounds=1, record_answers=False, walk_below=0.0, debug_dir=None), 600.0),
    ):
        controls = FakeControls()
        OpenGuessrBot(LAYOUT, FakePredictor((expected,)), settings, FakeScreen(), controls).play()
        assert not controls.keys


def test_a_sun_to_the_south_hints_at_the_northern_hemisphere():
    street_view = TurningStreetView(sun_heading=180.0)
    settings = BotSettings(rounds=1, record_answers=False, read_text=False, debug_dir=None)
    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, street_view, street_view)

    evidence, _ = bot.notice(bot.look_around())

    assert any(note.startswith("sun to the south") for note in evidence.notes)
    assert evidence.latitude(45) > 3 * evidence.latitude(-35)


@pytest.mark.parametrize("dry_run", [False, True])
def test_under_nmpz_it_guesses_from_one_view_and_leaves_street_view_alone(tmp_path, dry_run):
    street_view = TurningStreetView(clear=True)  # blue sky: would look up, given the chance
    predictor = FakePredictor(expected=(900.0,))  # unsure: would walk on, given the chance
    settings = BotSettings(
        rounds=1, nmpz=True, record_answers=False, dry_run=dry_run, debug_dir=tmp_path
    )

    bot = OpenGuessrBot(LAYOUT, predictor, settings, street_view, street_view)
    bot.play()

    assert predictor.view_counts == [1]
    assert street_view.drags == [] and street_view.keys == []
    assert street_view.heading == 260.0  # the compass read, but not pressed
    pin = LAYOUT.map_region.to_screen(400, 300)
    assert all(c in (pin, LAYOUT.guess_button, LAYOUT.continue_button) for c in street_view.clicks)
    saved = json.loads(next(tmp_path.glob("*/round_01/round.json")).read_text(encoding="utf-8"))
    assert saved["nmpz"] is True and saved["walked"] is False
    assert saved["headings"] == [pytest.approx(260.0, abs=5.0)] and saved["up_headings"] == []
    assert len(bot.signs.scenes) == 1  # still reads what the view shows


def test_in_speed_mode_it_guesses_quickly_from_one_view(tmp_path):
    street_view = TurningStreetView(clear=True)  # blue sky: would look up, given the chance
    predictor = FakePredictor(expected=(900.0,))  # unsure: would walk on, given the chance
    settings = BotSettings(rounds=1, speed=True, record_answers=False, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, predictor, settings, street_view, street_view).play()

    assert predictor.view_counts == [1] and predictor.quick == [True]
    assert street_view.drags == [] and street_view.keys == []
    saved = json.loads(next(tmp_path.glob("*/round_01/round.json")).read_text(encoding="utf-8"))
    assert saved["speed"] is True and saved["walked"] is False


def test_collecting_it_looks_around_saves_and_never_walks(tmp_path):
    street_view = TurningStreetView(clear=True)  # blue sky: would look up, given the chance
    predictor = FakePredictor(expected=(0.0,))  # as unsure as can be: would walk on, otherwise
    settings = BotSettings(
        rounds=1,
        collect=True,
        read_text=False,
        look_up=False,
        record_answers=False,
        debug_dir=tmp_path,
    )

    OpenGuessrBot(LAYOUT, predictor, settings, street_view, street_view).play()

    assert predictor.view_counts == [4] and street_view.keys == []
    folder = next(tmp_path.glob("*/round_01"))
    assert len(list(folder.glob("view_*.jpg"))) == 4 and not list(folder.glob("up_*.jpg"))
    saved = json.loads((folder / "round.json").read_text(encoding="utf-8"))
    assert saved["collect"] is True and saved["walked"] is False


def test_under_nmpz_with_no_compass_to_read_it_still_looks(tmp_path):
    controls, predictor = FakeControls(), FakePredictor()
    settings = BotSettings(rounds=1, nmpz=True, record_answers=False, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, predictor, settings, FakeScreen(), controls).play()

    assert predictor.view_counts == [1] and controls.drags == []
    saved = json.loads(next(tmp_path.glob("*/round_01/round.json")).read_text(encoding="utf-8"))
    assert saved["headings"] == [None]


def test_looks_up_at_a_clear_sky_and_finds_the_sun(tmp_path):
    street_view = TurningStreetView(sun_heading=90.0, sun_high=True, clear=True)
    settings = BotSettings(rounds=1, record_answers=False, read_text=False, debug_dir=tmp_path)
    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, street_view, street_view)

    look = bot.look_around()

    ups = [(start, dy) for start, dx, dy in street_view.drags if dx == 0]
    assert ups and all(dy > 0 and LAYOUT.view.contains(start) for start, dy in ups)
    assert [round(h) for h in look.up_headings] == [0, 90]  # stopped once it saw the sun
    assert look.up_pitches[0] == pytest.approx(45, abs=5)
    assert not street_view.looking_up and street_view.heading == 0  # levelled again
    evidence, _ = bot.notice(look)
    note = next(note for note in evidence.notes if note.startswith("sun"))
    assert note.startswith("sun to the east") and "45 deg up" in note


def test_a_high_sun_to_the_north_hints_at_the_southern_hemisphere(tmp_path):
    street_view = TurningStreetView(sun_heading=0.0, sun_high=True, clear=True)
    predictor = FakePredictor()
    settings = BotSettings(rounds=1, record_answers=False, read_text=False, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, predictor, settings, street_view, street_view).play()

    evidence = predictor.evidence[0]
    assert evidence.latitude(-30) > 3 * evidence.latitude(45)
    folder = next(tmp_path.glob("*/round_01"))
    saved = json.loads((folder / "round.json").read_text(encoding="utf-8"))
    assert saved["up_headings"] == [0.0] and (folder / "up_0.jpg").exists()
    assert saved["camera"]["measured"] is False


@pytest.mark.parametrize("street_view, look_up", [(TurningStreetView, True), (None, False)])
def test_doesnt_look_up_under_grey_skies_or_when_told_not_to(street_view, look_up):
    street_view = street_view() if street_view else TurningStreetView(clear=True)
    settings = BotSettings(rounds=1, record_answers=False, look_up=look_up, debug_dir=None)

    look = OpenGuessrBot(LAYOUT, FakePredictor(), settings, street_view, street_view).look_around()

    assert not look.up_views and not any(dx == 0 for _, dx, _ in street_view.drags)


def test_measures_the_camera_once_by_dragging_sideways(monkeypatch):
    measured = Camera(700.0, 380.0, 500.0, measured=True)
    calls = []

    def fake_measure(before, after, view, guess):
        calls.append(guess)
        return None if len(calls) == 1 else (measured, 30.0)

    monkeypatch.setattr(game_module, "measure", fake_measure)
    street_view = TurningStreetView()
    settings = BotSettings(rounds=4, record_answers=False, read_text=False, debug_dir=None)

    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, street_view, street_view)
    bot.play()

    assert len(calls) == 2 and bot.camera == measured  # tried again after failing once
    sideways = [(start, dx) for start, dx, dy in street_view.drags if dy == 0]
    assert len(sideways) == 2 and all(dx < 0 and LAYOUT.view.contains(s) for s, dx in sideways)


def test_reads_road_names_from_above_once_the_camera_is_measured(monkeypatch):
    measured = Camera(800.0, 400.0, 600.0, measured=True)
    monkeypatch.setattr(game_module, "measure", lambda *args: (measured, 30.0))
    street_view = TurningStreetView()
    settings = BotSettings(rounds=1, record_answers=False, debug_dir=None)
    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, street_view, street_view)

    evidence, lines = bot.notice(bot.look_around())

    assert len(bot.signs.grounds) == 4  # the road round the car in each view, from above
    assert "Avenida Paulista" in [line.text for line in lines]
    assert any(note.startswith("Portuguese") for note in evidence.notes)


def test_signs_become_clues_for_the_model(tmp_path):
    predictor = FakePredictor()
    settings = BotSettings(rounds=1, record_answers=False, debug_dir=tmp_path)

    bot = OpenGuessrBot(LAYOUT, predictor, settings, FakeScreen(), FakeControls())
    bot.play()

    evidence = predictor.evidence[0]
    assert any(note.startswith("Portuguese") for note in evidence.notes)
    assert len(bot.signs.scenes) == 4
    saved = json.loads(next(tmp_path.glob("*/round_01/round.json")).read_text(encoding="utf-8"))
    assert saved["clues"] == evidence.notes and saved["text"][0]["text"] == "Rua Augusta 12"


def test_unreadable_answer_is_saved_as_missing(tmp_path, monkeypatch):
    class BlindReader(FakeReader):
        def read(self, lat, lon):
            shot = Image.new("RGB", (40, 20))
            return Reading(None, "couldn't see the flag on the result map", shot, [shot] * 2)

    monkeypatch.setattr(game_module, "ResultReader", BlindReader)
    controls = FakeControls()
    settings = BotSettings(rounds=1, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), controls).play()

    folder = next(tmp_path.glob("*/round_01"))
    saved = json.loads((folder / "round.json").read_text(encoding="utf-8"))
    assert saved["answer"] is None and "flag" in saved["answer_problem"]
    shots = sorted(path.name for path in folder.glob("result*.png"))
    assert shots == ["result.png", "result_out_1.png", "result_out_2.png"]  # to see why
    assert controls.clicks[-1] == LAYOUT.continue_button


class CoveredContinue(FakeScreen):
    """An advert covers the Continue button for the first ``covered_grabs`` looks at it."""

    def __init__(self, covered_grabs):
        super().__init__()
        self.covered_grabs = covered_grabs

    def grab(self, region):
        if region != button_region(LAYOUT.continue_button):
            return super().grab(region)
        if self.covered_grabs:
            self.covered_grabs -= 1
            return Image.new("RGB", (region.width, region.height), "white")
        return draw_button()


def test_waits_for_an_advert_to_uncover_continue():
    controls, screen = FakeControls(), CoveredContinue(covered_grabs=3)
    settings = BotSettings(rounds=1, record_answers=False, read_text=False, debug_dir=None)

    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, screen, controls, draw_button())
    bot.play()

    assert controls.clicks[-1] == LAYOUT.continue_button and screen.covered_grabs == 0


def test_stops_rather_than_click_an_advert_covering_continue(tmp_path, capsys):
    controls, screen = FakeControls(), CoveredContinue(covered_grabs=10**6)
    settings = BotSettings(rounds=3, record_answers=False, read_text=False, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, screen, controls, draw_button()).play()

    assert LAYOUT.continue_button not in controls.clicks
    assert "Continue button stayed covered" in capsys.readouterr().out
    assert [p.name for p in tmp_path.glob("*/round_*")] == ["round_01"]
    assert next(tmp_path.glob("*/round_01/continue_blocked.png")).exists()


def test_looks_closer_for_continue_when_the_whole_row_reads_wrong(monkeypatch):
    desk = FakeScreen().virtual_desktop()

    class ReadsItCloser(FakeSignReader):
        def words(self, image):
            if image.width > desk.width // 2 + 1:
                return []
            return [Word("Continue D", Region(100, 10, 60, 20))]

    monkeypatch.setattr(game_module, "SignReader", ReadsItCloser)
    settings = BotSettings(rounds=1, record_answers=False, read_text=False, debug_dir=None)
    layout = replace(LAYOUT, continue_button=None)

    bot = OpenGuessrBot(layout, FakePredictor(), settings, FakeScreen(), FakeControls())
    bot.play()

    assert bot.layout.continue_button.x == desk.left + desk.width // 2 + 130


def test_keeps_what_it_saw_when_it_cant_find_continue(monkeypatch, tmp_path, capsys):
    class NeverReadsIt(FakeSignReader):
        def words(self, image):
            return []

    monkeypatch.setattr(game_module, "SignReader", NeverReadsIt)
    settings = BotSettings(
        rounds=2, record_answers=False, read_text=False, debug_dir=tmp_path, continue_timeout=2.0
    )
    layout = replace(LAYOUT, continue_button=None)

    OpenGuessrBot(layout, FakePredictor(), settings, FakeScreen(), FakeControls()).play()

    assert "couldn't find the Continue button" in capsys.readouterr().out
    assert next(tmp_path.glob("*/round_01/continue_not_found.png")).exists()


def test_plays_on_with_the_disk_full(monkeypatch, tmp_path, capsys):
    def no_room(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    monkeypatch.setattr(OpenGuessrBot, "_save_round", staticmethod(no_room))
    monkeypatch.setattr(OpenGuessrBot, "_save_reading", staticmethod(no_room))
    controls = FakeControls()
    settings = BotSettings(rounds=2, views=4, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), controls).play()

    assert controls.clicks.count(LAYOUT.guess_button) == 2
    assert controls.clicks.count(LAYOUT.continue_button) == 2
    assert "couldn't save to disk, playing on" in capsys.readouterr().out


def test_a_corner_slam_ends_the_run_like_the_stop_key(tmp_path, capsys):
    controls = FakeControls(slam_on_click=3)  # part-way into the second round
    settings = BotSettings(rounds=3, record_answers=False, read_text=False, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), controls).play()

    assert "screen corner" in capsys.readouterr().out  # and no traceback: learning still follows
    assert [p.name for p in tmp_path.glob("*/round_*")] == ["round_01"]


def test_waits_for_street_view_to_stop_being_black():
    screen = FakeScreen(blank_grabs=3)
    settings = BotSettings(rounds=1, views=4, dry_run=True, debug_dir=None)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, screen, FakeControls()).play()

    assert screen.grabs == 3 + 1 + 4  # three black frames, the first good one, four views


def test_waits_for_each_view_to_finish_loading():
    screen, predictor = FakeScreen(loading={2, 3}), FakePredictor()
    settings = BotSettings(rounds=1, views=4, dry_run=True, debug_dir=None)

    OpenGuessrBot(LAYOUT, predictor, settings, screen, FakeControls()).play()

    assert screen.grabs == 1 + 2 + 4  # Street View drawn, the first view twice still blurred
    assert predictor.view_counts == [4]


def test_a_view_that_never_loads_isnt_shown_to_the_model(tmp_path):
    screen, predictor = FakeScreen(loading=range(3, 10)), FakePredictor()
    settings = BotSettings(rounds=1, views=4, record_answers=False, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, predictor, settings, screen, FakeControls()).play()

    assert predictor.view_counts == [3]  # the second view stayed blurred for three seconds
    saved = json.loads(next(tmp_path.glob("*/round_01/round.json")).read_text(encoding="utf-8"))
    assert saved["undrawn_views"] == [1] and len(saved["headings"]) == 4


def test_dry_run_plays_one_round_without_continuing():
    controls = FakeControls()
    settings = BotSettings(rounds=5, dry_run=True, debug_dir=None)
    OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), controls).play()
    assert controls.clicks[-1] == LAYOUT.guess_button
    assert LAYOUT.continue_button not in controls.clicks


def test_says_why_it_stopped_when_the_map_cant_be_read(capsys):
    controls = FakeControls()
    bot = OpenGuessrBot(LAYOUT, FakePredictor(), BotSettings(rounds=2), FakeScreen(), controls)

    def unreadable(lat, lon):
        raise MapNotFound("Couldn't read the map: no coastline found")

    bot.guess_map.place = unreadable
    bot.play()

    assert "Stopped: Couldn't read the map" in capsys.readouterr().out
    assert LAYOUT.guess_button not in controls.clicks


PARTY = Layout(
    view=LAYOUT.view,
    map_hover=LAYOUT.map_hover,
    map_region=LAYOUT.map_region,
    guess_button=LAYOUT.guess_button,
    continue_button=None,  # the host presses it
    timer=Point(1800, 960),
    covered=(Region(0, 600, 300, 200),),  # the chat box
    party=True,
)


class MultiplayerRoom(TurningStreetView):
    """A multiplayer room. The host starts a round ``lobby`` seconds in, and the next one
    ``results`` seconds after each ends, ``rounds`` in all. Each lasts ``length`` seconds, or
    until everyone has guessed: the others do ``others_guess`` seconds in, which in a ``duel``
    cuts the time left to 15 seconds and says so over Street View for ``notice`` seconds. The
    compass shows only during rounds, and every click, look and second waited passes time."""

    notice = 3.0

    def __init__(self, rounds=2, length=60.0, others_guess=20.0, duel=False, results=8.0):
        super().__init__()
        self.t, self.length, self.others_guess, self.duel = 0.0, length, others_guess, duel
        self.results, self.rounds_left = results, rounds
        self.phase, self.phase_ends = "lobby", 2.0
        self.locked = []  # seconds into each round we locked in, or None
        self.idle_clicks = []  # clicks while no round was on
        self.hides_after_pin, self.pinned = False, False  # the compass and the timer
        self.counted = []  # for each round, whether the game had a pin of ours when it ended
        self.red_for = 0.0  # the round's last seconds, when the game tints the screen red

    def now(self):
        return self.t

    def _pass(self, seconds):
        self.t += seconds
        if self.t > 3600:
            raise TimeoutError("the bot has waited an hour for a round that never came")
        while self._step():
            pass

    def _step(self):
        if self.phase in ("lobby", "results") and self.t >= self.phase_ends:
            if not self.rounds_left:
                self.phase = "standings"
                return False
            self.rounds_left -= 1
            self.phase, self.start, self.pinned = "round", self.phase_ends, False
            self.deadline, self.locked_at, self.others_in = self.start + self.length, None, False
            return True
        if self.phase != "round":
            return False
        if not self.others_in and self.t >= self.start + self.others_guess:
            self.others_in, self.guessed_at = True, self.t
            if self.duel:
                self.deadline = min(self.deadline, self.t + 15.0)
            return True
        if self.t >= self.deadline or (self.others_in and self.locked_at is not None):
            self.locked.append(self.locked_at)
            self.counted.append(self.pinned)
            self.phase, self.phase_ends = "results", self.t + self.results
            return True
        return False

    def notice_text(self):
        """What the game writes over the middle of Street View."""
        shows = self.duel and self.phase == "round" and self.others_in
        if shows and self.t < self.guessed_at + self.notice:
            return "A player has guessed Time reduced to max. 15s"
        return ""

    def timer_text(self):
        if self.phase != "round" or (self.hides_after_pin and self.pinned):
            return ""
        left = max(int(self.deadline - self.t), 0)
        return f"{left // 60:02d}:{left % 60:02d}"

    def sleep(self, seconds):
        self._pass(seconds)

    def move(self, p):
        self._pass(0.05)

    def press(self, key):
        super().press(key)
        self._pass(0.1)

    def drag(self, start, dx, dy=0):
        super().drag(start, dx, dy)
        self._pass(0.5)

    def click(self, p):
        if self.phase != "round":
            self.idle_clicks.append(p)
        super().click(p)
        if self.phase == "round" and p == PARTY.guess_button and self.locked_at is None:
            self.locked_at = self.t - self.start
        if self.phase == "round" and PARTY.map_region.contains(p):
            self.pinned = True
        self._pass(0.2)

    def grab(self, region):
        self._pass(0.02)
        if region == timer_region(PARTY.timer):  # what it says is in timer_text
            return Image.new("RGB", (region.width, region.height), (50, 52, 60))
        if region == notice_region(PARTY):  # and in notice_text
            return Image.new("RGB", (region.width, region.height), (120, 140, 160))
        tinted = self.phase == "round" and self.deadline - self.t < self.red_for
        hidden = self.phase != "round" or tinted or (self.hides_after_pin and self.pinned)
        if region.left != PARTY.view.left and hidden:  # no compass
            return Image.new("RGB", (region.width, region.height), (90, 110, 70))
        return super().grab(region)


class PartyReader(FakeReader):
    def read(self, lat, lon, crowded=False, abort=None):
        self.crowded, self.aborted = crowded, abort()
        return super().read(lat, lon)


@pytest.fixture
def party(monkeypatch):
    """Plays in a multiplayer room, reading its timer off what the room says is left."""

    def bot_in(room, predictor=None, **settings):
        class TimerReadingSigns(FakeSignReader):
            def read_line(self, image, whole=True):
                return room.notice_text() if image.width == NOTICE_WIDTH else room.timer_text()

            def words(self, image):
                if room.phase == "round":
                    return [Word("Guess", Region(240, 50, 60, 20))]
                return super().words(image)

        monkeypatch.setattr(game_module, "SignReader", TimerReadingSigns)
        monkeypatch.setattr(game_module, "ResultReader", PartyReader)
        rounds = room.rounds_left  # all the host will start
        settings = {"party": True, "rounds": rounds, "look_up": False, "debug_dir": None} | settings
        return OpenGuessrBot(
            PARTY, predictor or FakePredictor(), BotSettings(**settings), room, room
        )

    return bot_in


def test_plays_each_round_the_host_starts_and_waits_for_the_host_to_go_on(party, capsys):
    room = MultiplayerRoom(rounds=2, length=60.0, others_guess=5.0)
    bot = party(room)

    bot.play()

    assert len(room.locked) == 2 and all(at is not None and at < 60 for at in room.locked)
    assert room.idle_clicks == []  # nothing clicked on result screens: no Continue
    assert bot.guess_map.guesses == [LAGOS, LAGOS]
    assert bot.reader.crowded and not bot.reader.aborted  # other players' pins show too
    assert "60 s on the clock" not in capsys.readouterr().out  # read after the round loaded


def test_under_nmpz_a_room_still_gets_the_early_pin_and_the_answer_read(party):
    room = MultiplayerRoom(rounds=2, length=60.0, others_guess=5.0)
    predictor = FakePredictor(expected=(900.0,))  # unsure: would walk on, given the chance
    bot = party(room, predictor, nmpz=True)

    bot.play()

    assert len(room.locked) == 2 and all(at is not None and at < 60 for at in room.locked)
    assert predictor.view_counts == [1, 1, 1, 1]  # the pin down early, and with what else it saw
    assert room.drags == [] and room.keys == []
    assert bot.guess_map.early == [LAGOS, LAGOS] and bot.guess_map.guesses == [LAGOS, LAGOS]
    assert bot.reader.crowded


def test_in_speed_mode_a_room_gets_one_quick_guess_from_one_view(party):
    room = MultiplayerRoom(rounds=2, length=60.0, others_guess=5.0)
    predictor = FakePredictor(expected=(900.0,))  # unsure: would walk on, given the chance
    bot = party(room, predictor, speed=True)

    bot.play()

    assert len(room.locked) == 2 and all(at is not None and at < 60 for at in room.locked)
    assert predictor.view_counts == [1, 1] and predictor.quick == [True, True]
    assert room.drags == [] and room.keys == []
    assert bot.guess_map.early == [] and bot.guess_map.guesses == [LAGOS, LAGOS]


def test_hurries_when_little_time_is_left(party):
    room = MultiplayerRoom(rounds=1, length=12.0, others_guess=60.0)
    predictor = FakePredictor(expected=(1000.0,))  # unsure: would walk on, given time
    bot = party(room, predictor)

    bot.play()

    assert room.locked[0] is not None  # in time
    assert predictor.view_counts == [1, 1]  # for the pin down early, and with what else it saw
    assert bot.signs.scenes == [] and room.keys == []


def test_the_timer_shows_a_cut_whose_notice_was_missed(party, capsys):
    room = MultiplayerRoom(rounds=1, length=120.0, others_guess=9.0, duel=True)
    room.notice = 0.0  # gone before it was seen, as while the map was open
    predictor = FakePredictor(expected=(1000.0,))  # unsure: would walk on, given time
    bot = party(room, predictor)

    bot.play()

    out = capsys.readouterr().out  # cut while it looked round, two minutes down to 15 seconds
    assert "116 s on the clock" in out and "timer was cut to 1" in out
    assert room.locked[0] is not None and room.locked[0] < 9 + 15
    assert bot.signs.scenes == [] and room.keys == []  # no time to read signs or walk on


def reading_slowly(bot, room, seconds):
    """Make ``bot`` take ``seconds`` to read each picture, and another player guess in ``room``
    as it starts reading, unseen: its notice is gone before the bot looks for it."""
    room.notice, read = 0.0, bot.signs.read

    def read_slowly(images, min_box_score=None):
        if not room.others_in:
            room.others_guess = room.t - room.start
            room.sleep(0.0)  # they guess now, before the reading takes its time
        room.sleep(seconds * len(images))
        return read(images, min_box_score)

    bot.signs.read = read_slowly


def test_stops_reading_signs_once_the_timer_is_cut(party, capsys):
    room = MultiplayerRoom(rounds=1, length=120.0, others_guess=1000.0, duel=True)
    bot = party(room)
    reading_slowly(bot, room, seconds=4.0)

    bot.play()

    out = capsys.readouterr().out
    assert "timer was cut to 1" in out and "the round was cut short: no more reading" in out
    assert len(bot.signs.scenes) == 1  # then it guessed with what it had
    assert room.locked[0] is not None  # in time


def test_a_pin_down_early_counts_if_the_round_ends_while_it_reads_signs(party, capsys):
    room = MultiplayerRoom(rounds=1, length=120.0, others_guess=1000.0, duel=True)
    bot = party(room)
    reading_slowly(bot, room, seconds=20.0)  # longer than the 15 s the round is cut to

    bot.play()

    assert room.locked == [None] and room.idle_clicks == []  # nothing clicked on the result
    assert room.counted == [True]
    out = capsys.readouterr().out
    assert "pin down early" in out and "the round ended with the pin down, which counts" in out
    assert len(bot.signs.scenes) == 1
    assert bot.guess_map.early and bot.guess_map.guesses == []  # no time for a better one
    assert bot.reader.placed == [(bot.guess_map.early[0][0] + 0.01, bot.guess_map.early[0][1])]


def test_without_an_early_pin_a_round_that_ended_is_given_up(party, capsys):
    room = MultiplayerRoom(rounds=1, length=120.0, others_guess=1000.0, duel=True)
    bot = party(room)
    bot._early_pin = lambda look: None
    reading_slowly(bot, room, seconds=20.0)

    bot.play()

    assert room.locked == [None] and room.idle_clicks == [] and room.counted == [False]
    assert "the round ended before the bot could guess" in capsys.readouterr().out


def test_leaves_the_early_pin_when_too_short_of_time_to_place_it_with_care(party, capsys):
    room = MultiplayerRoom(rounds=1, length=120.0, others_guess=1000.0, duel=True)
    bot = party(room)
    bot.took["guess"] = 1000.0  # placing it with care would take longer than is left

    bot.play()

    assert "leaving the pin where it is" in capsys.readouterr().out
    assert bot.guess_map.early and bot.guess_map.guesses == []
    assert room.locked[0] is not None  # and locked in


def test_places_the_pin_with_care_after_the_early_one_given_time(party, capsys):
    room = MultiplayerRoom(rounds=1, length=120.0, others_guess=1000.0)
    bot = party(room)

    bot.play()

    assert "pin down early" in capsys.readouterr().out
    assert len(bot.guess_map.early) == 1 and len(bot.guess_map.guesses) == 1
    assert room.locked[0] is not None


def test_a_pin_it_cant_see_leaves_the_early_one_standing(party, capsys):
    room = MultiplayerRoom(rounds=1, length=120.0, others_guess=1000.0)
    bot = party(room)
    place = bot.guess_map.place

    def lost_with_care(lat, lon, tries=2, quick=False):
        placement = place(lat, lon, tries, quick)
        return placement if quick else replace(placement, confirmed=False)

    bot.guess_map.place = lost_with_care

    bot.play()

    assert "leaving it where it was" in capsys.readouterr().out
    assert bot.reader.placed == [(bot.guess_map.early[0][0] + 0.01, bot.guess_map.early[0][1])]


def test_stops_looking_round_as_soon_as_another_player_guesses(party, capsys):
    room = MultiplayerRoom(rounds=1, length=100.0, others_guess=6.0, duel=True)
    predictor = FakePredictor(expected=(1000.0,))  # unsure: would walk on, given time
    bot = party(room, predictor)

    bot.play()

    out = capsys.readouterr().out
    assert "another player guessed, leaving 1" in out  # seen while it said so, for 3 seconds
    assert predictor.view_counts[0] < 4 and room.keys == []  # stopped looking, didn't walk
    assert room.locked[0] is not None and room.locked[0] < 6 + 15


def test_keeps_the_signs_it_read_when_walking_on_leaves_no_time_to_read_again(party, tmp_path):
    room = MultiplayerRoom(rounds=1, length=120.0, others_guess=200.0)
    predictor = FakePredictor(expected=(1000.0, 1000.0, 3000.0))  # unsure: walks on once
    bot = party(room, predictor, debug_dir=tmp_path, record_answers=False)
    time_for, asked = bot._time_for, []

    def no_time_to_read_again(*steps):
        asked.append(steps)
        return time_for(*steps) and (steps != ("read",) or asked.count(("read",)) < 2)

    bot._time_for = no_time_to_read_again
    bot.play()

    assert room.keys and len(bot.signs.scenes) == 4  # walked on, but read only the first spot
    clued = predictor.evidence[-1].countries  # the sign read there still counts
    assert clued is not None and clued.max() > clued.min()
    saved = json.loads(next(tmp_path.glob("*/round_01/round.json")).read_text(encoding="utf-8"))
    assert saved["text"][0]["text"] == "Rua Augusta 12" and saved["short_of_time"] == ["read"]
    assert saved["party"] is True and saved["others_guessed"] is False
    assert 100 < saved["seconds_at_start"] <= 120 and 0 < saved["seconds_left_to_guess"] < 120


def test_saves_how_a_singleplayer_round_was_played(tmp_path):
    settings = BotSettings(rounds=1, record_answers=False, debug_dir=tmp_path)
    predictor = FakePredictor()
    predictor.source = "geoguessr.pt, saved 2026-10-02 23:07"

    OpenGuessrBot(LAYOUT, predictor, settings, FakeScreen(), FakeControls()).play()

    saved = json.loads(next(tmp_path.glob("*/round_01/round.json")).read_text(encoding="utf-8"))
    assert saved["party"] is False and saved["short_of_time"] == []
    assert saved["model"] == "geoguessr.pt, saved 2026-10-02 23:07"
    assert "seconds_at_start" not in saved  # no timer to read
    assert saved["expected_in"] == "openguessr points"


def test_gives_up_a_round_whose_time_runs_out_and_plays_the_next(party, capsys):
    room = MultiplayerRoom(rounds=2, length=5.0, others_guess=60.0)
    bot = party(room)
    bot.settings.round_load_wait = 4.5  # Street View took most of the round to load

    bot.play()

    assert room.locked[0] is None and "ended before the bot could guess" in capsys.readouterr().out
    assert PARTY.guess_button not in room.idle_clicks
    assert len(room.locked) == 2


def test_skips_a_round_whose_map_cant_be_read_and_plays_the_next(party, capsys):
    room = MultiplayerRoom(rounds=2, length=60.0, others_guess=90.0)
    bot = party(room)
    place, tries = bot.guess_map.place, []

    def unreadable_at_first(lat, lon, tries_=2, quick=False, **kwargs):
        tries.append((lat, lon))
        if len(tries) <= 2:  # something covered the map, for the early pin and the one after
            raise MapNotFound("Couldn't read the map: match score 0.31 is too low")
        return place(lat, lon, quick=quick)

    bot.guess_map.place = unreadable_at_first
    bot.play()

    assert room.locked[0] is None and room.locked[1] is not None  # played on
    assert "no guess this round: Couldn't read the map" in capsys.readouterr().out


class FailingPredictor(FakePredictor):
    """Fails in the rounds ``failing`` (counting from 1), as a bug might."""

    def __init__(self, failing):
        super().__init__()
        self.failing, self.rounds = failing, 0

    def predict(self, images, evidence=None, quick=False):
        if len(images) == 4:  # a new round's first look
            self.rounds += 1
        if self.rounds in self.failing:
            raise RuntimeError("something unforeseen")
        return super().predict(images, evidence, quick)


def test_a_round_that_goes_wrong_is_passed_over_for_the_next(party, capsys):
    room = MultiplayerRoom(rounds=2, length=60.0, others_guess=90.0)

    party(room, FailingPredictor(failing={1})).play()

    assert room.locked[0] is None and room.locked[1] is not None
    out = capsys.readouterr()
    assert "went wrong this round" in out.out and "something unforeseen" in out.err


def test_stops_on_an_error_that_comes_round_after_round(party):
    room = MultiplayerRoom(rounds=5, length=60.0, others_guess=90.0)

    with pytest.raises(RuntimeError, match="unforeseen"):
        party(room, FailingPredictor(failing=set(range(1, 6)))).play()

    assert len(room.locked) == 2  # the third round's error stopped it


def test_guesses_when_the_compass_hides_but_the_clock_leaves_time(party, capsys):
    room = MultiplayerRoom(rounds=1, length=60.0, others_guess=90.0)
    room.hides_after_pin = True  # neither the compass nor the timer can be seen

    party(room).play()

    assert room.locked_at is not None  # locked in, not given up
    assert "can't see the compass or the timer, but Guess shows" in capsys.readouterr().out


def test_waits_out_a_rounds_red_last_seconds_before_reading_the_answer(party):
    room = MultiplayerRoom(rounds=1, length=60.0, others_guess=90.0)
    room.red_for = 10.0  # the compass can't be seen then, but the timer still counts down
    bot = party(room, record_answers=True)
    phases, read = [], bot.reader.read

    def reading(*args, **kwargs):
        phases.append(room.phase)
        return read(*args, **kwargs)

    bot.reader.read = reading
    bot.play()

    assert room.locked[0] is not None and phases == ["results"]


def test_the_chat_box_is_blanked_out_of_what_the_bot_sees():
    street_view = TurningStreetView()
    settings = BotSettings(rounds=1, views=1, record_answers=False, debug_dir=None)
    bot = OpenGuessrBot(PARTY, FakePredictor(), settings, street_view, street_view)

    look = bot.look_around()

    chat = np.asarray(look.views[0])[500:700, 0:300]  # where it covers the view
    assert chat.std() == 0 and np.asarray(look.views[0])[500:700, 300:600].std() > 10


def test_the_model_sees_down_to_the_bottom_of_the_map_with_the_map_blurred():
    layout = replace(LAYOUT, minimap=Region(1610, 700, 235, 233))  # in the bottom right
    street_view = TurningStreetView()
    settings = BotSettings(rounds=1, views=1, record_answers=False, debug_dir=None)
    bot = OpenGuessrBot(layout, FakePredictor(), settings, street_view, street_view)

    look = bot.look_around()

    view = np.asarray(look.views[0])
    assert view.shape[:2] == (833, 1845)  # beside the map and down to its bottom, past 800
    assert view[600:, 1610:].std() < 3 and view[720:, :1500].std() > 50  # a smudge, not noise
    assert look.scenes[0].size == (1600, 860)  # what's read: as before


def test_uses_a_sign_reader_loaded_before_the_round(monkeypatch):
    def slow_to_load(*args, **kwargs):
        raise AssertionError("loaded again, in the round's time")

    monkeypatch.setattr(game_module, "SignReader", slow_to_load)
    street_view, signs = TurningStreetView(), FakeSignReader()
    settings = BotSettings(rounds=1, views=1, record_answers=False, debug_dir=None)

    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, street_view, street_view, signs=signs)

    assert bot.signs is signs


def test_plays_without_reading_signs_if_the_reader_cant_be_downloaded(monkeypatch, capsys):
    def cant():
        raise ConnectionError("Couldn't download the sign reader.")

    monkeypatch.setattr(game_module, "SignReader", cant)

    assert game_module.load_sign_reader() is None
    assert "Not reading signs: Couldn't download" in capsys.readouterr().out


def test_two_games_begun_in_the_same_second_are_saved_apart(tmp_path):
    first = game_module._new_folder(tmp_path / "runs", "20261129-120000")
    second = game_module._new_folder(tmp_path / "runs", "20261129-120000")

    assert first.name == "20261129-120000" and second.name == "20261129-120000-2"
    assert first.is_dir() and second.is_dir()


def _start_page(monkeypatch, game_shows_after=3):
    """The page loaded afresh: OpenGuessr's start page, where World starts a game that shows its
    Guess button some looks later. Until then, a game shows. Each start is listed in what it
    gives back."""
    from geoguessr_ai import join

    started, looks = [], [game_shows_after]  # looks since the last start

    def start_solo(screen, controls, read_words):
        started.append(1)
        looks[0] = 0
        return True

    def still_there(screen, read_words, layout):
        looks[0] += 1
        return looks[0] >= game_shows_after

    monkeypatch.setattr(join, "start_solo", start_solo)
    monkeypatch.setattr(game_module, "still_there", still_there)
    monkeypatch.setattr(OpenGuessrBot, "_read_words", lambda self: lambda image: [])
    return started


def test_loads_the_page_afresh_every_so_often_and_starts_a_game_again(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    started = _start_page(monkeypatch)
    controls = FakeControls()
    settings = BotSettings(rounds=5, views=4, debug_dir=tmp_path, fresh_page_every=2)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), controls).play()

    assert controls.keys.count("reload") == 2  # after rounds 2 and 4
    assert len(started) == 2  # a game started again from the start page, each time
    assert controls.clicks.count(LAYOUT.continue_button) == 3
    out = capsys.readouterr().out
    assert out.count("loading the page afresh") == 2 and "Round 5" in out


def test_stops_if_no_game_shows_after_loading_the_page_afresh(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    _start_page(monkeypatch, game_shows_after=10**6)
    settings = BotSettings(rounds=5, views=4, debug_dir=tmp_path, fresh_page_every=2)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), FakeControls()).play()

    out = capsys.readouterr().out
    assert "Stopped: from OpenGuessr's start page, a new game didn't start" in out
    assert "Round 3" not in out


def test_presses_continue_every_round_unless_asked_to_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    controls = FakeControls()
    settings = BotSettings(rounds=3, views=4, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), controls).play()

    assert "reload" not in controls.keys
    assert controls.clicks.count(LAYOUT.continue_button) == 3


def _map_lost_in(bot, rounds):
    """Have ``bot``'s map unreadable in the ``rounds`` given, counted from 1."""
    place, tries = bot.guess_map.place, []

    def place_or_not(lat, lon, **how):
        tries.append(1)
        if len(tries) in rounds:
            bot.guess_map.unread = Image.new("RGB", (30, 20))
            raise MapNotFound("Couldn't read the map: only 0% of the map looks like water")
        return place(lat, lon, **how)

    bot.guess_map.place = place_or_not


def test_on_its_own_screen_starts_a_new_game_after_a_lost_map_and_plays_on(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    started = _start_page(monkeypatch)
    settings = BotSettings(rounds=5, views=4, debug_dir=tmp_path, fresh_page_every=50)
    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), FakeControls())
    _map_lost_in(bot, {2})

    bot.play()

    out = capsys.readouterr().out
    assert "lost this round: Couldn't read the map" in out and "Round 5" in out
    assert "Stopped" not in out and len(started) == 1
    assert list(tmp_path.glob("*/round_02/map_unread.png"))


def test_stops_when_the_map_is_lost_round_after_round(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    started = _start_page(monkeypatch)
    settings = BotSettings(rounds=8, views=4, debug_dir=tmp_path, fresh_page_every=50)
    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), FakeControls())
    _map_lost_in(bot, {2, 3, 4})

    bot.play()

    out = capsys.readouterr().out
    assert "Stopped: Couldn't read the map" in out and "Round 5" not in out
    assert len(started) == 2  # after rounds 2 and 3, not the third lost running


def _graphics_crash_in(bot, rounds, lost=()):
    """Have ``bot``'s map unreadable in the ``rounds`` given, as Chrome's GPU process dying
    leaves it: Street View black but for its arrows, and the map never opening; and in the
    ``lost`` rounds, unreadable with Street View drawn."""
    place, tries = bot.guess_map.place, []

    def crash(lat, lon, **how):
        tries.append(1)
        if len(tries) in {*rounds, *lost}:
            bot.guess_map.unread = Image.new("RGB", (30, 20))
            if len(tries) in rounds:
                bot.screen.blank_grabs = 1  # the view, looked at to tell why
            raise MapNotFound("Couldn't read the map: only 0% of the map looks like water")
        return place(lat, lon, **how)

    bot.guess_map.place = crash


def test_rounds_lost_to_the_graphics_crashing_dont_stop_the_bot(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    started = _start_page(monkeypatch)
    settings = BotSettings(rounds=6, views=4, debug_dir=tmp_path, fresh_page_every=50)
    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), FakeControls())
    _graphics_crash_in(bot, {2, 3, 4})  # as many running as stop it when the map just won't read

    bot.play()

    out = capsys.readouterr().out
    assert out.count("lost this round: the browser's graphics crashed") == 3
    assert "Stopped" not in out and "Round 6" in out and len(started) == 3


def test_stops_when_the_graphics_crash_round_after_round(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    started = _start_page(monkeypatch)
    settings = BotSettings(rounds=9, views=4, debug_dir=tmp_path, fresh_page_every=50)
    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), FakeControls())
    crashes = range(2, 2 + game_module.CRASHED_IN_A_ROW)
    _graphics_crash_in(bot, set(crashes))

    bot.play()

    out = capsys.readouterr().out
    assert "Stopped: the browser's graphics crashed (Couldn't read the map" in out
    assert f"Round {crashes[-1] + 1}" not in out
    assert len(started) == game_module.CRASHED_IN_A_ROW - 1


def test_a_crash_between_lost_maps_doesnt_make_them_three_running(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    _start_page(monkeypatch)
    settings = BotSettings(rounds=6, views=4, debug_dir=tmp_path, fresh_page_every=50)
    bot = OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), FakeControls())
    _graphics_crash_in(bot, {4, 5}, lost={2, 3})

    bot.play()

    out = capsys.readouterr().out
    assert out.count("lost this round: Couldn't read the map") == 2
    assert out.count("lost this round: the browser's graphics crashed") == 2
    assert "Stopped" not in out and "Round 6" in out


def test_starts_a_game_when_the_start_page_shows_as_a_round_begins(tmp_path, monkeypatch, capsys):
    from geoguessr_ai import join

    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    started, looks = [], []
    monkeypatch.setattr(join, "start_solo", lambda *a: started.append(1) or True)
    monkeypatch.setattr(game_module, "still_there", lambda *a: looks.append(1) or len(looks) != 3)
    monkeypatch.setattr(OpenGuessrBot, "_read_words", lambda self: lambda image: [])
    controls = FakeControls()
    settings = BotSettings(rounds=4, views=4, debug_dir=tmp_path, fresh_page_every=50)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), controls).play()

    out = capsys.readouterr().out
    assert out.count("no game shows") == 1 and len(started) == 1  # as round 3 began
    assert "lost this round" not in out and "reload" not in controls.keys
    assert controls.clicks.count(LAYOUT.continue_button) == 4


def test_doesnt_look_for_a_game_each_round_where_the_bot_shares_the_screen(tmp_path, monkeypatch):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    looked = []
    monkeypatch.setattr(game_module, "still_there", lambda *a: looked.append(1) or False)
    settings = BotSettings(rounds=2, views=4, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), FakeControls()).play()

    assert not looked


def test_a_view_black_but_for_its_arrows_has_lost_its_graphics():
    view = np.zeros((650, 1304, 3), np.uint8)
    view[300:330, 120:200] = 255  # Street View's white arrows, drawn over the dead canvas
    crashed = Image.fromarray(view)
    rng = np.random.default_rng(0)
    real = Image.fromarray(rng.integers(0, 256, (650, 1304, 3)).astype(np.uint8))

    assert game_module._went_black(crashed) and not game_module._is_blank(crashed)
    assert not game_module._went_black(real)


def test_what_the_bot_says_is_kept_in_its_runs_folder(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    settings = BotSettings(rounds=2, views=4, debug_dir=tmp_path)

    OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), FakeControls()).play()

    log = next(tmp_path.glob("*/bot.log")).read_text(encoding="utf-8")
    shown = capsys.readouterr().out
    assert log.startswith("Started ") and log.rstrip().splitlines()[-1].startswith("Ended ")
    assert "Stop any time with" in log and "Stop any time with" in shown  # still shown too


def test_a_crash_is_kept_in_the_log_with_its_traceback(tmp_path, monkeypatch):
    def boom(*_):
        raise RuntimeError("something new went wrong")

    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    monkeypatch.setattr(OpenGuessrBot, "play_round", boom)
    settings = BotSettings(rounds=1, views=4, debug_dir=tmp_path)

    with pytest.raises(RuntimeError):
        OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), FakeControls()).play()

    log = next(tmp_path.glob("*/bot.log")).read_text(encoding="utf-8")
    assert "Traceback" in log and "something new went wrong" in log


def test_no_log_without_a_runs_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(game_module, "ResultReader", FakeReader)
    settings = BotSettings(rounds=1, views=4, debug_dir=None)
    OpenGuessrBot(LAYOUT, FakePredictor(), settings, FakeScreen(), FakeControls()).play()
    assert not list(tmp_path.rglob("bot.log"))
