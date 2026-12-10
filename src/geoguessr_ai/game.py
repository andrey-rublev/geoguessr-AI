"""The bot: look around, ask the model where we are, drop the pin, read the answer, next round.

In a multiplayer room it plays each round the host starts instead, within the round's timer,
and waits on the result screen for the host to go on rather than pressing Continue.
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
import traceback
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from PIL import Image

from .buttons import HALF_HEIGHT, MIN_SIMILARITY, button_region, similarity
from .calibrate import still_there
from .camera import Camera, default_camera, ground_view, measure
from .clock import GuessWatch, RoundClock, notice_region, timer_region
from .compass import Compass, CompassReader, compass_region
from .config import Layout, Point, Region
from .controls import StopRequested
from .files import write_safely
from .geo import haversine_km
from .knowledge.countries import country_at
from .knowledge.evidence import Evidence
from .knowledge.sun import clear_sky, find_sun, latitude_likelihood
from .knowledge.text import TextLine, text_clues
from .locate import find_continue
from .mapcal import MapNotFound
from .minimap import GuessMap, Placement
from .model.predictor import Guess
from .ocr import SignReader
from .result import Reading, ResultReader, result_region

PRESSES_PER_TURN = 3
"""Street View sometimes ignores a press on the compass; press again up to this many times."""
HEADING_TOLERANCE = 30.0
"""How far from north, east, south or west a view may face and still count as that way."""
LOOK_UP_PITCH = 45.0
"""Degrees to tilt the camera up to look for the sun: level views see up to about 30 degrees
above the horizon, so tilted this far they see from about 15 to 75."""
LOOK_DOWN_PITCH = 45.0
CLEAR_SKY = 0.15
"""Look up for the sun when at least this share of the top of some level view is blue sky. Of
15 live rounds, the three where looking up found the sun had 0.5 to 0.9, overcast ones 0.08
or less."""
TILT_DRAGS, TILT_TOLERANCE = 3, 5.0
"""Tilting takes at most this many drags, stopping within this many degrees."""
FRESH_PAGE_EVERY = 50
"""On a screen or in a browser of the bot's own, every so many rounds load the page afresh in
place of pressing Continue. Over a long game Chrome holds on to more and more: three bots at
once had taken 17 GB between them by round 480, which left Ubuntu none, and it shut down. A
reload gives that back, and costs a few seconds."""
FRESH_PAGE_WAIT = 6.0
"""How long the page takes to load afresh, before looking for World on its start page."""
LOST_IN_A_ROW = 3
"""On a screen or in a browser of the bot's own, a round lost to the map not reading, or Continue
not showing, starts a new game, and the bot plays on; so many such rounds running stop it."""
CRASHED_IN_A_ROW = 5
"""Rounds lost to the browser's graphics crashing, which leaves Street View black and the map
unopened until the page loads afresh, don't count toward :data:`LOST_IN_A_ROW`: with three bots
in WSL at once, Chrome's GPU process died every few minutes, and each page drew again once
loaded afresh. So many such rounds running stop the bot all the same."""
BLACK_SHARE = 0.9
"""A view at least this share of it near black has lost its graphics: a crashed Chrome leaves
Street View black but for its white arrows, which :func:`_is_blank` takes for contrast."""
NEW_GAME_WAIT = 40.0
"""How long the game started after loading the page afresh may take to show its Guess button: about
25 s on the bot's own screen."""
CAMERA_TRIES = 3
"""Times per game to try measuring Street View's camera (see :mod:`.camera`)."""
CAMERA_DRAG = 0.35
"""How far to drag the view sideways to measure the camera, as a fraction of its width."""
GROUND_BOX_SCORE = 0.5
"""Road names seen from above are found less surely than signs: a Paraguayan one scored 0.52
and 0.55, under the 0.6 that signs need."""
GUESS_TRIES, GUESS_CHECK_WAIT = 3, 1.5
"""How often to press Guess again if a press doesn't take, and how long to wait each time
before looking: the result screen replaced the button within a fraction of a second."""
RED_SHARE = 0.4
"""How much of the Guess button's patch must be red for it to count as still showing."""
MAP_BLUR = 1 / 6
"""How much the collapsed map is blurred, as a share of its height: beyond recognition, as a
smudge of its own colours. Shown Street View down to the map's bottom in a 1280 by 650 window,
the model scored 2,337 on 300 held-out photos with the map blurred, 2,352 inpainted, 2,333
painted over in one colour, 2,307 left as it is, and 1,451 shown only the view above the map;
in a 1536 by 864 one, on 150, 2,339 blurred, 2,346 inpainted, but 2,205 in one colour."""
SHARPNESS_WIDTH, BLURRED = 968, 15.0
"""A view less sharp than this (see :func:`sharpness`) is still being drawn. Of 12,944 saved
views, the plainest real ones (hazy desert) measured 21 and up, and all 12 captured before
their tiles loaded under 12, like half of a Beijing round's, which sent the guess to Buenos
Aires. Black ones, even with "No Street View available" written on them, count as blank."""


SPEED_LOAD_WAIT = 1.0
"""In speed mode, the most to wait for a round to load before looking: Street View still black
is waited for anyway (see ``view_load_timeout``)."""
STEP_SECONDS = {"view": 2.5, "read": 6.0, "walk": 22.0, "look_up": 8.0, "camera": 2.0}
"""In a multiplayer round, how long each optional step is planned to take until it has been
timed: one more view, reading the signs, walking on to look again, looking up for the sun and
measuring Street View's camera."""
GUESS_SECONDS = 9.0
"""How long placing the pin and pressing Guess is planned to take until it has been timed."""
SPARE_SECONDS = 4.0
"""Time kept in hand beyond the steps planned: the timer is read in whole seconds, and may be
cut short between readings."""
CLOCK_TRUSTED_ABOVE = 2.0
"""Seconds the round's clock must leave for the round to count as on though the compass
can't be seen: the timer is read in whole seconds."""
TIMER_DROP = 3.0
"""Seconds the timer must have lost beyond the time gone by to say it was cut short."""
LOOKING = {"view", "walk", "look_up", "camera"}
"""Steps that only look for more to go on, which stop once another player has guessed."""
FAILED_ROUNDS = 3
"""In a multiplayer room, rounds in a row that may go wrong with an error before the bot stops
on it: one is passed over, as the next round may go better."""


class ContinueBlocked(Exception):
    """Something, like an advert, kept covering the Continue button."""


class RoundOver(Exception):
    """A multiplayer round ended before the bot guessed, as when its time ran out, or it can't
    be guessed in, as when the map can't be read: the bot waits for the next."""


class Predictor(Protocol):
    def predict(
        self,
        images: Sequence[Image.Image],
        evidence: Evidence | None = None,
        quick: bool = False,
    ) -> Guess: ...


@dataclass
class BotSettings:
    rounds: int = 5
    views: int = 4
    """Screenshots per round. With the compass they face north, east, south and west (so at
    most four); without it the camera is dragged round between them."""
    drag_fraction: float = 0.6
    """Without the compass, how far to drag per turn, as a fraction of the view width."""
    round_load_wait: float = 3.0
    view_settle_wait: float = 0.8
    view_load_timeout: float = 10.0
    """How long to wait for Street View while it is still a black screen."""
    view_draw_timeout: float = 3.0
    """How long to wait, after each turn, for a view Street View is still drawing: black, or
    blurred until its tiles load. A view it never finishes isn't shown to the model."""
    turn_wait: float = 1.0
    """How long the view takes to turn after pressing the compass."""
    map_expand_wait: float = 1.0
    zoom_levels: int = 3
    """Wheel notches to zoom the minimap in by before clicking the guess."""
    result_wait: float = 3.5
    continue_timeout: float = 20.0
    """How long to wait for something covering the Continue button, like an advert, to go."""
    min_map_score: float = 0.6
    read_text: bool = True
    """Read signs and road names (needs RapidOCR)."""
    look_up: bool = True
    """When the sky is clear, tilt the camera up and look round for the sun, as players do: in a
    level view it seldom shows (never, in 150 saved rounds), since it usually stands higher.
    Stops once it finds it. Adds up to about 7 seconds to rounds with blue sky."""
    look_down: bool = False
    """After the level views, tilt the camera down and look round again, as players do to see the
    road's lines and the Google car, saving what it sees as down_*.jpg (about 6 seconds a round).
    Nothing uses these views yet: a yellow-line detector on 23 live rounds mistook cars, walls
    and grass for paint as often as it found lines, and road numbers written on the road are
    too distorted to read."""
    walk_below: float = 2650.0
    """When the model expects fewer OpenGuessr points than this, walk on along the road and look
    round again before guessing, as players do when a place gives nothing away (0 = never). On 142
    held-out rounds that walked, the second look was worth +270 to +310 points (give or take 120 to
    280) where the model had expected under 2,650 before walking, but -11 (give or take 89) at
    2,650 to 3,000. This is where
    1,750 was on the model's estimate before it counted every cell (see
    :data:`.geocells.ESTIMATE_SHARPNESS`)."""
    walk_again_below: float = 2200.0
    """Still expecting fewer points than this after walking on, walk on once more. The least sure
    rounds gain the most from walking; this is where 1,000 was on the estimate before."""
    walk_steps: int = 5
    """Presses of the Up key when walking on: Street View moves about 10 metres each."""
    nmpz: bool = False
    """No moving, panning or zooming: guess from the one view each round starts with. In a game
    with that restriction on, Street View ignores drags and the compass's arrows, which would
    only waste the round's time. In any other, the bot keeps to it to be easier to beat."""
    speed: bool = False
    """Guess as soon as it can: from the one view each round starts with, as under ``nmpz``,
    thinking from each view as a whole (see :meth:`Predictor.predict`'s ``quick``), with no
    early pin, since the guess follows at once, and waiting less for the round to load."""
    collect: bool = False
    """Play only to save rounds to learn from: look around as ever, then guess at random (see
    :mod:`.random_guess`), never walking on, as the guess wouldn't get surer."""
    step_wait: float = 0.8
    record_answers: bool = True
    """Read the real location off each result screen and save it with the round."""
    party: bool = False
    """Play in a multiplayer room: each round the host starts, against its timer, waiting on
    the result screen for the host to go on rather than pressing Continue. ``rounds`` is then
    how many to play before stopping (0 = until stopped)."""
    round_time: float = 0.0
    """Multiplayer: seconds a round lasts, assumed when its timer can't be read (0 = no limit)."""
    party_wait: float = 0.5
    """Multiplayer: how often to look whether a round has begun or ended."""
    dry_run: bool = False
    debug_dir: Path | None = Path("runs")
    fresh_page_every: int = 0
    """Load the page afresh in place of pressing Continue every so many rounds, to free the
    memory the browser gathers (0 = never; see :data:`FRESH_PAGE_EVERY`)."""


@dataclass
class Look:
    """Everything the bot saw in one round."""

    views: list[Image.Image] = field(default_factory=list)
    """What the model looks at."""
    scenes: list[Image.Image] = field(default_factory=list)
    """Each view with the road below it, where Street View writes road names, for reading."""
    headings: list[float | None] = field(default_factory=list)
    """Degrees clockwise from north that each view faces, when the compass was read."""
    drawn: list[bool] = field(default_factory=list)
    """Whether Street View had finished drawing each view, rather than leaving it black or
    blurred."""
    down_views: list[Image.Image] = field(default_factory=list)
    """The road round the car, looking down, where its lines and names show best. Only read,
    not shown to the model, which learned from level photos."""
    down_headings: list[float | None] = field(default_factory=list)
    up_views: list[Image.Image] = field(default_factory=list)
    """The sky, looking up, where the sun shows. Only searched for the sun."""
    up_headings: list[float | None] = field(default_factory=list)
    up_pitches: list[float] = field(default_factory=list)
    """Degrees each up view is tilted above level, going by how far the view was dragged."""

    def extend(self, other: Look) -> None:
        """Add what was seen from another spot."""
        for name in (f.name for f in fields(self)):
            getattr(self, name).extend(getattr(other, name))

    def seen(self) -> list[Image.Image]:
        """The views to show the model: those Street View finished drawing, if any were."""
        drawn = [view for view, done in zip(self.views, self.drawn, strict=True) if done]
        return drawn or list(self.views)


def scene_region(layout: Layout) -> Region:
    """The view plus the road below it, down to just above the game's buttons and adverts."""
    view = layout.view
    buttons = [b.y for b in (layout.guess_button, layout.continue_button) if b is not None]
    bottom = min(buttons) - 80
    return Region(view.left, view.top, view.width, max(bottom - view.top, view.height))


def load_sign_reader() -> SignReader | None:
    """The sign reader, or None, saying why, without RapidOCR. It takes about 9 s to load: in a
    multiplayer room, load it before the round starts, or that comes out of the round."""
    try:
        return SignReader()
    except ImportError:
        print("Not reading signs: install RapidOCR with `pip install rapidocr onnxruntime`")
        return None
    except ConnectionError as error:
        print(f"Not reading signs: {error}")
        return None


class OpenGuessrBot:
    def __init__(
        self,
        layout: Layout,
        predictor: Predictor,
        settings: BotSettings,
        screen,
        controls,
        continue_image: Image.Image | None = None,
        save_layout: Callable[[Layout, Image.Image], None] | None = None,
        signs: SignReader | None = None,
    ):
        """``continue_image`` is a snapshot of the Continue button. With it, the bot won't click
        Continue while something else covers the button. A layout found by itself has neither
        until the first result screen, where the bot finds them and hands them to
        ``save_layout``. ``signs``: a sign reader loaded already (see :func:`load_sign_reader`)."""
        self.layout = layout
        self.continue_image = continue_image
        self.save_layout = save_layout
        self._words = None
        self.predictor = predictor
        self.settings = settings
        self.screen = screen
        self.controls = controls
        self.scene = scene_region(layout)
        self.frame = _union(self.scene, layout.picture)
        """What is grabbed of each view: the picture for the model, and the scene to read."""
        self.camera: Camera = default_camera(layout.view)
        self.camera_tries = 0
        self.compass = CompassReader(screen, compass_region(layout, screen.virtual_desktop()))
        self.guess_map = GuessMap(
            screen,
            controls,
            layout.map_region,
            layout.map_hover,
            zoom_levels=settings.zoom_levels,
            min_score=settings.min_map_score,
            expand_wait=settings.map_expand_wait,
            dry_run=settings.dry_run,
        )
        self.signs = None
        if settings.read_text:
            self.signs = load_sign_reader() if signs is None else signs
        self.reader = None
        if settings.record_answers:
            page = layout.page if settings.party else None
            read_words = None if self.signs is None else self.signs.words
            self.reader = ResultReader(
                screen, controls, result_region(layout), page=page, read_words=read_words
            )
        self.clock: RoundClock | None = None
        """In a multiplayer room, the round's timer."""
        self.watch: GuessWatch | None = None
        """In a multiplayer room, what watches for another player's guess."""
        self.others_guessed = False
        """Whether another player has guessed this round, as far as the bot has noticed."""
        self.short_of_time: list[str] = []
        """The steps this round left out for want of time: "view", "read" or "walk"."""
        self.seconds_at_start: float | None = None
        """In a multiplayer room, the time this round had when the bot began looking."""
        self.took = dict(STEP_SECONDS, guess=GUESS_SECONDS)
        """How long each step of a multiplayer round has taken, lately."""
        self.results: list[tuple[float, bool]] = []
        """For each round whose answer was read: how far off the guess was, in km, and whether
        it was in the right country."""
        if settings.party:
            self.clock = self._round_clock()
            self.watch = self._guess_watch()

    def play(self) -> None:
        s = self.settings
        run_dir = None
        if s.debug_dir is not None:
            run_dir = _new_folder(Path(s.debug_dir), datetime.now().strftime("%Y%m%d-%H%M%S"))
        with _kept_in(run_dir):
            self._play(run_dir)

    def _play(self, run_dir: Path | None) -> None:
        s = self.settings
        rounds = 1 if s.dry_run else s.rounds
        if s.dry_run:
            print("Dry run: one round, no clicks. The mouse still hovers, drags and zooms.")
        print(f"Stop any time with {getattr(self.controls, 'stop_hint', 'F8')}.")
        if s.collect:
            print("Collect mode: saving each round to learn from, and guessing at random.")
        elif s.speed:
            print("Speed mode: one view a round, guessed at once.")
        elif s.nmpz:
            print("No moving, panning or zooming: one view a round.")
        try:
            if s.party:
                self._play_party(run_dir)
            else:
                lost = crashed = 0
                for number in range(1, rounds + 1):
                    try:
                        self.play_round(number, run_dir)
                        lost = crashed = 0
                    except (ContinueBlocked, MapNotFound) as why:
                        if isinstance(why, MapNotFound) and self._graphics_crashed():
                            crashed += 1
                            why = MapNotFound(f"the browser's graphics crashed ({why})")
                        else:
                            lost += 1
                        if (
                            not s.fresh_page_every
                            or lost >= LOST_IN_A_ROW
                            or crashed >= CRASHED_IN_A_ROW
                            or number == rounds
                        ):
                            raise why from None
                        self._start_again(why, run_dir, number)
        except StopRequested:
            print("Stopped by user.")
        except self.controls.failsafe:
            print("Stopped: the mouse hit a screen corner.")
        except (ContinueBlocked, MapNotFound) as blocked:  # a room plays on past a lost map
            print(f"Stopped: {blocked}")
        finally:
            self._sum_up()

    def play_round(self, number: int, run_dir: Path | None = None) -> Placement:
        print(f"\nRound {number}")
        self.others_guessed, self.short_of_time = False, []
        if self.watch is not None:
            self.watch.begin_round()
        try:
            return self._play_round(number, run_dir)
        finally:
            if self.watch is not None:
                self.watch.end_round()

    def _play_round(self, number: int, run_dir: Path | None) -> Placement:
        s = self.settings
        self.controls.sleep(
            min(s.round_load_wait, SPEED_LOAD_WAIT) if s.speed else s.round_load_wait
        )
        if s.fresh_page_every and not s.party and not s.dry_run:
            self._make_sure_of_a_game()
        self._start_clock()

        look = self.look_around()
        self._read_clock()  # it may have been cut short while looking
        early = self._early_pin(look)
        read = self._time_for("read")
        if not read:
            self._short_of_time("read", "short of time: not reading the signs")
        with self._timing("read" if read else None):
            evidence, lines = self.notice(look, read=read)
        read_up_to = len(look.scenes) if read else 0
        guess = self.predictor.predict(look.seen(), evidence, quick=s.speed)
        sure = [guess.expected_score]  # after each look, saved to judge walking by later
        stays = s.dry_run or s.nmpz or s.speed or s.collect
        for below in () if stays else (s.walk_below, s.walk_again_below):
            if guess.expected_score >= below:
                break
            self._read_clock()
            if not self._time_for("walk"):
                unsure = f"unsure (~{guess.expected_score:,.0f} points)"
                self._short_of_time("walk", f"{unsure}, but short of time to walk")
                break
            again = " again" if len(sure) > 1 else ""
            print(f"  unsure (~{guess.expected_score:,.0f} points): walking on to look{again}")
            with self._timing("walk"):
                self._walk()
                look.extend(self.look_around())
                read = self._time_for("read")
                if not read:
                    self._short_of_time("read", "short of time: not reading the signs here")
                evidence, lines = self.notice(look, read, lines, read_up_to)
                read_up_to = len(look.scenes) if read else read_up_to
                guess = self.predictor.predict(look.seen(), evidence)
            sure.append(guess.expected_score)
        for note in evidence.notes:
            print(f"  clue: {note}")
        if s.collect:
            print(f"  random guess {guess.lat:.3f}, {guess.lon:.3f}")
        else:
            print(
                f"  guess {guess.lat:.3f}, {guess.lon:.3f}{_describe(guess)} "
                f"(model expects ~{guess.expected_score:,.0f} points)"
            )

        placement, locked_in = early, False
        folder = None if run_dir is None else run_dir / f"round_{number:02d}"
        saved = False

        def save(placement: Placement) -> None:
            nonlocal saved
            if folder is not None and not saved:
                how = self._how() | {"early_pin_stood": placement is early}
                _try_saving(
                    self._save_round,
                    folder,
                    look,
                    lines,
                    evidence,
                    guess,
                    placement,
                    sure,
                    self.camera,
                    how,
                )
            saved = True

        try:
            self._check_round()
            with self._timing("guess"):
                placement = self._final_pin(guess, early)
                save(placement)
                self.controls.sleep(0.4)
                self._check_round(pinned=True)  # Guess sits near Continue, which a result shows
                self.controls.click(self.layout.guess_button)
                locked_in = True
        except RoundOver:
            if placement is None:
                raise
            print("  the round ended with the pin down, which counts")
            save(placement)
        placed = (placement.lat, placement.lon)
        if self.watch is not None:
            self.watch.end_round()  # nothing to hurry for now
        if not s.dry_run:
            if s.party:
                self.controls.leave(self.layout.view.center)  # closes the map, to see it end
                if (
                    locked_in
                    and self.clock is not None
                    and math.isfinite(spare := self.clock.left())
                ):
                    print(f"  locked in with {spare:.0f} s to spare; waiting for the round to end")
                self._wait_for(lambda: not self._round_on())
            if not s.party:  # in a room, the result map goes in a few seconds
                waited = self._make_sure_guessed() if locked_in else 0.0
                self.controls.sleep(max(s.result_wait - waited, 0.0))
            if self.reader is not None:
                if self.reader.scale is None:  # the result screen draws the same pin
                    self.reader.scale = self.guess_map.scale
                if s.party:  # every player's pin shows, and the host may go on at any time
                    reading = self.reader.read(*placed, crowded=True, abort=self._round_on)
                else:
                    reading = self.reader.read(*placed)
                self._report(reading, placed)
                if folder is not None:
                    _try_saving(self._save_reading, folder, reading)
            if not s.party:
                if s.fresh_page_every and number % s.fresh_page_every == 0 < s.rounds - number:
                    self._fresh_page()
                else:
                    self._press_continue(folder)
        return placement

    def _fresh_page(self) -> None:
        """Load the page afresh, freeing what the browser has gathered over the game so far, and
        start a Singleplayer game again from the start page it comes back to."""
        print("  loading the page afresh, to free the memory the browser has gathered")
        self.controls.reload()
        self.controls.sleep(FRESH_PAGE_WAIT)
        self._new_game()

    def _new_game(self) -> None:
        """Start a Singleplayer game from OpenGuessr's start page, and wait for it to show where
        the last one was."""
        from .join import start_solo

        words = self._read_words()
        if start_solo(self.screen, self.controls, words):
            waited = 0.0
            while waited < NEW_GAME_WAIT:
                self.controls.sleep(1.0)
                waited += 1.0
                if still_there(self.screen, words, self.layout):
                    return
        raise ContinueBlocked(
            "from OpenGuessr's start page, a new game didn't start where the last one was"
        )

    def _make_sure_of_a_game(self) -> None:
        """On a screen of the bot's own, start a game if OpenGuessr's start page shows in place of
        one, rather than lose the round looking at it: the page goes back there when its graphics
        crash just after loading afresh."""
        if still_there(self.screen, self._read_words(), self.layout):
            return
        print("  no game shows, as when the page goes back to its start: starting one")
        self._new_game()

    def _graphics_crashed(self) -> bool:
        """Whether Street View has gone black, as when Chrome's GPU process dies under it."""
        try:
            view = self.screen.grab(self.layout.view)
        except Exception:  # noqa: BLE001 - no picture, no telling: count it as lost
            return False
        return _went_black(view)

    def _start_again(self, why: Exception, run_dir: Path | None, number: int) -> None:
        """After a round lost to ``why``, start a new game, from the page loaded afresh, keeping
        a picture of the map, if that was what couldn't be read."""
        print(f"  lost this round: {why}")
        if isinstance(why, MapNotFound) and self.guess_map.unread is not None and run_dir:
            path = run_dir / f"round_{number:02d}" / "map_unread.png"
            _try_saving(_save_picture, self.guess_map.unread, path)
        print("  starting a new game, to play on")
        self._fresh_page()

    def _read_words(self):
        """What reads the buttons' words on screen: Latin letters alone, loaded when first asked."""
        if self._words is None:
            self._words = SignReader(models=["latin"], threads=2).words
        return self._words

    def _early_pin(self, look: Look) -> Placement | None:
        """In a room, a pin from what the first look shows, placed quickly and without zooming
        in. The game counts a pin that is down when the round ends, locked in or not: in a live
        room one never locked in scored all the same. So should the round be cut short, as when
        another player guesses, it isn't lost while the bot reads signs and thinks."""
        if not self.settings.party or self.settings.dry_run or self.settings.speed:
            return None
        self._check_round()
        guess = self.predictor.predict(look.seen(), quick=True)
        try:
            placement = self.guess_map.place(guess.lat, guess.lon, tries=1, quick=True)
        except MapNotFound as lost:
            print(f"  no pin yet: {lost}")
            return None
        self.controls.leave(self.layout.view.center)  # closes the map, to go on looking
        if placement.confirmed is False:
            return None
        print(f"  pin down early, at {placement.lat:.1f}, {placement.lon:.1f}")
        return placement

    def _final_pin(self, guess: Guess, early: Placement | None) -> Placement:
        """Where the pin ends up for ``guess``: placed with care, unless time has run too short
        for that and the pin ``early`` can stand. In a room, the map not reading ends the round
        for the bot, unless ``early`` is down."""
        if early is not None and not self._time_for():
            self._short_of_time("guess", "short of time: leaving the pin where it is")
            return early
        try:
            placement = self.guess_map.place(guess.lat, guess.lon)
        except MapNotFound as lost:  # in a room, the next round may go better
            if not self.settings.party:
                raise
            if early is not None:
                print(f"  leaving the pin where it is: {lost}")
                return early
            raise RoundOver(f"no guess this round: {lost}") from lost
        if placement.confirmed is False:
            if early is not None:  # it's still there, then
                print("  couldn't see the pin where it was clicked; leaving it where it was")
                return early
            print("  couldn't see the pin where it was clicked; guessing anyway")
        return placement

    def _play_party(self, run_dir: Path | None) -> None:
        """Play each round the host of a multiplayer room starts, until ``rounds`` have been
        played or the bot is stopped, waiting through result and standings screens."""
        s = self.settings
        print("Multiplayer: playing each round the host starts. It never presses Continue.")
        if self.watch is not None and hasattr(self.screen, "open_another"):
            self.watch.watch(self.screen.open_another)
        played, failed = 0, 0
        try:
            while not s.rounds or played < s.rounds:
                self._wait_for(self._round_on, "\nWaiting for the host to start a round...")
                played += 1
                try:
                    self.play_round(played, run_dir)
                    failed = 0
                except RoundOver as over:
                    print(f"  {str(over) or 'the round ended before the bot could guess'}")
                    self._wait_for(lambda: not self._round_on())
                except (StopRequested, self.controls.failsafe):
                    raise
                except Exception:  # one round going wrong is no reason to leave the room
                    failed += 1
                    if failed >= FAILED_ROUNDS:
                        raise
                    traceback.print_exc()
                    print("  something went wrong this round (above); waiting for the next")
                    self._wait_for(lambda: not self._round_on())
                if s.dry_run:
                    break
        finally:
            if self.watch is not None:
                self.watch.stop()

    def _round_on(self) -> bool:
        """Whether a multiplayer round is on: Street View's compass shows only then, not on the
        result, loading or standings screens. In a round's last 10 s the game tints the screen
        red, which hides the compass from the bot, but the timer still shows the time left."""
        if self.compass.read() is not None:
            return True
        return self.clock is not None and self.clock.shows()

    def _wait_for(self, condition: Callable[[], bool], message: str = "") -> None:
        """Wait until ``condition()`` holds twice running, since screens flicker as they change,
        saying ``message`` once if it doesn't at first."""
        running, said = 0, False
        while running < 2:
            if condition():
                running += 1
            else:
                running = 0
                if message and not said:
                    print(message)
                    said = True
            if running < 2:
                self.controls.sleep(self.settings.party_wait)

    def _check_round(self, pinned: bool = False) -> None:
        """In a multiplayer room, give up on the round if it has ended, as when its time ran
        out, rather than click on whatever the result screen shows there. The compass shows
        while a round is on, but not always: in a live room it went unseen with the pin placed
        and 8 s on the clock, and the round was given up. So the clock has its say too: once
        ``pinned``, as last read, since then the timer can hide as well; before, as read
        afresh, since the round may have been cut short and ended while the bot was busy, as
        when another player guessed while it read signs. Failing both, the Guess button shows
        all through a round, and not on what follows."""
        if not self.settings.party or self.settings.dry_run:
            return
        for _ in range(3):
            if self._round_on():
                return
            self.controls.sleep(0.3)
        if self.clock is None:
            raise RoundOver
        left = self.clock.left()
        if not pinned and self.clock.readable:
            fresh = self._read_clock()
            left = 0.0 if fresh is None else fresh  # no time showing: no round on
        if math.isfinite(left) and left > CLOCK_TRUSTED_ABOVE:
            print(f"  can't see the compass, but the clock leaves {left:.0f} s: carrying on")
            return
        if self._guess_shows():
            print("  can't see the compass or the timer, but Guess shows: carrying on")
            return
        raise RoundOver

    def _guess_shows(self) -> bool:
        """Whether the Guess button is where the layout has it, if the bot can read it."""
        return self.signs is not None and still_there(self.screen, self.signs.words, self.layout)

    def _round_clock(self) -> RoundClock:
        """The multiplayer round's timer, read with the sign reader's recogniser, if the layout
        says where it is and RapidOCR is there to read it."""
        read_text = None
        if self.layout.timer is None:
            print("No timer in the layout: run `geoguessr-ai friends --calibrate` to time rounds")
        elif self.signs is not None:
            read_text = self.signs.read_line
        else:
            try:
                read_text = SignReader(models=["latin"]).read_line
            except ImportError:
                print("Can't read the round's timer: install RapidOCR (`pip install rapidocr`)")
        timer = self.layout.timer
        return RoundClock(
            self.screen,
            None if timer is None else timer_region(timer),
            read_text,
            self.controls.now,
            show=self._open_map,
            hide=self._close_map,
        )

    def _guess_watch(self) -> GuessWatch | None:
        """What watches the middle of Street View for the game saying another player has
        guessed, with a sign reader of its own on one thread, so as to keep out of the way."""
        try:
            reader = SignReader(models=["latin"], threads=1)
        except ImportError:
            print("Can't watch for other players' guesses: install RapidOCR")
            return None
        return GuessWatch(
            notice_region(self.layout),
            lambda image: reader.read_line(image, whole=False),
            self.controls.now,
        )

    def _notice_others(self) -> bool:
        """Whether another player has guessed this round: the first time it's noticed, cut the
        clock to what the game said is left and say so. Looks itself when nothing watches in
        the background."""
        watch = self.watch
        if watch is None or self.settings.dry_run:
            return False
        if not watch.watching and watch.guessed_at is None:
            watch.look(self.screen)
        if watch.guessed_at is None:
            return False
        if not self.others_guessed:
            self.others_guessed = True
            left = watch.guessed_at + watch.cut_to - self.controls.now()
            if self.clock is not None:
                self.clock.cut(watch.guessed_at + watch.cut_to)
                left = self.clock.left()
            print(f"  another player guessed, leaving {left:.0f} s: guessing now")
        return True

    def _open_map(self) -> None:
        self.controls.move(self.layout.map_hover)
        self.controls.move(self.layout.map_region.center)  # stay over it so it doesn't collapse
        self.controls.sleep(self.settings.map_expand_wait)

    def _close_map(self) -> None:
        self.controls.move(self.layout.view.center)
        self.controls.sleep(0.3)

    def _start_clock(self) -> None:
        """At the start of a multiplayer round, read how long it has."""
        if self.clock is None:
            return
        self.clock.forget()
        left = self._read_clock()
        if left is None and self.settings.round_time:
            left = self.settings.round_time - self.settings.round_load_wait
            self.clock.deadline = self.controls.now() + left
            print(f"  couldn't read the timer: assuming {left:.0f} s are left")
        elif left is not None:
            print(f"  {left:.0f} s on the clock")
        self.seconds_at_start = left

    def _read_clock(self, opening: bool = True) -> float | None:
        """Read the multiplayer round's timer, saying if it was cut short since the last time,
        as when another player guesses in a duel. Without ``opening``, only if it shows."""
        if self.clock is None or not self.clock.readable:
            return None
        expected = self.clock.left()
        left = self.clock.read(opening)
        if left is not None and math.isfinite(expected) and left < expected - TIMER_DROP:
            print(f"  the timer was cut to {left:.0f} s")
        return left

    def _cut_short(self) -> bool:
        """Whether the round has been cut short since the clock was last read, as when another
        player guesses, or has even ended: by the game's notice, or a quick look at the timer,
        which opens nothing. The notice shows for about two seconds, and was missed while signs
        were read."""
        if self.clock is None or self.settings.dry_run:
            return False
        if self._notice_others():
            return True
        expected = self.clock.left()
        left = self._read_clock(opening=False)
        if left is None:  # no time showing: is the round still on?
            return not (self._round_on() or self._guess_shows())
        return math.isfinite(expected) and left < expected - TIMER_DROP

    def _time_for(self, *steps: str) -> bool:
        """Whether a multiplayer round's timer leaves time for these steps and then to guess.
        Once another player has guessed, there's no more looking round, only thinking."""
        if self.clock is None:
            return True
        if self._notice_others() and LOOKING & set(steps):
            return False
        need = sum(self.took[step] for step in steps) + self.took["guess"] + SPARE_SECONDS
        return self.clock.left() >= need

    def _short_of_time(self, step: str, saying: str) -> None:
        """Leave out ``step`` for want of time, saying so."""
        self.short_of_time.append(step)
        print(f"  {saying}")

    def _how(self) -> dict:
        """How this round was played, saved with it to compare singleplayer and multiplayer
        rounds by: which model guessed, and in a room, how much time there was, whether
        anything was left out for want of it, and whether another player guessed first."""
        how = {
            "party": self.settings.party,
            "nmpz": self.settings.nmpz,
            "speed": self.settings.speed,
            "collect": self.settings.collect,
            "model": getattr(self.predictor, "source", None),
            "expected_in": "openguessr points",  # before 19 October 2026, an estimate ~900 lower
            "short_of_time": list(self.short_of_time),
        }
        if self.clock is not None:
            left = self.clock.left()
            how["seconds_at_start"] = self.seconds_at_start
            how["seconds_left_to_guess"] = round(left, 1) if math.isfinite(left) else None
            how["others_guessed"] = self.others_guessed
        return how

    @contextmanager
    def _timing(self, step: str | None) -> Iterator[None]:
        """Time a step of a multiplayer round, to plan the next ones by."""
        if self.clock is None or step is None:
            yield
            return
        start = self.controls.now()
        yield
        self.took[step] = (self.took[step] + self.controls.now() - start) / 2

    def look_around(self) -> Look:
        """See every direction: north, east, south and west by the compass, if it can be found.
        Under NMPZ, only the way the round faces."""
        s = self.settings
        self.controls.leave(self.layout.view.center)  # also collapses the minimap if it was open
        self.controls.sleep(s.view_settle_wait)
        self._wait_for_street_view()
        if s.nmpz or s.speed:
            return self._look_still()
        compass = None if s.dry_run else self.compass.read()
        if compass is None:
            if s.party and not s.dry_run:  # no compass, no round: it must have ended
                self._check_round()
                compass = self.compass.read()
            if compass is None:
                return self._drag_around()
        look = Look()
        for turn in range(min(s.views, 4)):
            if turn and not self._time_for("view"):
                ways = f"{turn} way{'s' if turn > 1 else ''}"
                self._short_of_time("view", f"short of time: looked {ways} round")
                break
            with self._timing("view"):
                heading = self._face(compass, 90.0 * turn)
                self._capture(look, 90.0 * turn if heading is None else heading)
        if not self.camera.measured and self.camera_tries < CAMERA_TRIES:
            if self._time_for("camera"):
                with self._timing("camera"):
                    self._measure_camera()
        if s.look_down and len(look.views) == 4:
            views, headings, _ = self._look_tilted(compass, -LOOK_DOWN_PITCH, self.scene)
            look.down_views += views
            look.down_headings += headings
        if s.look_up and self._time_for("look_up", "read") and self._sun_may_show(look):
            with self._timing("look_up"):
                views, headings, pitch = self._look_tilted(
                    compass, LOOK_UP_PITCH, self.layout.view, _shows_sun
                )
            look.up_views += views
            look.up_headings += headings
            look.up_pitches += [pitch] * len(views)
        return look

    def _look_still(self) -> Look:
        """See only what the round starts with, reading the compass but never pressing it."""
        compass = self.compass.read()
        if compass is None:
            self._check_round()  # no compass, no round, unless the clock says otherwise
        look = Look()
        self._capture(look, None if compass is None else compass.heading)
        return look

    def _sun_may_show(self, look: Look) -> bool:
        """Whether looking up could find the sun: some blue sky, and no sun in the level views."""
        views = [np.asarray(view.convert("RGB")) for view in look.views]
        if not views or max(clear_sky(rgb) for rgb in views) < CLEAR_SKY:
            return False
        return all(find_sun(rgb, sky_share=0.6) is None for rgb in views)

    def _measure_camera(self) -> None:
        """Drag the view sideways and measure Street View's camera from how details moved,
        which says which way each pixel looks (see :mod:`.camera`)."""
        self.camera_tries += 1
        view = self.layout.view
        before = np.asarray(self._grab(view).convert("L"))
        distance = round(view.width * CAMERA_DRAG)
        start = Point(view.left + (view.width + distance) // 2, view.top + view.height // 4)
        self.controls.drag(start, -distance, 0)
        self.controls.sleep(self.settings.view_settle_wait)
        after = np.asarray(self._grab(view).convert("L"))
        fit = measure(before, after, view, self.camera)
        if fit is None:
            print("  couldn't measure Street View's camera from this view; will try again")
            return
        self.camera = fit[0]
        print(
            f"  measured Street View's camera: it faces ({self.camera.cx:.0f}, "
            f"{self.camera.cy:.0f}) on screen, {2 * self.camera.f:.0f} pixels per 90 degrees"
        )

    def _walk(self) -> None:
        """Walk on along the road: click the sky, which gives Street View the keyboard without
        moving (pressing the compass keeps it), then press Up."""
        view = self.layout.view
        self.controls.click(Point(view.center.x, view.top + round(view.height * 0.05)))
        for _ in range(self.settings.walk_steps):
            if self.clock is not None and self._notice_others():
                break
            self.controls.press("up")
            self.controls.sleep(self.settings.step_wait)

    def _look_tilted(self, compass: Compass, pitch: float, region: Region, enough=None):
        """Face north, tilt the camera up by ``pitch`` degrees (down if negative) and look round
        north, east, south and west, since the compass's arrow keeps the tilt. Stops early once
        ``enough(view)`` says so. Pressing the compass afterwards levels the camera again.
        Returns the views of ``region``, their headings, and the tilt they were seen at."""
        views: list[Image.Image] = []
        headings: list[float | None] = []
        heading = self._face(compass, 0.0)
        tilted = self._tilt(pitch)
        for turn in range(4):
            if turn and self.clock is not None and self._notice_others():
                break
            if turn:
                heading = self._face(compass, 90.0 * turn, clockwise=True)
            views.append(self._grab(region))
            headings.append(90.0 * turn if heading is None else heading)
            if enough is not None and enough(views[-1]):
                break
        self.controls.click(compass.center)
        self.controls.sleep(self.settings.turn_wait)
        return views, headings, tilted

    def _tilt(self, degrees: float) -> float:
        """Drag the picture straight down (to look up) or up (to look down) until the camera
        tilts about ``degrees``, going by :attr:`camera`. Drags stay inside the view: looking up
        they start in the sky, and looking down away from the middle, where Street View's arrows
        for moving along the road are. Returns how far it should have tilted."""
        view, camera = self.layout.view, self.camera
        margin = round(view.height * 0.08)
        top, bottom = view.top + margin, view.top + view.height - margin
        if degrees > 0:
            x = round(min(max(camera.cx, view.left + margin), view.left + view.width - margin))
        else:
            x = view.left + round(view.width * 0.15)
        tilted = 0.0
        for _ in range(TILT_DRAGS):
            left = degrees - tilted
            if abs(left) < TILT_TOLERANCE:
                break
            start = top if left > 0 else bottom
            end = round(min(max(camera.row_for_tilt(start, left), top), bottom))
            self.controls.drag(Point(x, start), 0, end - start)
            tilted += camera.tilt(start, end)
        self.controls.sleep(self.settings.view_settle_wait)
        return tilted

    def _face(self, compass: Compass, target: float, clockwise: bool | None = None) -> float | None:
        """Press the compass until the view faces ``target``, a quarter turn on from the last
        view: pressing the compass itself faces north and levels the camera, its arrow turns to
        the next quarter and keeps any tilt. ``clockwise`` uses the arrow even to face north.
        Returns the heading the compass shows, or None if it can't be read."""
        if clockwise is None:
            clockwise = target != 0
        button = compass.clockwise if clockwise else compass.center
        heading = None
        for _ in range(PRESSES_PER_TURN):
            self.controls.click(button)
            self.controls.sleep(self.settings.turn_wait)
            reading = self.compass.read()
            if reading is None:
                return None
            heading = reading.heading
            still_to_turn = (target - heading) % 360
            if min(still_to_turn, 360 - still_to_turn) <= HEADING_TOLERANCE:
                break
            if clockwise and still_to_turn > 180:  # already past it: the arrow would go further
                break
        return heading

    def notice(
        self, look: Look, read: bool = True, known: Sequence[TextLine] = (), start: int = 0
    ) -> tuple[Evidence, list[TextLine]]:
        """Read the signs every way, and the road's name from above, and look for the sun:
        clues the model can't see. Without ``read``, only look for the sun, which is quick.
        ``known`` lines were read before, in the scenes up to ``start``, which aren't read again:
        so when walking on leaves no time to read, the signs read before still count. In a
        room, it reads one picture at a time, and stops once the round is cut short."""
        lines = list(known)
        if self.signs is not None and read:
            scenes = look.scenes[start:]
            grounds = self._ground_views(scenes)
            pictures = [(scene, {}) for scene in scenes]
            pictures += [(ground, {"min_box_score": GROUND_BOX_SCORE}) for ground in grounds]
            for picture, options in pictures:
                if self._cut_short():
                    self._short_of_time("read", "the round was cut short: no more reading")
                    break
                lines += self.signs.read([picture], **options)
        clues = text_clues(lines)
        evidence = Evidence(countries=clues.likelihood, notes=clues.notes)
        level = [
            (image, heading, 0.0) for image, heading in zip(look.views, look.headings, strict=True)
        ]
        up = list(zip(look.up_views, look.up_headings, look.up_pitches, strict=True))
        view = self.layout.view
        for image, heading, pitch in level + up:
            if heading is None:
                continue
            spot = find_sun(np.asarray(image.convert("RGB")), sky_share=1.0 if pitch else 0.6)
            if spot is not None:
                azimuth, height = self.camera.direction(
                    view.left + spot[0], view.top + spot[1], heading, pitch
                )
                evidence.latitude = latitude_likelihood(azimuth, height)
                evidence.notes.append(
                    f"sun to the {_compass_point(azimuth)} ({azimuth:.0f} deg), {height:.0f} deg up"
                )
                break
        return evidence, lines

    def _ground_views(self, scenes: Sequence[Image.Image]) -> list[Image.Image]:
        """The road round the car from above in each of ``scenes``, where Street View's road
        names come out straight for reading (see :func:`.camera.ground_view`). Only once the
        camera has been measured, since a guessed one bends them."""
        if not self.camera.measured:
            return []
        corner = Point(self.scene.left, self.scene.top)
        grounds = (ground_view(scene, corner, self.camera) for scene in scenes)
        return [ground for ground in grounds if ground is not None]

    def _drag_around(self) -> Look:
        """Without the compass: drag the panorama right-to-left between shots."""
        view, s = self.layout.view, self.settings
        look = Look()
        self._capture(look, None)
        distance = round(view.width * s.drag_fraction)
        start = view.center.offset(distance // 2, 0)
        for _ in range(s.views - 1):
            self.controls.drag(start, -distance)
            self.controls.sleep(s.view_settle_wait)
            self._capture(look, None)
        return look

    def _capture(self, look: Look, heading: float | None) -> None:
        """Save what Street View shows, once it has drawn it: after a turn it can take a few
        seconds to replace its blur with the panorama's tiles."""
        waited = 0.0
        while True:
            shot = self._grab(self.frame)
            scene = shot.crop(_box(self.scene, self.frame))
            view = shot.crop(_box(self.layout.picture, self.frame))
            drawn = _is_drawn(view)
            if drawn or waited >= self.settings.view_draw_timeout:
                break
            self.controls.sleep(0.5)
            waited += 0.5
        look.scenes.append(scene)
        look.views.append(view)
        look.headings.append(heading)
        look.drawn.append(drawn)

    def _grab(self, region: Region) -> Image.Image:
        """A screenshot of ``region`` with whatever the game draws over Street View hidden: the
        collapsed map blurred (see :data:`MAP_BLUR`), and a multiplayer room's chat box painted
        over in the picture's middling colour, as it is no sign to read."""
        image = self.screen.grab(region)
        overlaps = []
        for area in self.layout.hidden:
            left, top = max(area.left, region.left) - region.left, max(area.top, region.top)
            right = min(area.left + area.width, region.left + region.width) - region.left
            bottom = min(area.top + area.height, region.top + region.height)
            if right > left and bottom > top:
                box = (left, top - region.top, right - 1, bottom - region.top - 1)
                overlaps.append((box, area == self.layout.minimap))
        if not overlaps:
            return image
        fill = tuple(int(v) for v in np.median(np.asarray(image).reshape(-1, 3), axis=0))
        pixels = np.array(image)
        for (left, top, right, bottom), blur in overlaps:
            patch = pixels[top : bottom + 1, left : right + 1]
            if blur:
                sigma = max(MAP_BLUR * self.layout.minimap.height, 1.0)
                patch[:] = cv2.GaussianBlur(patch, (0, 0), sigma)
            else:
                patch[:] = fill
        return Image.fromarray(pixels)

    def _make_sure_guessed(self) -> float:
        """Press Guess again while it still shows red, as it does with the pin down and the
        round on: now and then a press doesn't take, and the result screen never comes. Three
        of five runs that stopped at a "covered" Continue button had sat on the round's own
        screen. The result screen replaces the button at once, so a second look is safe.
        Returns how long it waited."""
        waited = 0.0
        for _ in range(GUESS_TRIES):
            self.controls.sleep(GUESS_CHECK_WAIT)
            waited += GUESS_CHECK_WAIT
            if not _is_red(self.screen.grab(button_region(self.layout.guess_button))):
                break
            print("  the Guess press didn't take; pressing it again")
            self.controls.click(self.layout.guess_button)
        return waited

    def _press_continue(self, folder: Path | None) -> None:
        """Click Continue, but only once it looks as it did at first, not covered."""
        if self.layout.continue_button is None:
            self._find_continue(folder)
        if self.continue_image is None:
            self.controls.click(self.layout.continue_button)
            return
        region, waited = button_region(self.layout.continue_button), 0.0
        while True:
            patch = self.screen.grab(region)
            if similarity(patch, self.continue_image) >= MIN_SIMILARITY:
                self.controls.click(self.layout.continue_button)
                return
            if waited >= self.settings.continue_timeout:
                break
            if not waited:
                print("  something covers the Continue button, maybe an advert; waiting")
            self.controls.sleep(1.0)
            waited += 1.0
        if folder is not None:
            _try_saving(_save_picture, patch, folder / "continue_blocked.png")
        raise ContinueBlocked(
            "the Continue button stayed covered, maybe by an advert, so it wasn't clicked. "
            "Close whatever covers it and play again; if nothing does, re-run calibrate."
        )

    def _find_continue(self, folder: Path | None = None) -> None:
        """Find the Continue button by its name, on the first result screen, and remember it and
        how it looks, for the rounds to come. It looks along the row and at the end of it by
        turns: the screen doesn't change, so what's misread once would be every time."""
        guess, waited = self.layout.guess_button, 0.0
        page = self.layout.page or self.screen.virtual_desktop()
        row = Region(page.left, guess.y - 3 * HALF_HEIGHT, page.width, 6 * HALF_HEIGHT)
        end = Region(row.left + row.width // 2, row.top, row.width - row.width // 2, row.height)
        words = self._read_words()
        for part in itertools.cycle((row, end)):
            seen = self.screen.grab(part)
            button = find_continue(words(seen), Point(part.left, part.top))
            if button is not None:
                break
            if waited >= self.settings.continue_timeout:
                if folder is not None:
                    _try_saving(_save_picture, seen, folder / "continue_not_found.png")
                raise ContinueBlocked("couldn't find the Continue button on the result screen")
            self.controls.sleep(1.0)
            waited += 1.0
        self.controls.move(self.layout.view.center)  # not hovered over, as it mostly isn't
        self.controls.sleep(0.3)
        self.continue_image = self.screen.grab(button_region(button))
        self.layout = replace(self.layout, continue_button=button)
        if self.save_layout is not None:
            _try_saving(self.save_layout, self.layout, self.continue_image)

    def _wait_for_street_view(self) -> None:
        """Wait while Street View is still a black screen."""
        waited = 0.0
        while _is_blank(self._grab(self.layout.view)):
            if waited >= self.settings.view_load_timeout:
                print("  Street View still looks blank; guessing anyway")
                return
            self.controls.sleep(0.5)
            waited += 0.5

    def _report(self, reading: Reading, placed: tuple[float, float]) -> None:
        """Say how far off the guess was, and whether in the right country, and keep it."""
        if reading.answer is None:
            print(f"  couldn't read the answer: {reading.problem}")
            return
        answer = reading.answer
        km = haversine_km(*placed, answer.lat, answer.lon)
        guessed, really = country_at(*placed), country_at(answer.lat, answer.lon)
        self.results.append((km, guessed == really))
        country = "the right country" if guessed == really else f"guessed {guessed}"
        print(
            f"  answer {answer.lat:.3f}, {answer.lon:.3f} in {really}: our pin at {placed[0]:.3f}, "
            f"{placed[1]:.3f} was {km:,.0f} km away, {country}"
        )

    def _sum_up(self) -> None:
        """How the rounds whose answers were read went, all told: said when the bot stops."""
        if not self.results:
            return
        km = [distance for distance, _ in self.results]
        right = sum(right for _, right in self.results)
        rounds = len(self.results)
        print(
            f"\n{rounds} round{'s' * (rounds != 1)} with the answer read: on average "
            f"{statistics.mean(km):,.0f} km off (half within {statistics.median(km):,.0f} km), "
            f"the right country in {right / rounds:.0%} ({right} of {rounds})"
        )

    @staticmethod
    def _save_round(
        folder: Path,
        look: Look,
        lines: Sequence[TextLine],
        evidence: Evidence,
        guess: Guess,
        placement: Placement,
        sure: Sequence[float] = (),
        camera: Camera | None = None,
        how: dict | None = None,
    ) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for i, view in enumerate(look.views):
            view.save(folder / f"view_{i}.jpg", quality=90)
        for i, view in enumerate(look.down_views):
            view.save(folder / f"down_{i}.jpg", quality=90)
        for i, view in enumerate(look.up_views):
            view.save(folder / f"up_{i}.jpg", quality=90)
        marked = np.array(placement.image.convert("RGB"))
        x, y = (round(v) for v in placement.map_xy)
        cv2.drawMarker(marked, (x, y), (255, 0, 0), cv2.MARKER_TILTED_CROSS, 28, 3)
        Image.fromarray(marked).save(folder / "map.png")
        info = {
            "guess": asdict(guess),
            "headings": look.headings,
            "undrawn_views": [i for i, drawn in enumerate(look.drawn) if not drawn],
            "down_headings": look.down_headings,
            "up_headings": look.up_headings,
            "up_pitches": look.up_pitches,
            "camera": None if camera is None else asdict(camera),
            "walked": len(sure) > 1,
            "walks": max(len(sure) - 1, 0),
            "expected_each_look": list(sure),
            "text": [asdict(line) for line in lines],
            "clues": evidence.notes,
            "projection": asdict(placement.projection),
            "pin": asdict(placement.click),
            "placed": {"lat": placement.lat, "lon": placement.lon},
            "pin_seen": placement.confirmed,
            **(how or {}),
        }
        _write_round(folder / "round.json", info)

    @staticmethod
    def _save_reading(folder: Path, reading: Reading) -> None:
        """Add the real location (or why it couldn't be read) to the saved round, and when it
        couldn't be, the result screen after each notch it was zoomed out, to see why."""
        if reading.screenshot is not None:
            reading.screenshot.save(folder / "result.png")
        for notch, screenshot in enumerate(reading.zoomed_out, start=1):
            screenshot.save(folder / f"result_out_{notch}.png")
        for step, screenshot in enumerate(reading.zoomed_in, start=1):
            screenshot.save(folder / f"result_in_{step}.png")
        path = folder / "round.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        info["answer"] = None if reading.answer is None else asdict(reading.answer)
        if reading.problem:
            info["answer_problem"] = reading.problem
        if reading.closer:
            info["answer_closer"] = reading.closer
        _write_round(path, info)


def _try_saving(save: Callable[..., None], *what) -> None:
    """Save something for later, but never at the cost of playing on: the disk may be full."""
    try:
        save(*what)
    except OSError as error:
        print(f"  couldn't save to disk, playing on: {error}")


def _save_picture(picture: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    picture.save(path)


def _write_round(path: Path, info: dict) -> None:
    """Write a round's record so that the answer being added to it can't leave half a file
    behind if the machine goes down mid-write."""
    text = json.dumps(info, indent=2, ensure_ascii=False)
    write_safely(path, lambda file: file.write(text.encode("utf-8")))


def _union(a: Region, b: Region) -> Region:
    left, top = min(a.left, b.left), min(a.top, b.top)
    return Region(left, top, max(a.right, b.right) - left, max(a.bottom, b.bottom) - top)


def _box(inner: Region, outer: Region) -> tuple[int, int, int, int]:
    """Where ``inner`` is in a screenshot of ``outer``, as a box to crop."""
    left, top = inner.left - outer.left, inner.top - outer.top
    return left, top, left + inner.width, top + inner.height


def _describe(guess: Guess) -> str:
    """Where the model thinks it is, by country, and which side cars drive on there."""
    if not guess.countries:
        return ""
    places = ", ".join(f"{code} {share:.0%}" for code, share in guess.countries)
    side = "left" if guess.drives_left >= 0.5 else "right"
    sure = max(guess.drives_left, 1 - guess.drives_left)
    return f" ({places}; driving on the {side} {sure:.0%})"


def _shows_sun(view: Image.Image) -> bool:
    return find_sun(np.asarray(view.convert("RGB"))) is not None


def _compass_point(degrees: float) -> str:
    points = ("north", "north-east", "east", "south-east", "south", "south-west", "west")
    return (*points, "north-west")[round(degrees / 45) % 8]


LOG_NAME = "bot.log"
"""What the bot says during a game, kept in its run's folder: the desktop app only shows it."""


class _Both:
    """Writes to the console and to a log file, and goes on if the log can't be written to."""

    def __init__(self, console, log) -> None:
        self.console, self.log = console, log

    def write(self, text: str) -> int:
        try:
            self.log.write(text)
        except (OSError, ValueError):
            pass
        return self.console.write(text)

    def flush(self) -> None:
        try:
            self.log.flush()
        except (OSError, ValueError):
            pass
        self.console.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


@contextmanager
def _kept_in(run_dir: Path | None):
    """Copy all the bot prints into ``run_dir``'s :data:`LOG_NAME`, with the time it started and
    stopped, and the traceback if it crashed, so why a bot stopped can be read afterwards."""
    import sys

    if run_dir is None:
        yield
        return
    try:
        log = open(run_dir / LOG_NAME, "a", encoding="utf-8", buffering=1)
    except OSError:
        yield
        return
    out, err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Both(out, log), _Both(err, log)
    print(f"Started {datetime.now():%Y-%m-%d %H:%M:%S}", file=log)
    try:
        yield
    except BaseException:
        try:
            log.write(traceback.format_exc())
        except (OSError, ValueError):
            pass
        raise
    finally:
        sys.stdout, sys.stderr = out, err
        try:
            print(f"Ended {datetime.now():%Y-%m-%d %H:%M:%S}", file=log)
            log.close()
        except (OSError, ValueError):
            pass


def _new_folder(parent: Path, name: str) -> Path:
    """A folder of ``parent``'s by ``name``, made now: ``name-2`` and on if another game, as on
    another of the bot's screens, began in the same second."""
    parent.mkdir(parents=True, exist_ok=True)
    for tries in range(1, 100):
        folder = parent / (name if tries == 1 else f"{name}-{tries}")
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder
    raise FileExistsError(parent / name)


def _is_red(patch: Image.Image) -> bool:
    """Whether the patch is mostly the game's bright red, as the Guess button is with the pin
    down. The patches saved when the bot stopped were about two thirds this red."""
    rgb = np.asarray(patch.convert("RGB")).astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return float(((r > 170) & (g < 90) & (b < 90)).mean()) > RED_SHARE


def _went_black(view: Image.Image) -> bool:
    """A view all but black: Street View has lost its graphics (see :data:`BLACK_SHARE`)."""
    return float((np.asarray(view.convert("L")) < 16).mean()) >= BLACK_SHARE


def _is_blank(image: Image.Image) -> bool:
    """A view with almost no contrast: Street View hasn't drawn the panorama yet."""
    return float(np.asarray(image.convert("L")).std()) < 8.0


def sharpness(image: Image.Image) -> float:
    """Variance of the Laplacian with the view shrunk to :data:`SHARPNESS_WIDTH` pixels wide."""
    grey = np.asarray(image.convert("L"))
    height = max(1, round(grey.shape[0] * SHARPNESS_WIDTH / grey.shape[1]))
    small = cv2.resize(grey, (SHARPNESS_WIDTH, height), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def _is_drawn(view: Image.Image) -> bool:
    return not _is_blank(view) and sharpness(view) >= BLURRED
