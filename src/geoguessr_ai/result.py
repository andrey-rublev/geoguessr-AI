"""Read the real location off OpenGuessr's result screen, using only pixels.

After a guess, the game shows a map with our red pin, a black flag on the answer, and a
line between them. The map is Web Mercator, so once its projection is known the flag's
pixel gives the answer. The view is usually zoomed in too far to recognise coastlines (see
:mod:`.mapcal`), so the reader zooms out one wheel notch at a time around a fixed point.
Every notch halves the map's scale, which the markers confirm as they draw together, so
the flag can still be measured at the most zoomed-in level where it stands clear of the pin.
The notch that reaches the map's widest view goes only part of the way, which the markers
measure too, and the first view is always at a whole zoom level, which puts right a step
counted wrongly.

In a multiplayer room the result map shows every player's pin, each with a name beside it, ours
saying You. And it shows for only a few seconds, before the standings, whatever the host does: too
few to zoom out to the world, which went wrong on 43 of 50 live rounds. But one view is enough. We
know where our pin is, so the map's zoom level is all that's missing for the flag's offset from it
to give the answer, and the towns it names tell that (see :func:`map_by_towns`), or else its coasts
(see :func:`map_by_coasts`). On the saved rounds whose first view showed the markers, that answered
27 of 30 in rooms, and on 26 of 29 solo rounds it came within a median of 4 km of the answer read
by zooming out. Only if it can't does the reader take all the views it can, as fast as the map
zooms, and work them out afterwards. Zoomed out, a miscounted notch can double the answer's
distance from our pin and still pass the checks.

An answer is only returned after checks: the recognised map must put our pin where we
clicked, at a whole zoom level if it is the first view, and measurements from more zoomed-in
levels must agree with the flag's offset from our pin on it. When in doubt, the reader
returns no answer rather than a wrong one.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from .config import Layout, Point, Region
from .geo import EARTH_RADIUS_KM, haversine_km, inverse_mercator, mercator_xy
from .knowledge.places import place_key
from .knowledge.towns import towns
from .mapcal import MapNotFound, MapProjection, locate_world, water_mask
from .ocr import Word

# The game's two markers at 100% browser scale, traced from real result screens: how red each
# pixel of the pin is, and how dark each pixel of the flag is, from "." (not at all) to "#".
_SHADES = ".-+*#"
PIN_ART = """
.........-+###*+.........
.......+#########*-......
.....-#############*.....
....+###############*....
...+##################...
...######*+++++*######*..
..*#####*-......+######-.
.-#####*.........+######.
.*#####-..........*#####-
.#####*...........-#####*
.#####-............######
.#####.............######
-#####.............######
.#####-............######
.#####*...........-######
.######...........*######
.######*.........+######+
.+######*-......+#######.
..########*+-++########+.
..-####################..
...*##################-..
....##################...
....+################....
.....###############+....
......##############.....
......*############......
.......###########*......
.......-##########.......
........#########-.......
.........#######*........
.........-######.........
..........#####+.........
...........###*..........
............*+...........
"""
FLAG_ART = """
......................
...+**+..............*
..*******..*.#..-***#+
.***********-*******#*
-*********************
.*#**.-*************+*
.###+...-***********+*
.###+......---...***++
.###*............***-.
.###*............***-.
.###*............***+.
.###*............##*+.
.###*............###+.
.####............###+.
.####............###+.
.####++***+-.....###+.
.#############+*####-.
.###################..
.##################-..
.#####*+-*########-...
.####*................
.####*................
.*####-...............
.*####+...............
.*#####*..............
.+#####-..............
.+####+...............
.-####................
..###+................
...++.................
"""


def _template(art: str) -> np.ndarray:
    rows = art.strip().splitlines()
    return np.array([[_SHADES.index(c) / 4 for c in row] for row in rows], dtype=np.float32)


MARKERS = {
    "pin": (_template(PIN_ART), (13.5, 33.5)),  # anchored at the pin's tip
    "flag": (_template(FLAG_ART), (4.5, 29.5)),  # anchored at the foot of the flagpole
    "banner": (_template(FLAG_ART)[:20], (4.5, 29.5)),  # the flag without its pole's foot
}
MIN_SCORES = {"pin": 0.65, "flag": 0.72}
"""Template-match scores that count as seeing a marker. Real markers score 0.8-1.0; the
closest look-alikes on real result screens (labels, borders, buttons) scored up to 0.6."""
ROOM_FLAG, ROOM_BANNER = 0.66, 0.75
"""What counts as the flag in a room, where a player's name can lie across its foot: one so
covered scored 0.70 as a flag and 0.78 by its banner, a map with no flag at most 0.59 and 0.60."""
BLUR = 0.7
"""Screenshot and templates are both blurred this much (in 100%-scale pixels), which makes
matching forgiving of how the browser resamples the icons."""
MIN_MAP_SCORE = 0.6
PLACED_ERROR_KM = 20.0
"""How far our own record of the pin may be off (minimap matching, whole-pixel clicks)."""
APART = 10.0
"""Markers closer than this (in 100%-scale pixels) overlap and can't be measured apart."""
MAX_PINS = 12
"""The most pins looked for on a multiplayer result map, one per player."""
MATCH_WIDTH = 960
"""Result screenshots are shrunk to this width to recognise the world map quickly."""
WHOLE_STEP = 0.25
"""A zoom step the markers measure within this many halvings of a whole number is taken as
whole. Further off, it is the notch that reached the map's widest view, which went 0.62 of a
halving: counted as one, it put 25 answers 1.3 times too far from our pin, one near
Bucharest in Turkey."""
TILE = 256
"""The world's width in pixels at zoom level 0 and 100% scale. The first result view is at a
whole zoom level, so its world is this, at the markers' scale, times a power of two: 96% of
the 2,474 answers read by 24 September put it within 0.005 of a halving of one."""
MIN_TOWN_LETTERS = 4
"""Town names shorter than this, like Ede, match too much by chance."""
MIN_TOWNS = 3
"""How many towns must agree on where a map is for its zoom level to count."""
MIN_TOWN_SPAN = 250
"""How far apart, in pixels at 100% scale, they must be named: ones close together would agree
at several zoom levels."""
TOWN_REACH = 12
"""How far past its name's box, in pixels at 100% scale, the map may have a town's dot."""
TOWN_SPREAD = 0.02
"""How far, in degrees, a town's dot may be from the middle of its photos."""
TOWN_PIN_REACH = 60
"""How far, in pixels at 100% scale, the towns may put where we clicked from our pin, as well as
how far off our record of it may be: they say where the map is only to about a name's width."""
TOWN_ZOOMS = range(3, 18)
"""The zoom levels a first view may be at: wider ones are recognised as the world."""
TOWN_LEVELS = 2
"""How many of the first views to read towns off, should the advert hide the flag on the first."""
COAST_STEP = 8
"""Every how many pixels to look whether the map shows water, to tell its zoom by its coasts."""
COAST_MATCH, COAST_MARGIN = 0.8, 0.1
"""How much of the map must agree with where the world has water, at one zoom level, and how much
more than at any other, to tell the map's zoom by that. Of 29 saved views, the two it answered for
scored 0.93 and 0.97, by 0.26 and 0.14 over the next. A view of all land agrees at every level."""
YOU = re.compile(r"^[\W_]*you[\W_]*$", re.I)
"""What the label beside our own pin says."""
YOU_FROM_PIN = (36, -15)
YOU_REACH = 30
"""Where that label's middle is from the pin's tip, and how far from there it may be, in pixels at
100% scale."""
ROUGH_KM = 20.0
"""An answer that may be further off than this isn't one to learn from (see Answer.rough)."""
ROUGH_PIXELS = 15
"""How many pixels, at 100% scale, a flag placed by the towns or hidden under our pin may be off."""
AD_PANEL = (730, 100, 236)
"""The advert over a multiplayer result map, at 100% scale: its width, its height, and how far
its top is above the page's bottom. It is centred on the page, as measured at 100% and 125%."""
RESULT_SHOWS_S = 8.0
"""How long a multiplayer result map may take to show once the round has ended."""
LOOK_S = 0.1
"""Seconds between looks while waiting for a multiplayer result map to show, or to stop moving."""
ZOOM_SETTLE_S = 1.0
"""How long a notch's zoom may take on a multiplayer result map, whose tiles aren't waited for."""
PIN_RED, PIN_PIXELS = 0.8, 150
"""A pin on the map is at least this many pixels (at 100% scale) at least this red: a quick look
for whether the map still shows, which finding the markers takes too long for between notches."""
RED_STILL = 0.002
"""How little the map's redness may change between looks for its pins to have stopped moving."""
ZOOM_INS = 4
"""Zoom levels to zoom in by, on our pin and then the flag, once the answer is read. The result
map opens at the whole world, about 30 km a pixel, which every saved round's answer was measured
at; 4 levels in, each pixel is about 2 km."""
TELL_ZOOM_PX = 30.0
"""How far off a marker the mouse goes for the first notch in, to tell how far a notch zooms."""
ZOOM_STEP_SLACK = 0.3
"""How far, in zoom levels, the first notch may be measured from a whole number of them."""
MIN_SHIFT_RESPONSE = 0.2
"""How sharply two views of the map must line up for how far it moved between them to count."""
BACK_OUT_PX = 12.0
"""How far, in marker sizes' pixels, the map may stand from where it was once zoomed back out."""
ZOOM_IN_AGREE = 1.5
"""In pixels of the view before, beside a marker's misplacement: how far a measurement one notch
further in may move a marker. Each notch shrinks how far off the last one was as it zooms."""
WHOLE_ZOOM_SLACK = 0.1
"""Halvings a first view may be off a whole zoom level before it is put on one. The markers'
scale that the levels are reckoned from is measured to about 1% (1.243 for 1.25), or 0.01.
A world recognised on the first view this far off one is a wrong fit: two in 900 rounds by
30 September were, both 0.38 off, which put one answer near Tehran instead of in Syria."""


@dataclass(frozen=True)
class Marker:
    x: float
    y: float
    score: float


@dataclass(frozen=True)
class Answer:
    lat: float
    lon: float
    zoom_outs: int
    """Wheel notches the map had been zoomed out by when the flag was measured."""
    rough: bool = False
    """Good enough to show, not to learn from: our pin couldn't be seen to measure from."""
    zoom_ins: int = 0
    """Wheel notches the map was zoomed in by, on the flag, to measure it more closely."""


@dataclass
class Reading:
    answer: Answer | None
    problem: str = ""
    """Why there is no answer, when there isn't one."""
    screenshot: Image.Image | None = None
    """The result screen as it first appeared."""
    zoomed_out: list[Image.Image] = field(default_factory=list)
    """When there is no answer, the result screen after each notch it was zoomed out, to see why."""
    closer: str = ""
    """How measuring the answer again zoomed in went (see :meth:`ResultReader._closer`)."""
    zoomed_in: list[Image.Image] = field(default_factory=list)
    """When that fell short, the map after each notch it was zoomed in, to see why."""


def result_region(layout: Layout) -> Region:
    """The part of the result screen to read: everything the view and the expanded map cover."""
    v, m = layout.view, layout.map_region
    left, top = min(v.left, m.left), min(v.top, m.top)
    right = max(v.left + v.width, m.left + m.width)
    bottom = max(v.top + v.height, m.top + m.height)
    return Region(left, top, right - left, bottom - top)


def marker_shades(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(redness, darkness)`` of every pixel, in [0, 1]: what the pin and flag are made of."""
    px = rgb[..., :3].astype(np.float32)
    red = np.clip((px[..., 0] - np.maximum(px[..., 1], px[..., 2]) - 40) / 120, 0, 1)
    dark = np.clip((160 - px.max(axis=2)) / 110, 0, 1)
    return red, dark


@functools.lru_cache(maxsize=32)
def _scaled_template(name: str, scale: float) -> np.ndarray:
    template, _ = MARKERS[name]
    h, w = template.shape
    size = (max(3, round(w * scale)), max(3, round(h * scale)))
    resized = cv2.resize(template, size, interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(resized, (0, 0), BLUR * scale)


def _window_std(image: np.ndarray, h: int, w: int) -> np.ndarray:
    """Standard deviation of every ``h`` x ``w`` window, laid out like ``cv2.matchTemplate``."""
    sums = cv2.integral(image, sdepth=cv2.CV_64F)
    squares = cv2.integral(image * image, sdepth=cv2.CV_64F)

    def window(table: np.ndarray) -> np.ndarray:
        return table[h:, w:] - table[:-h, w:] - table[h:, :-w] + table[:-h, :-w]

    mean = window(sums) / (h * w)
    return np.sqrt(np.clip(window(squares) / (h * w) - mean * mean, 0, None))


def find_marker(shade: np.ndarray, name: str, scale: float) -> Marker:
    """Best match for the ``"pin"`` (in redness) or ``"flag"`` (in darkness) drawn at ``scale``."""
    found = find_markers(shade, name, scale, most=1)
    return found[0] if found else Marker(0.0, 0.0, -1.0)


def find_markers(
    shade: np.ndarray, name: str, scale: float, at_least: float = -1.0, most: int = MAX_PINS
) -> list[Marker]:
    """The best matches for a marker (see :func:`find_marker`) scoring ``at_least``, best first,
    one to a place: up to ``most`` of them, like every player's pin on a result map."""
    template = _scaled_template(name, scale)
    th, tw = template.shape
    if th > shade.shape[0] or tw > shade.shape[1]:
        return []
    blurred = cv2.GaussianBlur(shade, (0, 0), BLUR * scale)
    result = cv2.matchTemplate(blurred, template, cv2.TM_CCOEFF_NORMED)
    # Featureless windows would otherwise score a meaningless perfect match.
    result[_window_std(blurred, th, tw) < 0.05] = -1.0
    base, (ax, ay) = MARKERS[name]
    sx, sy = tw / base.shape[1], th / base.shape[0]
    found: list[Marker] = []
    while len(found) < most:
        _, score, _, (x, y) = cv2.minMaxLoc(result)
        if score < at_least or (found and score <= -1.0):
            break
        found.append(Marker(x + (ax + 0.5) * sx - 0.5, y + (ay + 0.5) * sy - 0.5, float(score)))
        # The same marker matches again a pixel or two off: look elsewhere for the next.
        result[max(y - th // 2, 0) : y + th // 2 + 1, max(x - tw // 2, 0) : x + tw // 2 + 1] = -1.0
    return found


def find_scale(red: np.ndarray) -> float | None:
    """How big the markers are drawn relative to 100% browser scale, judged by the pin."""

    def best_of(scales) -> tuple[float, float]:
        scores = [find_marker(red, "pin", float(s)).score for s in scales]
        i = int(np.argmax(scores))
        return scores[i], float(scales[i])

    _, coarse = best_of(np.geomspace(0.75, 3.0, 21))
    score, scale = best_of(np.round(coarse * np.linspace(0.96, 1.04, 5), 3))
    return scale if score >= MIN_SCORES["pin"] else None


def map_shift(before: np.ndarray, after: np.ndarray) -> tuple[float, float] | None:
    """How far the map has moved, in pixels, from ``before`` to ``after`` (both RGB views of it),
    to a twentieth of one, by phase correlation; None if they don't look like the same map. The
    top and bottom are left out, where the bar over the page and the advert don't move."""
    h = before.shape[0]
    rows = slice(round(h * 0.1), round(h * 0.8))
    a = cv2.cvtColor(before[rows], cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(after[rows], cv2.COLOR_RGB2GRAY).astype(np.float32)
    window = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    return (float(dx), float(dy)) if response >= MIN_SHIFT_RESPONSE else None


def map_by_towns(words: Sequence[Word], scale: float) -> MapProjection | None:
    """Where a map is, from the towns named in ``words`` alone: at each whole zoom level, the
    position of the map that the most of them agree on. None unless enough do, spread far enough
    apart to tell the zoom by, and nearly as many do at no other level. On 95 saved first views
    this answered 56, and differed from the zoomed-out reader's answer on one of 39, where it
    was right and that reader wrong: our record of where our pin is, which that reader starts
    from, can be 20 km off, so it isn't used here. Each town counts as within its name's box,
    since the map may write a name on any side of its dot."""
    rows = []
    for i, word in enumerate(words):
        key = place_key(word.text)
        if len(key) >= MIN_TOWN_LETTERS:
            box, centre = word.box, word.box.center
            for town in towns().get(key, ()):
                x, y = mercator_xy(*town)
                rows.append((i, x, y, centre.x, centre.y, box.width / 2, box.height / 2))
    if not rows:
        return None
    named = np.array(rows, dtype=np.float64)
    which, mx, my, cx, cy, half_w, half_h = named.T
    best: dict[int, tuple[int, float, float, float]] = {}
    for zoom in TOWN_ZOOMS:
        world = TILE * scale * 2.0**zoom
        tx, ty = cx - mx * world, cy - my * world
        reach = TOWN_REACH * scale + world * TOWN_SPREAD / 360.0
        most = (0, 0.0, 0.0, 0.0)
        for j in range(len(named)):
            dx = (tx - tx[j] + world / 2) % world - world / 2
            agree = (np.abs(dx) <= half_w + half_w[j] + 2 * reach) & (
                np.abs(ty - ty[j]) <= half_h + half_h[j] + 2 * reach
            )
            count = len(set(which[agree].tolist()))
            if count > most[0]:
                span = max(float(np.ptp(cx[agree])), float(np.ptp(cy[agree])))
                # Half the towns' names lie each side of their dots, so the middle is about right.
                most = (count, span, float(np.median(tx[agree])), float(np.median(ty[agree])))
        best[zoom] = most
    zoom = max(best, key=lambda z: best[z][0])
    count, span, origin_x, origin_y = best[zoom]
    others = max(best[z][0] for z in best if z != zoom)
    if count < MIN_TOWNS or span < MIN_TOWN_SPAN * scale or others * 2 > count:
        return None
    return MapProjection(TILE * scale * 2.0**zoom, origin_x, origin_y, True, float(count))


def map_by_coasts(
    rgb: np.ndarray,
    pin: Marker,
    lat: float,
    lon: float,
    scale: float,
    hidden: tuple[int, int, int, int] | None = None,
) -> float | None:
    """The width of the world on a map at a whole zoom level, from its coasts: ``pin`` being at
    (``lat``, ``lon``), each zoom level says where on the map the world has water, and at the right
    one that's where the map shows it. None unless one level fits, and fits better than the rest.
    ``hidden``: the left, top, right and bottom of a part of the map that can't be seen."""
    from global_land_mask import globe

    h, w = rgb.shape[:2]
    ys, xs = np.mgrid[COAST_STEP // 2 : h : COAST_STEP, COAST_STEP // 2 : w : COAST_STEP]
    shows = water_mask(rgb)[ys, xs] > 0
    keep = np.ones(xs.shape, dtype=bool)
    if hidden is not None:
        left, top, right, bottom = hidden
        keep[(xs >= left) & (xs < right) & (ys >= top) & (ys < bottom)] = False
    mx, my = mercator_xy(lat, lon)
    fits = {}
    for zoom in TOWN_ZOOMS:
        world = TILE * scale * 2.0**zoom
        x, y = mx + (xs - pin.x) / world, my + (ys - pin.y) / world
        on_it = keep & (y > 0.02) & (y < 0.98)
        if on_it.sum() >= keep.sum() / 2:
            a_lat, a_lon = inverse_mercator(x[on_it] % 1.0, y[on_it])
            ocean = globe.is_ocean(np.clip(a_lat, -89.9, 89.9), np.clip(a_lon, -179.9, 179.9))
            fits[zoom] = float((ocean == shows[on_it]).mean())
    if len(fits) < 2:
        return None
    best, next_best = sorted(fits, key=fits.get, reverse=True)[:2]
    if fits[best] < COAST_MATCH or fits[best] - fits[next_best] < COAST_MARGIN:
        return None
    return TILE * scale * 2.0**best


def our_labelled_pin(words: Sequence[Word], pins: Sequence[Marker], scale: float) -> Marker | None:
    """The pin that the label You stands beside."""
    you = next((word for word in words if YOU.search(word.text)), None)
    if you is None or not pins:
        return None
    centre = you.box.center
    dx, dy = YOU_FROM_PIN[0] * scale, YOU_FROM_PIN[1] * scale

    def away(pin: Marker) -> float:
        return math.dist((pin.x + dx, pin.y + dy), (centre.x, centre.y))

    near = min(pins, key=away)
    return near if away(near) <= YOU_REACH * scale else None


def _km_per_px(world_px: float, lat: float) -> float:
    return 2 * math.pi * EARTH_RADIUS_KM * math.cos(math.radians(lat)) / world_px


def _wrap_lon(lon: float) -> float:
    return (lon + 180.0) % 360.0 - 180.0


def _zoom_off(world_px: float, scale: float) -> float:
    """Halvings ``world_px`` is off the nearest whole zoom level, at the markers' ``scale``."""
    levels = math.log2(world_px / (TILE * scale))
    return levels - round(levels)


def _whole_zoom(world_px: float, scale: float) -> float:
    """The width of the world at the whole zoom level nearest ``world_px``, unless it is within
    how well the markers' scale is measured of one already."""
    off = _zoom_off(world_px, scale)
    return world_px if abs(off) <= WHOLE_ZOOM_SLACK else world_px / 2.0**off


@dataclass
class _Level:
    rgb: np.ndarray
    pin: Marker | None
    flag: Marker | None
    halvings: float
    """How many times the map's scale had halved since the first level."""
    pins: list[Marker] = field(default_factory=list)
    """On a multiplayer result map, every pin, which ours is among."""


class ResultReader:
    """Reads answers off result screens, remembering the markers' size between rounds."""

    def __init__(
        self,
        screen,
        controls,
        region: Region,
        *,
        max_zoom_outs: int = 15,
        settle_checks: int = 12,
        page: Region | None = None,
        read_words: Callable[[Image.Image], list[Word]] | None = None,
        zoom_ins: int = ZOOM_INS,
    ) -> None:
        """``page``: where the game's page is, in a room, where an advert covers part of the map.
        ``read_words``: reads the towns a map names, to tell its zoom by them."""
        self.screen = screen
        self.controls = controls
        self.region = region
        self.page = page
        self.read_words = read_words
        self.max_zoom_outs = max_zoom_outs
        self.zoom_ins = zoom_ins
        self.settle_checks = settle_checks
        self.scale: float | None = None
        self._notes: list[str] = []
        self._views: list[Image.Image] = []
        self._step = 1
        self._back: np.ndarray | None = None

    def read(
        self,
        placed_lat: float,
        placed_lon: float,
        *,
        crowded: bool = False,
        abort: Callable[[], bool] | None = None,
    ) -> Reading:
        """Find the answer; ``placed_lat``/``placed_lon`` is where our pin was dropped. With
        ``crowded``, other players' pins show too, and the map is about to go. ``abort`` says
        when to stop zooming out, as when it has gone and the next round begun."""
        self.controls.move(self.region.center)
        reading = Reading(None, "the result map never lined up with the world map")
        if crowded:
            first = self._first_view(abort)
            if first is None:
                reading.problem = "the result map never showed"
                return reading
            reading.screenshot = Image.fromarray(first)
            answer = self._answer_on_view(first, placed_lat, placed_lon)
            if answer is not None:
                reading.answer, reading.problem = answer, ""
                return reading
            views = self._hurried_views(first, reading, abort)
        else:
            views = self._settled_views(reading, abort)
        levels: list[_Level] = []
        step = 1.0  # scale halvings per whole notch, re-measured whenever the markers allow
        for rgb in views:
            if not levels:
                reading.screenshot = Image.fromarray(rgb)
            elif np.abs(rgb.astype(np.int16) - levels[-1].rgb).mean() < 0.5:
                break  # the map won't zoom out any further
            pin, flag = self._markers(rgb, crowded)
            pins = []
            if crowded:  # which pin is ours only the recognised map can say
                pins, pin = self._pins(rgb), None
            halvings = 0.0
            if levels:
                measured = self._halvings_between(levels[-1], pin, flag)
                if measured is not None and measured.is_integer():
                    step = measured
                halvings = levels[-1].halvings + (step if measured is None else measured)
            levels.append(_Level(rgb, pin, flag, halvings, pins))
            if crowded and 1 < len(levels) <= TOWN_LEVELS:  # the first has been tried already
                answer = self._answer_on_view(rgb, placed_lat, placed_lon, len(levels) - 1)
                if answer is not None:
                    reading.answer, reading.problem = answer, ""
                    break
            projection = self._locate(rgb)
            # The first view is at a whole zoom level, so a world recognised on it at another
            # size is a wrong fit that only happened to put our pin where it is: look further out.
            if projection and len(levels) == 1 and self.scale:
                if abs(_zoom_off(projection.world_px, self.scale)) > WHOLE_ZOOM_SLACK:
                    projection = None
            if projection and crowded and self.scale:  # no pin seen yet, none to tell ours by
                levels[-1].pin = self._our_pin(projection, levels[-1], placed_lat, placed_lon)
                self._trace_back(levels, projection.to_pixel(placed_lat, placed_lon, rgb.shape[1]))
            if projection and self._shows_our_pin(projection, levels[-1], placed_lat, placed_lon):
                reading.answer, reading.problem = self._answer(
                    levels, projection, placed_lat, placed_lon
                )
                if reading.answer is not None and not crowded:
                    self._notes, self._views = [], []
                    reading.answer = self._closer(
                        reading.answer, projection, levels[-1], len(levels) - 1, abort
                    )
                    reading.closer = "; ".join(self._notes)
                    if reading.answer.zoom_ins < self.zoom_ins:
                        reading.zoomed_in = self._views
                break
        if reading.answer is None:
            reading.zoomed_out = [Image.fromarray(level.rgb) for level in levels[1:]]
        return reading

    def _closer(
        self,
        answer: Answer,
        projection: MapProjection,
        level: _Level,
        zoom_outs: int,
        abort: Callable[[], bool] | None,
    ) -> Answer:
        """The answer measured again, zoomed in :attr:`zoom_ins` wheel notches on our pin, then,
        back out, on the flag: the flag's offset from our pin, so measured, is as many times
        finer. Both have to be, as the answer is measured from the pin, whose place on the map is
        only as good as a pixel too. The answer as it was is kept if either can't be, or the map
        doesn't come back to as it was between the two."""
        pin, flag = level.pin, level.flag
        if self.zoom_ins <= 0:
            return answer
        if pin is None or flag is None or answer.zoom_outs != zoom_outs:
            self._notes.append("measured further in already")
            return answer  # where the markers would overlap here
        if math.dist((pin.x, pin.y), (flag.x, flag.y)) < APART * self.scale:
            self._notes.append("the pin and flag overlap")
            return answer
        on_pin = self._measured_closely(level.rgb, 0, (pin.x, pin.y), abort, back=True)
        if on_pin is None:
            return answer
        # Zoomed back out, the map can stand a few pixels from where it was, which lining the
        # two views up tells to a twentieth of one.
        shift = map_shift(level.rgb, self._back)
        if shift is None or math.hypot(*shift) > BACK_OUT_PX * self.scale:
            self._notes.append("zoomed back out, the map was somewhere else")
            return answer
        start = (flag.x + shift[0], flag.y + shift[1])
        on_flag = self._measured_closely(self._back, 1, start, abort, back=False)
        if on_flag is None:
            return answer
        (px, py), pin_notches = on_pin
        (fx, fy), flag_notches = on_flag
        fx, fy = fx - shift[0], fy - shift[1]
        # Put right by as much as the flag's offset from our pin was mismeasured: a recognised
        # map's size can be a little out, which an offset of hundreds of pixels would feel.
        dx = (fx - flag.x) - (px - pin.x)
        dy = (fy - flag.y) - (py - pin.y)
        mx, my = mercator_xy(answer.lat, answer.lon)
        world = projection.world_px
        a_lat, a_lon = inverse_mercator(mx + dx / world, min(max(my + dy / world, 0.0), 1.0))
        levels = min(pin_notches, flag_notches)
        lat, lon = float(a_lat), _wrap_lon(float(a_lon))
        self._notes.append(f"moved {haversine_km(answer.lat, answer.lon, lat, lon):.1f} km")
        return Answer(lat, lon, answer.zoom_outs, answer.rough, levels)

    def _measured_closely(
        self,
        rgb: np.ndarray,
        which: int,
        start: tuple[float, float],
        abort: Callable[[], bool] | None,
        back: bool,
    ) -> tuple[tuple[float, float], int] | None:
        """Where a marker (0 our pin, 1 the flag) is on the map ``rgb`` shows, to a fraction of a
        pixel, and how many zoom levels in it was measured at; None if it couldn't be.

        A notch of the wheel zooms the map in about the mouse, by twice or four times as the
        browser takes it, so the first notch measures that: the mouse is put :data:`TELL_ZOOM_PX`
        off the marker, which it then stands that many times as far off. Each notch after is
        with the mouse on the marker, which then stands off it by as many times as it was
        mismeasured by, put right in the map as first seen, until it is :attr:`zoom_ins` zoom
        levels in. Each measurement must agree with the one before (see :data:`ZOOM_IN_AGREE`).
        With ``back``, the map is zoomed out again, notch by notch, the way it came."""
        h, w = rgb.shape[:2]
        name = ("pin", "flag")[which]
        x, y = start
        cx, cy = w / 2, h / 2
        off = math.hypot(cx - x, cy - y)
        if not (2 <= x < w - 2 and 2 <= y < h - 2) or off < 1:
            self._notes.append(f"{name} 0 levels (off the map)")
            return None
        reach = TELL_ZOOM_PX * self.scale
        mouse = (round(x + (cx - x) / off * reach), round(y + (cy - y) / off * reach))
        # The map as first seen, from the one in view: first = a + view / grow.
        a, grow, levels, at, why = (0.0, 0.0), 1.0, 0, (x, y), ""
        mice: list[Point] = []
        view = rgb
        while levels < self.zoom_ins and len(mice) < self.zoom_ins:
            if abort is not None and abort():
                why = "time ran out"
                break
            point = Point(self.region.left + mouse[0], self.region.top + mouse[1])
            self.controls.scroll(point, 1)
            now_rgb = self._settled_grab()
            self._views.append(Image.fromarray(now_rgb))
            if np.abs(now_rgb.astype(np.int16) - view).mean() < 0.5:
                why = f"notch {len(mice) + 1} wasn't taken"
                break
            mice.append(point)
            view = now_rgb
            marker = self._markers(view)[which]
            if marker is None or not (2 <= marker.x < w - 2 and 2 <= marker.y < h - 2):
                why = f"lost it at notch {len(mice)}"
                break
            if len(mice) == 1:  # how far the notch zoomed, by how far off the mouse it put it
                times = math.dist((marker.x, marker.y), mouse) / math.dist(mouse, (x, y))
                step = round(math.log2(times)) if times > 1 else 0
                if step < 1 or abs(math.log2(times) - step) > ZOOM_STEP_SLACK:
                    why = f"the first notch zoomed {times:.2f} times"
                    break
                self._step = step
            g = 2.0**self._step
            a = (a[0] + mouse[0] * (1 - 1 / g) / grow, a[1] + mouse[1] * (1 - 1 / g) / grow)
            grow *= g
            now = (a[0] + marker.x / grow, a[1] + marker.y / grow)
            allowed = (ZOOM_IN_AGREE + 4 * self.scale) * g / grow
            if math.dist(now, at) > allowed:
                why = (
                    f"moved {math.dist(now, at):.2f} px at notch {len(mice)}, against {allowed:.2f}"
                )
                break
            at, levels = now, levels + self._step
            mouse = (round(marker.x), round(marker.y))
        self._notes.append(f"{name} {levels} levels" + (f" ({why})" if why else ""))
        if back:
            for point in reversed(mice):
                self.controls.scroll(point, -1)
            self._back = self._settled_grab() if mice else rgb
        return (at, levels) if levels else None

    def _answer_on_view(self, rgb: np.ndarray, lat: float, lon: float, zoom_outs: int = 0):
        """The answer from one view of a multiplayer result map, if it says enough: the flag's
        offset from our pin, once the towns it names, or else its coasts, tell its zoom."""
        _, flag = self._markers(rgb, crowded=True)
        pins = self._pins(rgb)
        if flag is None or self.scale is None:
            return None
        words = [] if self.read_words is None else self.read_words(Image.fromarray(rgb))
        ours = our_labelled_pin(words, pins, self.scale)
        projection = map_by_towns(words, self.scale)
        if projection is None:
            pin = ours or (pins[0] if len(pins) == 1 else None)
            if pin is None:
                return None
            world = map_by_coasts(rgb, pin, lat, lon, self.scale, self._advert())
            if world is None:
                return None
            return self._offset_answer(flag, pin, world, lat, lon, zoom_outs)
        return self._answer_by_towns(rgb, projection, flag, ours, pins, lat, lon, zoom_outs)

    def _answer_by_towns(
        self,
        rgb: np.ndarray,
        projection: MapProjection,
        flag: Marker,
        ours: Marker | None,
        pins: Sequence[Marker],
        lat: float,
        lon: float,
        zoom_outs: int,
    ) -> Answer | None:
        """The answer on a map placed by the towns it names, which must put where we clicked
        about where our pin is. With no pin there, it must be where the game has hidden it: under
        the flag, then, or the advert, and the answer is only as good as the towns or the flag."""
        width, world = rgb.shape[1], projection.world_px
        reach = TOWN_PIN_REACH * self.scale + 25.0 / _km_per_px(world, lat)
        if ours is None and pins:
            nearest = min(pins, key=lambda pin: self._off(projection, pin, lat, lon, width))
            ours = nearest if self._off(projection, nearest, lat, lon, width) <= reach else None
        if ours is not None:
            if self._off(projection, ours, lat, lon, width) > reach:
                return None
            return self._offset_answer(flag, ours, world, lat, lon, zoom_outs)
        off = ROUGH_PIXELS * self.scale * _km_per_px(world, lat)
        clicked = projection.to_pixel(lat, lon, width)
        if math.dist(clicked, (flag.x, flag.y)) <= reach:
            return Answer(lat, lon, zoom_outs, off > ROUGH_KM)
        advert = self._advert()
        if advert is None:
            return None
        left, top, right, bottom = advert
        x, y = clicked
        if not (left - reach <= x <= right + reach and top - reach <= y <= bottom):
            return None
        a_lat, a_lon = projection.to_latlon(flag.x, flag.y)
        return Answer(float(a_lat), _wrap_lon(float(a_lon)), zoom_outs, off > ROUGH_KM)

    @staticmethod
    def _offset_answer(
        flag: Marker, pin: Marker, world: float, lat: float, lon: float, zoom_outs: int
    ) -> Answer:
        """Where the flag is, ``world`` pixels being the width of the world, from where we know
        ``pin`` to be."""
        mx, my = mercator_xy(lat, lon)
        y = min(max(my + (flag.y - pin.y) / world, 0.0), 1.0)
        a_lat, a_lon = inverse_mercator(mx + (flag.x - pin.x) / world, y)
        return Answer(a_lat, _wrap_lon(a_lon), zoom_outs)

    def _settled_views(self, reading: Reading, abort: Callable[[], bool] | None):
        """Each view of the map, zooming out a notch at a time as each is worked out."""
        for zoom_outs in range(self.max_zoom_outs + 1):
            if abort is not None and abort():
                reading.problem = "the result map went before the answer was read"
                return
            if zoom_outs:
                self.controls.scroll(self.region.center, -1)
            yield self._settled_grab()

    def _hurried_views(
        self, first: np.ndarray, reading: Reading, abort: Callable[[], bool] | None
    ) -> list[np.ndarray]:
        """All the views of the map there is time for before it goes, with no working out on
        the way: the ``first``, then a notch further out each, without waiting for tiles until
        the last, at the map's widest, which is the one to recognise."""
        views = [first]
        for _ in range(self.max_zoom_outs):
            if abort is not None and abort():
                reading.problem = "the result map went before the answer was read"
                return views
            self.controls.scroll(self.region.center, -1)
            rgb, red = self._zoomed_grab()
            quick = (red > PIN_RED).sum() >= PIN_PIXELS * (self.scale or 1.0) ** 2
            if not quick and not self._shows_markers(rgb):  # only then is it worth the time
                reading.problem = "the result map went before the answer was read"
                return views
            if np.abs(rgb.astype(np.int16) - views[-1]).mean() < 0.5:
                break  # the map won't zoom out any further
            views.append(rgb)
        rgb = self._settled_grab()
        if self._shows_markers(rgb):
            views[-1] = rgb
        return views

    def _first_view(self, abort: Callable[[], bool] | None) -> np.ndarray | None:
        """The result map as soon as it shows, once its tiles are in or about to go; None if it
        doesn't show, as when the round goes straight to the standings. It's the flag that says
        so: a pin alone can be ours on the map we've just left, and on 12 of 44 live rounds, the
        view taken on seeing one was the map on its way to the result, with no markers yet at all.
        A view with a pin alone will do if no flag ever shows, as when the advert hides it."""
        start, pin_alone = self.controls.now(), None
        while self.controls.now() - start < RESULT_SHOWS_S:
            if abort is not None and abort():
                return pin_alone
            rgb = np.asarray(self.screen.grab(self.region).convert("RGB"))
            pin, flag = self._markers(rgb, crowded=True)
            if flag is not None:
                return self._tiles_in(rgb)
            if pin is not None:
                pin_alone = rgb
            self.controls.sleep(LOOK_S)
        return pin_alone

    def _tiles_in(self, rgb: np.ndarray) -> np.ndarray:
        """The map once it stops changing, for at most a few looks: the markers won't move."""
        for _ in range(self.settle_checks // 2):
            self.controls.sleep(0.25)
            current = np.asarray(self.screen.grab(self.region).convert("RGB"))
            if np.abs(current.astype(np.int16) - rgb).mean() < 1.0:
                return current
            rgb = current
        return rgb

    def _zoomed_grab(self) -> tuple[np.ndarray, np.ndarray]:
        """The map once its pins stop moving after a notch of the wheel, and its redness."""
        rgb = np.asarray(self.screen.grab(self.region).convert("RGB"))
        red = marker_shades(rgb)[0]
        start = self.controls.now()
        while self.controls.now() - start < ZOOM_SETTLE_S:
            self.controls.sleep(LOOK_S)
            rgb = np.asarray(self.screen.grab(self.region).convert("RGB"))
            before, red = red, marker_shades(rgb)[0]
            if np.abs(red - before).mean() < RED_STILL:
                break
        return rgb, red

    def _shows_markers(self, rgb: np.ndarray) -> bool:
        """Whether a pin or the flag shows, as they do while the result map does."""
        pin, flag = self._markers(rgb, crowded=True)
        return pin is not None or flag is not None

    def _settled_grab(self) -> np.ndarray:
        """Grab the result map once tiles have loaded and animations have finished."""
        self.controls.sleep(0.5)
        previous = np.asarray(self.screen.grab(self.region).convert("RGB"))
        for _ in range(self.settle_checks):
            self.controls.sleep(0.25)
            current = np.asarray(self.screen.grab(self.region).convert("RGB"))
            if np.abs(current.astype(np.int16) - previous).mean() < 1.0:
                return current
            previous = current
        return previous

    def _advert(self) -> tuple[int, int, int, int] | None:
        """The left, top, right and bottom of the advert over a multiplayer result map, in the
        region's pixels."""
        if self.page is None:
            return None
        s = self.scale or 1.0
        width, height, above = (round(size * s) for size in AD_PANEL)
        left = self.page.left + (self.page.width - width) // 2 - self.region.left
        top = self.page.bottom - above - self.region.top
        return left, top, left + width, top + height

    def _shades(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What the markers are made of (see :func:`marker_shades`), but for under the advert,
        whose pictures can look like one and which can hide one."""
        red, dark = marker_shades(rgb)
        advert = self._advert()
        if advert is not None:
            left, top, right, bottom = advert
            for shade in (red, dark):
                shade[max(top, 0) : max(bottom, 0), max(left, 0) : max(right, 0)] = 0
        return red, dark

    def _markers(
        self, rgb: np.ndarray, crowded: bool = False
    ) -> tuple[Marker | None, Marker | None]:
        """Our pin and the flag, if they show. With ``crowded``, as in a room, a player's name
        may lie across the flag's foot."""
        red, dark = self._shades(rgb)
        if self.scale is None:
            self.scale = find_scale(red)
            if self.scale is None:
                return None, None
        pin = find_marker(red, "pin", self.scale)
        flag = find_marker(dark, "flag", self.scale)
        found_flag = flag if flag.score >= MIN_SCORES["flag"] else None
        if crowded and found_flag is None:
            banner = find_marker(dark, "banner", self.scale)
            if flag.score >= ROOM_FLAG:
                found_flag = flag
            elif banner.score >= ROOM_BANNER:
                found_flag = banner
        return (pin if pin.score >= MIN_SCORES["pin"] else None), found_flag

    def _pins(self, rgb: np.ndarray) -> list[Marker]:
        """Every pin on a result map, as on a multiplayer one, where all players' show."""
        if self.scale is None:
            return []
        red, _ = self._shades(rgb)
        return find_markers(red, "pin", self.scale, MIN_SCORES["pin"])

    def _halvings_between(
        self, before: _Level, pin: Marker | None, flag: Marker | None
    ) -> float | None:
        """Scale halvings since the previous level, measured from how the markers drew closer:
        a whole number unless the map reached its widest view. None if they can't say."""
        if not (before.pin and before.flag and pin and flag):
            return None
        after = math.dist((pin.x, pin.y), (flag.x, flag.y))
        if after < APART * self.scale:
            return None
        drawn_in = math.dist((before.pin.x, before.pin.y), (before.flag.x, before.flag.y)) / after
        halvings = max(0.0, math.log2(drawn_in))
        whole = float(round(halvings))
        return whole if abs(halvings - whole) < WHOLE_STEP else halvings

    def _locate(self, rgb: np.ndarray) -> MapProjection | None:
        h, w = rgb.shape[:2]
        small = rgb
        if w > MATCH_WIDTH:
            size = (MATCH_WIDTH, round(h * MATCH_WIDTH / w))
            small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        try:
            p = locate_world(small, max_world=3.0)
        except MapNotFound:
            return None
        if p.score < MIN_MAP_SCORE:
            return None
        fx, fy = small.shape[1] / w, small.shape[0] / h
        return MapProjection(
            p.world_px / fx,
            (p.origin_x + 0.5) / fx - 0.5,
            (p.origin_y + 0.5) / fy - 0.5,
            p.wraps,
            p.score,
        )

    def _shows_our_pin(
        self, projection: MapProjection, level: _Level, lat: float, lon: float
    ) -> bool:
        """Whether the recognised map puts our pin where it really is."""
        flag = level.flag
        beside = flag and [
            pin
            for pin in level.pins
            if math.dist((pin.x, pin.y), (flag.x, flag.y)) < APART * self.scale
        ]
        if level.pin:
            target, slack = level.pin, 0.0
        elif beside:  # a pin by the flag, among other players': judged as ours is, by itself
            target, slack = (
                min(beside, key=lambda pin: math.dist((pin.x, pin.y), (flag.x, flag.y))),
                0.0,
            )
        elif flag:  # after a close guess the flag is drawn over the pin
            target, slack = flag, APART * self.scale
        else:
            return False
        off = self._off(projection, target, lat, lon, level.rgb.shape[1])
        return off <= self._reach(projection, lat) + slack

    def _our_pin(
        self, projection: MapProjection, level: _Level, lat: float, lon: float
    ) -> Marker | None:
        """Of every pin on the level, the nearest to where the recognised map puts ours, if
        any is within reach of it."""
        width, reach = level.rgb.shape[1], self._reach(projection, lat)
        offs = [(self._off(projection, pin, lat, lon, width), pin) for pin in level.pins]
        near = [(off, pin) for off, pin in offs if off <= reach]
        return min(near, key=lambda found: found[0])[1] if near else None

    def _trace_back(self, levels: list[_Level], placed: tuple[float, float]) -> None:
        """Find our pin on the levels before the last, from where the last puts it: our pin
        there if it shows, or else ``placed``, where the recognised map puts where we clicked,
        as when the flag is drawn over it after a close guess. Each notch out drew the map in
        towards the middle, where the wheel turned, so on each level before, our pin was as
        many times further out: the pin nearest there is ours. Zoomed in, those levels can
        tell the flag from our pin, which the recognised map can't after a close guess."""
        last = levels[-1]
        h, w = last.rgb.shape[:2]
        cx, cy = w / 2, h / 2
        px, py = (last.pin.x, last.pin.y) if last.pin else placed
        for level in levels[:-1]:
            if level.pin is not None or not level.pins:
                continue
            grow = 2.0 ** (last.halvings - level.halvings)
            x, y = cx + (px - cx) * grow, cy + (py - cy) * grow
            near = min(level.pins, key=lambda pin: math.dist((pin.x, pin.y), (x, y)))
            if math.dist((near.x, near.y), (x, y)) <= (4 + APART) * self.scale * grow:
                level.pin = near

    @staticmethod
    def _off(
        projection: MapProjection, marker: Marker, lat: float, lon: float, width: int
    ) -> float:
        """Pixels between ``marker`` and where the recognised map puts (``lat``, ``lon``)."""
        x, y = projection.to_pixel(lat, lon, width)
        dx = x - marker.x
        if projection.wraps:
            dx = (dx + projection.world_px / 2) % projection.world_px - projection.world_px / 2
        return math.hypot(dx, y - marker.y)

    def _reach(self, projection: MapProjection, lat: float) -> float:
        """How far from where we clicked our pin may be found: a marker's misplacement, plus
        how far off our own record of it may be (see :data:`PLACED_ERROR_KM`)."""
        return 4 * self.scale + PLACED_ERROR_KM / _km_per_px(projection.world_px, lat)

    def _answer(
        self, levels: list[_Level], projection: MapProjection, lat: float, lon: float
    ) -> tuple[Answer | None, str]:
        last = levels[-1]
        h, w = last.rgb.shape[:2]
        mx, my = mercator_xy(lat, lon)
        # Levels before the last are at whole zoom levels, whatever the steps counted to it.
        first_world = _whole_zoom(projection.world_px * 2.0**last.halvings, self.scale)
        estimates = []  # (zoom_outs, lat, lon, km per pixel), most zoomed-in first
        for zoom_outs, level in enumerate(levels):
            pin, flag = level.pin, level.flag
            if (
                not (pin and flag)
                or math.dist((pin.x, pin.y), (flag.x, flag.y)) < APART * self.scale
            ):
                continue
            if not all(2 <= m.x < w - 2 and 2 <= m.y < h - 2 for m in (pin, flag)):
                continue
            # The flag's offset from our pin, at this level's scale, starting from where we clicked.
            # The first view is at a whole zoom level, recognised or not: a recognised size a
            # tenth of a percent out is half a pixel across the world, 15 km.
            world = (
                projection.world_px
                if level is last and zoom_outs
                else first_world / 2.0 ** round(level.halvings)
            )
            y = min(max(my + (flag.y - pin.y) / world, 0.0), 1.0)
            a_lat, a_lon = inverse_mercator(mx + (flag.x - pin.x) / world, y)
            estimates.append((zoom_outs, a_lat, _wrap_lon(a_lon), _km_per_px(world, a_lat)))
        # Measurements further in rest on the zoom steps counted since, so a miscounted step moves
        # them together. What counts none is the flag's offset from our pin on the recognised map,
        # or, where the two overlap there, the flag's place on it, which is only as good as the
        # map's fit: the pin had to be within as much of where we clicked.
        offset = estimates[-1] if estimates and estimates[-1][0] == len(levels) - 1 else None
        place = None
        if last.flag:
            a_lat, a_lon = projection.to_latlon(last.flag.x, last.flag.y)
            kmpp = _km_per_px(projection.world_px, a_lat)
            place = (len(levels) - 1, a_lat, _wrap_lon(a_lon), kmpp)
            estimates.append(place)
        if not estimates:
            return None, "couldn't see the flag on the result map"
        if len(estimates) == 1:
            zoom_outs, a_lat, a_lon, _ = estimates[0]
            return Answer(a_lat, a_lon, zoom_outs), ""

        def agree(e, o) -> bool:
            allowed = 3 * self.scale * max(e[3], o[3]) + PLACED_ERROR_KM
            if place is e or place is o:  # as far off as the pin was let be, beside the flag
                allowed += (4 + APART) * self.scale * place[3]
            return haversine_km(e[1], e[2], o[1], o[2]) <= allowed

        for e in estimates:
            judges = [place] if e is offset else [offset or place]
            if not any(judges):  # the flag is gone from the recognised map: any two will do
                judges = estimates
            if any(o is not None and o is not e and agree(e, o) for o in judges):
                return Answer(e[1], e[2], e[0]), ""
        return None, "the zoom levels disagree about where the flag is"
