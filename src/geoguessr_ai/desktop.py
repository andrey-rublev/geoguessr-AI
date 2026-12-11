"""The desktop app: a window to start the bot from and watch it play, with no terminal.

The window is a page (``desktop.html``) that Edge or Chrome shows as an app of its own, with no
tabs or address bar, served from this computer to itself alone. So it needs nothing installed:
Windows comes with Edge. The page can start programs through this server, so only it may talk to
the server: it listens on this computer only, and every request must carry a secret that the
window is opened with. Closing the window stops the bot and ends the app.

    geoguessr-ai app              # open it
    geoguessr-ai app --shortcut   # put an icon for it on the desktop and in the Start menu
"""

from __future__ import annotations

import ctypes
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import util
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from global_land_mask import globe

from .botrun import (
    HIDDEN,
    NO_WINDOW,
    PLACES,
    BotRun,
    Choices,
    _bot_program,
    _end_process_tree,
)
from .config import REPO, wsl_command, wsl_distros
from .fetch import PACKS
from .geo import inverse_mercator, mercator_xy
from .lineup import BY_NAME, DEFAULT, LINEUP, MODELS, brain_name

PAGE = Path(__file__).with_name("desktop.html")
BORDERS = Path(__file__).with_name("knowledge") / "borders.json"
ICON = Path(__file__).with_name("desktop.ico")
APP_DIR = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "geoguessr-ai"
RUNNING = APP_DIR / "running.json"
"""Where the app that's running can be found, so that opening it again opens a window on that."""
LAST_CHOICES = APP_DIR / "choices.json"
WINDOW_PROFILE = APP_DIR / "window"
"""The window's own browser profile, apart from yours, where it remembers its size and place."""
WINDOW_SIZE = "1280,860"
FIRST_WINDOW_S = 60.0
"""How long the first window may take to open before giving up."""
WINDOW_GONE_S = 5.0
"""How long the app lasts with no window open, which a window reloading needn't end it."""
STILL_HERE_S = 2.0
"""How often to write to a window with nothing to say, which shows when it has closed."""
SCREENS_SEEN_AT = " ".join(f"http://localhost:{6079 + n}" for n in range(1, len(HIDDEN) + 1))
"""Where the window may show each hidden screen: scripts/wsl_screen.sh's viewer, at port 6080 for
the first, 6081 for the second and so on."""
MAX_REQUEST = 10_000
LOG_NAME = "app.log"
MUTEX = "geoguessr-AI"
"""The AppMutex of installer/geoguessr-AI.iss."""
CHART_COLUMNS = 180
LAND_LEVELS = 8
"""How many times the chart's dots may halve as it's zoomed in: to about the land mask's own."""
LAND_MOST = 800
"""The most rows or columns of dots a window may ask for at once."""
CHART_NORTH, CHART_SOUTH = 78.0, -58.0
"""The chart runs from here to here: Street View goes no further, bar a few rounds in the Arctic.
On Mercator's projection, like OpenGuessr's map and sailors' charts."""
FETCHING = re.compile(r"^(?:Fetching|Getting) (.+?)(?:: (\d+)%|\.\.\.)$")


def land_rows(
    columns: int = CHART_COLUMNS,
    first_row: int = 0,
    first_column: int = 0,
    rows: int | None = None,
    across: int | None = None,
) -> list[str]:
    """Which dots of the chart are on land, row by row, as 1s and 0s, with ``columns`` of them
    round the world: all of them, or ``rows`` by ``across`` of them, from those firsts. Every
    other row is half a dot along, as in a halftone print. The dots are spaced alike across and
    down the chart."""
    _, top = mercator_xy(CHART_NORTH, 0.0)
    _, bottom = mercator_xy(CHART_SOUTH, 0.0)
    last_row = round((bottom - top) * columns)
    if rows is not None:
        last_row = min(first_row + rows, last_row)
    last_column = columns if across is None else min(first_column + across, columns)
    if first_row >= last_row or first_column >= last_column:
        return []
    y, x = np.mgrid[first_row:last_row, first_column:last_column].astype(np.float64)
    x = ((x + 0.5 + 0.5 * (y % 2 == 1)) / columns) % 1.0
    lat, lon = inverse_mercator(x, top + (y + 0.5) / columns)
    land = globe.is_land(np.clip(lat, -89.9, 89.9), np.clip(lon, -179.9, 179.9))
    return ["".join("1" if dot else "0" for dot in row) for row in land]


def download_mb(name: str) -> int | None:
    """How much downloading a model takes beyond the one the app downloads first, in MB: its own
    pack and those it goes on from."""
    size, pack = 0, PACKS.get(name)
    while pack is not None and name != DEFAULT:
        size += pack.size
        name = pack.after
        pack = PACKS.get(name) if name else None
    return round(size / 1e6) or None


def model_is_here() -> bool:
    """Whether it has the model the app downloads, to play with by default."""
    return BY_NAME[DEFAULT].is_here()


def models_here(look_closely: bool = True) -> dict[str, bool]:
    """Which of the models in the lineup can play, by name. Not ``look_closely``, by whether
    their files are here alone, which is quick."""
    return {
        brain.name: brain.is_here() if look_closely else (MODELS / brain.file).exists()
        for brain in LINEUP
    }


def wsl_is_there() -> bool:
    """Whether Windows has its Linux, with an Ubuntu in it, for the bot's screen to be on."""
    return any(name.lower().startswith("ubuntu") for name in wsl_distros())


def ubuntu_is_set_up() -> bool:
    """Whether the bot can play on a screen of its own, in WSL."""
    try:
        return (
            subprocess.run(
                wsl_command("bash", "scripts/wsl_screen.sh", "--check"),
                capture_output=True,
                timeout=60,
                creationflags=NO_WINDOW,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def _last_choices() -> dict:
    try:
        return json.loads(LAST_CHOICES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class App:
    """What the window shows and asks for: the game going on, or last played, and whether what
    the choices need is set up. ``program`` runs in place of the bot."""

    def __init__(self, program: list[str] | None = None) -> None:
        self.token = secrets.token_urlsafe(24)
        self.program = program
        self.fetcher_program = program or _bot_program()
        self.runs: dict[str, BotRun] = {}
        """The game at each place the bot plays (see :data:`.botrun.PLACES`), going on or last
        played: one at a time there, but one in each at once, as on its hidden screen and in its
        own browser window together."""
        self.games: dict[str, int] = {}
        """Each place's game by number, counted across all places, so a window sees a new one."""
        self.game = 0
        self.setup = {
            "model": (MODELS / BY_NAME[DEFAULT].file).exists(),
            "models": models_here(look_closely=False),
            "lineup": [
                {
                    "name": b.name,
                    "title": b.title,
                    "says": b.says,
                    "download_mb": download_mb(b.name),
                }
                for b in LINEUP
            ],
            "ubuntu": None,  # not known yet: finding out can take a while, if WSL has to start
            "wsl": None,
            "chrome": util.find_spec("playwright") is not None,
            "fetching": None,  # how getting the model is going
            "fetch_failed": "",
            "fetched": DEFAULT,  # the model being got, or last tried
        }
        self.fetcher: subprocess.Popen | None = None
        self.saved = _last_choices()
        self.updates = threading.Condition()
        self.version = 0
        self.windows = 0
        self.last_window = time.monotonic()
        self.opened_one = False

    def changed(self) -> None:
        with self.updates:
            self.version += 1
            self.updates.notify_all()

    def next_version(self, seen: int | None) -> int:
        """The version of the state after ``seen``, or ``seen`` if nothing changes for a while."""
        with self.updates:
            self.updates.wait_for(lambda: self.version != seen, STILL_HERE_S)
            return self.version

    def message(self, heard: dict[str, tuple[int, int]]) -> tuple[dict, dict[str, tuple[int, int]]]:
        """What to tell a window that has ``heard`` of each place's game up to which of its
        lines, and what it has heard of then. With a new game there, or a new window, a place's
        lines start over, which its ``restart`` tells it."""
        with self.updates:
            runs, games = dict(self.runs), dict(self.games)
        places, now = {}, {}
        for place, run in runs.items():
            game = games[place]
            known = heard.get(place)
            restart = known is None or known[0] != game
            start = 0 if restart else known[1]
            lines = run.lines[start:]
            places[place] = self.state(run, game) | {"lines": lines, "restart": restart}
            now[place] = (game, start + len(lines))
        return {"runs": places, "setup": self.setup, "saved": self.saved}, now

    @staticmethod
    def state(run: BotRun, game: int) -> dict:
        return {
            "game": game,
            "running": not run.over.is_set(),
            "choices": asdict(run.choices),
            "progress": run.progress.as_dict(),
        }

    def playing(self, place: str) -> bool:
        run = self.runs.get(place)
        return run is not None and not run.over.is_set()

    def check_setup(self) -> None:
        self.setup["wsl"] = wsl_is_there()
        self.setup["ubuntu"] = self.setup["wsl"] and ubuntu_is_set_up()
        self.setup["models"] = models_here()
        self.setup["model"] = self.setup["models"][DEFAULT]
        self.changed()

    def start(self, data: dict) -> None:
        """Start a game. Raises ValueError, saying why not, if it can't be started."""
        choices = Choices.read(data)
        if self.playing(choices.where):
            raise ValueError("The bot is already playing there: stop it, or choose another place.")
        # Without the default, the window offers to download it.
        if (
            not choices.collect
            and choices.model != DEFAULT
            and self.setup["models"].get(choices.model) is False
        ):
            raise ValueError(f"{BY_NAME[choices.model].title} isn't on this computer.")
        self.saved = asdict(replace(choices, room=""))  # a room's code is good for one game
        APP_DIR.mkdir(parents=True, exist_ok=True)
        LAST_CHOICES.write_text(json.dumps(self.saved), encoding="utf-8")
        run = BotRun(choices, self.changed, self.program)
        with self.updates:
            self.game += 1
            self.runs[choices.where], self.games[choices.where] = run, self.game
        run.start()
        self.changed()

    def stop(self, place: str | None = None) -> None:
        """Stop the game at ``place``, or every game, all at once, returning once they've gone."""
        runs = [run for where, run in self.runs.items() if place in (None, where)]
        stoppers = [threading.Thread(target=run.stop, daemon=True) for run in runs]
        for stopper in stoppers:
            stopper.start()
        for stopper in stoppers:
            stopper.join()

    def close(self) -> None:
        """Stop whatever's going on, as the app ends."""
        self.stop()
        if self.fetcher is not None:
            _end_process_tree(self.fetcher)

    def set_up(self, what: str, model: str = DEFAULT) -> None:
        """Set up ``what``: a model here, the screen in a window of its own, as it asks for a
        password, seeing how that went once it's closed."""
        if what == "model":
            self.fetch_model(model)
            return
        console = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        command = _staying_open(
            ["wsl", "--install", "-d", "Ubuntu"]
            if what == "wsl"
            else wsl_command("bash", "scripts/wsl_setup.sh")
        )
        process = subprocess.Popen(command, cwd=REPO, creationflags=console)

        def wait() -> None:
            process.wait()
            self.check_setup()

        threading.Thread(target=wait, daemon=True).start()

    def fetch_model(self, name: str = DEFAULT) -> None:
        """Download a model, following how it goes from what the download says."""
        if self.setup["fetching"] is not None:
            return
        self.setup["fetching"] = {"what": PACKS[name].title, "percent": 0}
        self.setup["fetch_failed"], self.setup["fetched"] = "", name
        self.changed()
        threading.Thread(target=self._fetch_model, args=(name,), daemon=True).start()

    def _fetch_model(self, name: str) -> None:
        which = [] if name == DEFAULT else ["--model", name]
        try:
            self.fetcher = subprocess.Popen(
                [*self.fetcher_program, "fetch-model", *which],
                cwd=REPO,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1"),
                creationflags=NO_WINDOW,
            )
        except OSError as error:
            self.setup["fetching"], self.setup["fetch_failed"] = None, str(error)
            self.changed()
            return
        last = ""
        for raw in self.fetcher.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            last = line
            if found := FETCHING.match(line):
                percent = None if found[2] is None else int(found[2])
                self.setup["fetching"] = {"what": found[1], "percent": percent}
                self.changed()
        code = self.fetcher.wait()
        self.fetcher = None
        self.setup["fetching"] = None
        self.setup["fetch_failed"] = "" if code == 0 else last or f"It exited with code {code}."
        self.check_setup()

    def window_opened(self) -> None:
        with self.updates:
            self.windows += 1
            self.opened_one = True

    def window_closed(self) -> None:
        with self.updates:
            self.windows -= 1
            self.last_window = time.monotonic()

    def wait_for_windows_to_close(self) -> None:
        """Return once no window has been open for a little while, or none ever opened."""
        while True:
            time.sleep(0.25)
            with self.updates:
                gone = time.monotonic() - self.last_window
                allowed = WINDOW_GONE_S if self.opened_one else FIRST_WINDOW_S
                if not self.windows and gone > allowed:
                    return


def _staying_open(command: list[str]) -> list[str] | str:
    """``command`` in a console that waits for a key once it's done, so that what it says, good or
    bad, can be read before the window goes."""
    if sys.platform != "win32":
        return command
    return f'cmd /s /c "{subprocess.list2cmdline(command)} & echo. & pause"'


def _page(land: list[str]) -> bytes:
    borders = json.loads(BORDERS.read_text(encoding="utf-8"))
    chart = {"north": CHART_NORTH, "south": CHART_SOUTH, "land": land, "borders": borders}
    return PAGE.read_text(encoding="utf-8").replace('"__CHART__"', json.dumps(chart)).encode()


def handler_for(app: App, port_host: str) -> type[BaseHTTPRequestHandler]:
    """What answers the window, knowing the ``app`` it's for and the address it's reached at."""
    page = _page(land_rows())

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_) -> None:
            pass

        def _allowed(self) -> bool:
            """Only the window may ask anything. A web page elsewhere can't know the secret, nor
            can it pose as this computer by a name of its own for it, which the Host shows."""
            token = parse_qs(urlsplit(self.path).query).get("token", [""])[0]
            hosts = (f"127.0.0.1:{port_host}", f"localhost:{port_host}")
            return self.headers.get("Host") in hosts and hmac.compare_digest(
                token.encode(), app.token.encode()
            )

        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if kind.startswith("text/html"):
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                    f"img-src data:; connect-src 'self'; frame-src {SCREENS_SEEN_AT}; "
                    "base-uri 'none'; form-action 'none'",
                )
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not self._allowed():
                self._send(403, b"{}")
                return
            route = urlsplit(self.path).path
            if route == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif route == "/ping":
                self._send(200, b"{}")
            elif route == "/land":
                self._land()
            elif route == "/events":
                self._events()
            else:
                self._send(404, b"{}")

        def _land(self) -> None:
            """Part of the chart's land, finer than what the page came with, for zooming in."""
            asked = parse_qs(urlsplit(self.path).query)
            try:
                level, row, column, rows, across = (
                    int(asked[name][0]) for name in ("level", "row", "column", "rows", "columns")
                )
            except (KeyError, ValueError):
                self._send(400, b"{}")
                return
            if not (
                0 <= level < LAND_LEVELS
                and min(row, column) >= 0
                and 0 < rows <= LAND_MOST
                and 0 < across <= LAND_MOST
            ):
                self._send(400, b"{}")
                return
            found = land_rows(CHART_COLUMNS * 2**level, row, column, rows, across)
            self._send(200, json.dumps({"rows": found}).encode())

        def do_POST(self) -> None:
            if not self._allowed() or self.headers.get("Content-Type") != "application/json":
                self._send(403, b"{}")  # a page elsewhere can't send this type unasked, either
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_REQUEST:
                self._send(413, b"{}")
                return
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict):
                    raise ValueError("That isn't something to do.")
                self._act(urlsplit(self.path).path, data)
            except ValueError as wrong:
                self._send(400, json.dumps({"error": str(wrong)}).encode())
            else:
                self._send(200, b"{}")

        def _act(self, route: str, data: dict) -> None:
            if route == "/start":
                app.start(data)
            elif route == "/stop":
                place = data.get("where")
                if place is not None and place not in PLACES:
                    raise ValueError("The bot doesn't play there.")
                threading.Thread(target=app.stop, args=(place,), daemon=True).start()
            elif route == "/open-screen":
                place = data.get("where", "hidden")
                if place not in HIDDEN:  # the only places with a screen to open
                    raise ValueError("The bot has no screen of its own there.")
                run = app.runs.get(place)
                if run is not None and run.progress.screen:
                    webbrowser.open(run.progress.screen)
            elif route == "/setup" and data.get("what") in ("wsl", "ubuntu", "model"):
                model = brain_name(data.get("model", DEFAULT))
                if model not in PACKS:
                    raise ValueError("There's no such model to download.")
                app.set_up(data["what"], model)
            else:
                raise ValueError("Nothing here does that.")

        def _events(self) -> None:
            """Tell the window of each change, for as long as it's open: all of the state, and
            what the bot has printed since it last heard."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            app.window_opened()
            try:
                seen, heard = None, {}
                while True:
                    version = app.next_version(seen)
                    if version == seen:
                        self.wfile.write(b": still here\n\n")
                    else:
                        seen = version
                        said, heard = app.message(heard)
                        self.wfile.write(f"data: {json.dumps(said)}\n\n".encode())
                    self.wfile.flush()
            except OSError:  # the window has closed
                pass
            finally:
                app.window_closed()

    return Handler


def _browser() -> str | None:
    """Edge or Chrome, whichever is found first, to show the window."""
    for variable in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        for program in (
            Path("Microsoft/Edge/Application/msedge.exe"),
            Path("Google/Chrome/Application/chrome.exe"),
        ):
            path = Path(os.environ.get(variable, "")) / program
            if os.environ.get(variable) and path.exists():
                return str(path)
    names = ("msedge", "google-chrome", "chrome", "chromium", "chromium-browser")
    return next((found for name in names if (found := shutil.which(name))), None)


def open_window(url: str) -> None:
    """Show ``url`` as an app, or if there's nothing to do that with, in the default browser."""
    browser = _browser()
    if browser is None:
        webbrowser.open(url)
        return
    subprocess.Popen(
        [
            browser,
            f"--app={url}",
            f"--user-data-dir={WINDOW_PROFILE}",
            f"--window-size={WINDOW_SIZE}",
            "--no-first-run",
            "--no-default-browser-check",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=NO_WINDOW,
    )


def _running_url() -> str | None:
    """The address of the app already running, if there is one."""
    try:
        url = json.loads(RUNNING.read_text(encoding="utf-8"))["url"]
        ping = url.replace("/?", "/ping?")
        with urllib.request.urlopen(ping, timeout=2.0) as answer:
            return url if answer.status == 200 else None
    except (OSError, ValueError, KeyError, urllib.error.URLError):
        return None


def make_shortcuts() -> list[str]:
    """Put an icon for the app on the desktop and in the Start menu, where it can be searched for
    and pinned, and say where they went. ``pythonw`` runs it with no terminal. Windows makes
    shortcuts for PowerShell, not for Python."""
    python = Path(sys.executable).with_name("pythonw.exe")

    def quoted(text: object) -> str:
        return "'" + str(text).replace("'", "''") + "'"

    each = "; ".join(
        [
            "$path = Join-Path ([Environment]::GetFolderPath($folder)) 'geoguessr-AI.lnk'",
            "$link = (New-Object -ComObject WScript.Shell).CreateShortcut($path)",
            f"$link.TargetPath = {quoted(python)}",
            "$link.Arguments = '-m geoguessr_ai.desktop'",
            f"$link.WorkingDirectory = {quoted(REPO)}",
            f"$link.IconLocation = {quoted(ICON)}",
            "$link.Description = 'Start the geoguessr-AI bot and watch it play'",
            "$link.Save()",
            "$path",
        ]
    )
    done = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            f"foreach ($folder in 'Desktop', 'Programs') {{ {each} }}",
        ],
        capture_output=True,
        text=True,
        errors="replace",  # it answers in the console's code page, whatever a folder's name is in
        check=False,
    )
    if done.returncode != 0:
        raise OSError(done.stderr.strip() or "PowerShell couldn't make the shortcuts")
    return done.stdout.splitlines()


def _say_what_went_wrong(error: BaseException) -> None:
    """With no terminal, a window is the only way to say it."""
    if sys.platform == "win32":
        ctypes.windll.user32.MessageBoxW(0, str(error), "geoguessr-AI couldn't open", 0x10)


def _say_its_running() -> None:
    """Held till it ends, for Setup to see: it won't change or remove the app while it's running, as
    Windows keeps the files it's running from."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.CreateMutexW(None, False, MUTEX)


def _run() -> None:
    url = _running_url()
    if url is not None:
        open_window(url)
        return
    _say_its_running()
    app = App()
    server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = server.server_address[1]
    server.RequestHandlerClass = handler_for(app, str(port))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=app.check_setup, daemon=True).start()
    url = f"http://127.0.0.1:{port}/?token={app.token}"
    APP_DIR.mkdir(parents=True, exist_ok=True)
    RUNNING.write_text(json.dumps({"url": url}), encoding="utf-8")
    try:
        open_window(url)
        app.wait_for_windows_to_close()
        app.close()
    finally:
        RUNNING.unlink(missing_ok=True)
        server.shutdown()


def main() -> None:
    """Open the app. Run by ``pythonw`` it has no terminal to print to: what it would print,
    were anything to go wrong, goes to a file instead."""
    if sys.stdout is None or sys.stderr is None:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(APP_DIR / LOG_NAME, "a", encoding="utf-8", buffering=1)
    try:
        _run()
    except Exception as error:
        _say_what_went_wrong(error)
        raise


if __name__ == "__main__":
    main()
