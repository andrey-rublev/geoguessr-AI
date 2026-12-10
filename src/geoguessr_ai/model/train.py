"""Train the geocell head on precomputed embeddings."""

from __future__ import annotations

import glob
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..files import write_safely
from ..geo import EARTH_RADIUS_KM, geoguessr_score, haversine_km, to_unit_vectors
from ..thermal import cpu_temperature
from .backbone import pick_device
from .geocells import DEFAULT_PRIOR_STRENGTH, GeoCells, debias
from .head import Checkpoint, GeoHead
from .rounds import DEFAULT_TEST_FRACTION, ROUNDS_FILE, RoundEmbeddings


@dataclass
class TrainConfig:
    n_cells: int | None = None
    """Number of geocells; default is about one per 40 training images (64-4096)."""
    hidden: int = 1024
    dropout: float = 0.2
    epochs: int = 30
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 0.05
    tau_km: float = 100.0
    """Label smoothing distance: cells this far from the answer get ~37% of its target weight."""
    val_fraction: float = 0.05
    val_block_deg: float = 0.5
    """Validation holds out whole map blocks this size (~50 km), not random photos."""
    real_fraction: float = 0.15
    """Share of each batch taken from your own OpenGuessr rounds."""
    max_real_repeats: float = 20.0
    """Each round crop is seen at most about this often per epoch, so a few rounds can't
    dominate: with few rounds, their share of the batch drops below ``real_fraction``. At 10,
    15,800 rounds beside 6.8 million photos would have had 232 of each 1,024 at a share of 0.3."""
    rounds_test_fraction: float = DEFAULT_TEST_FRACTION
    seed: int = 0


def spatial_split(
    lat: np.ndarray, lon: np.ndarray, val_fraction: float, block_deg: float, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices into (train, val) by holding out whole map blocks.

    Street-level datasets contain many photos per drive, so a random split puts
    near-duplicates on both sides and validation looks far better than it is.
    """
    lat_block = np.floor(np.asarray(lat) / block_deg).astype(np.int64) + 100_000
    lon_block = np.floor(np.asarray(lon) / block_deg).astype(np.int64) + 100_000
    _, block_of = np.unique(lat_block * 1_000_000 + lon_block, return_inverse=True)
    rng = np.random.default_rng(seed)
    block_order = rng.permutation(block_of.max() + 1)
    sizes = np.bincount(block_of)[block_order]
    n_val_blocks = int(np.searchsorted(np.cumsum(sizes), val_fraction * len(block_of))) + 1
    is_val = np.isin(block_of, block_order[:n_val_blocks])
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def resolve_embedding_files(patterns: Sequence[str | Path]) -> list[Path]:
    """Expand directories and glob patterns (PowerShell doesn't expand globs for us).

    Directories skip test-split files (``*-test-*``) so a held-out set embedded into the
    same folder can never leak into training; name such files explicitly to include them.
    They also skip embedded OpenGuessr rounds, which :func:`train` mixes in separately.
    """
    files: set[Path] = set()
    for pattern in map(str, patterns):
        if Path(pattern).is_dir():
            files.update(
                f
                for f in Path(pattern).glob("*.npz")
                if "-test-" not in f.name and f.name != ROUNDS_FILE
            )
        else:
            files.update(Path(p) for p in glob.glob(pattern))
    files = {f for f in files if not f.name.endswith(".partial.npz")}
    if not files:
        raise FileNotFoundError(f"No embedding files match {list(patterns)}")
    return sorted(files)


def saved_shape(path: Path, name: str) -> tuple[int, ...]:
    """The shape of the array ``name`` in the ``.npz`` file at ``path``, read from its header
    alone: reading the array itself would unpack all of it."""
    with np.load(path) as data, data.zip.open(f"{name}.npy") as file:
        major, _ = np.lib.format.read_magic(file)
        if major == 1:
            return np.lib.format.read_array_header_1_0(file)[0]
        return np.lib.format.read_array_header_2_0(file)[0]


def load_embeddings(files: Sequence[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """The photos' embeddings, in half precision as they're saved, and where each was taken.

    Kept that way, and filled in one array, all 98 OpenStreetView-5M shards take 7.5 GB: in full
    precision, joined from a list, they'd have needed 30 GB at once."""
    sizes, backbones = [], set()
    for f in files:
        with np.load(f) as data:
            if "groups" in data.files:
                raise ValueError(f"{f} holds OpenGuessr rounds; pass it with --rounds instead")
            backbones.add(str(data["backbone"]))
        sizes.append(saved_shape(f, "embeddings"))
    if len(backbones) != 1:
        raise ValueError(f"Embedding files come from different backbones: {sorted(backbones)}")
    x = np.empty((sum(n for n, _ in sizes), sizes[0][1]), np.float16)
    lats, lons, at = [], [], 0
    for f, (n, _) in zip(files, sizes, strict=True):
        with np.load(f) as data:
            x[at : at + n] = data["embeddings"]
            lats.append(data["lat"].astype(np.float64))
            lons.append(data["lon"].astype(np.float64))
        at += n
    return x, np.concatenate(lats), np.concatenate(lons), backbones.pop()


def summarize(distances_km: np.ndarray) -> dict[str, float]:
    d = np.asarray(distances_km)
    return {
        "median_km": float(np.median(d)),
        "mean_score": float(np.mean(geoguessr_score(d))),
        **{f"within_{km}km": float(np.mean(d <= km)) for km in (25, 200, 750, 2500)},
    }


COOL_BY = 7.0
"""How many degrees below ``max_temp`` a hot CPU must cool before work carries on."""
CHECK_EVERY_S = 2.0
"""How often the temperature is read while working: Windows updates it every 4 seconds."""
WAIT_S = 5.0
"""How long each wait for a hot CPU to cool lasts before it's read again."""
SAY_EVERY_S = 600.0
"""How often a pause to cool is reported, at most, as they can come every few seconds."""


class Pacer:
    """Rests ``rest`` times as long as the work since it last rested, so the CPU runs that much
    cooler on average. Pauses wait for a stretch of work long enough for the clock to keep.

    With ``max_temp``, it also waits whenever the CPU reaches that many °C until it has cooled
    :data:`COOL_BY` degrees, however hot whatever else runs makes it: a laptop went down with
    a fatal hardware error when a shard was embedded beside other work."""

    def __init__(
        self,
        rest: float = 0.0,
        max_temp: float | None = None,
        read_temperature: Callable[[], float | None] = cpu_temperature,
    ):
        self.rest, self.max_temp, self.read_temperature = rest, max_temp, read_temperature
        self.since = self.checked = time.perf_counter()
        self.said, self.cooled = -SAY_EVERY_S, 0.0

    def __call__(self) -> None:
        worked = time.perf_counter() - self.since
        if self.rest and worked >= 0.05:
            time.sleep(self.rest * worked)
            self.since = time.perf_counter()
        if self.max_temp and time.perf_counter() - self.checked >= CHECK_EVERY_S:
            self._cool()
            self.checked = time.perf_counter()

    def _cool(self) -> None:
        temperature = self.read_temperature()
        if temperature is None or temperature < self.max_temp:
            return
        start = time.perf_counter()
        if start - self.said >= SAY_EVERY_S:
            self.said = start
            tqdm.write(
                f"The CPU is at {temperature:.0f} °C: waiting for it to cool to "
                f"{self.max_temp - COOL_BY:.0f} °C ({self.cooled / 60:.0f} min waited so far)"
            )
        while temperature is not None and temperature > self.max_temp - COOL_BY:
            time.sleep(WAIT_S)
            temperature = self.read_temperature()
        self.since = time.perf_counter()
        self.cooled += self.since - start


@torch.inference_mode()
def evaluate(
    head: GeoHead,
    cells: GeoCells,
    x: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    device,
    log_prior: np.ndarray | None = None,
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
    pace: Callable[[], None] | None = None,
) -> dict[str, float]:
    pace = pace or Pacer()
    head.eval()
    guesses = []
    for i in range(0, len(x), 4096):
        xb = torch.from_numpy(x[i : i + 4096]).to(device).float()
        log_probs = torch.log_softmax(head(xb), dim=1)
        for probs in debias(log_probs.cpu().numpy(), log_prior, prior_strength):
            guesses.append(cells.best_guess(probs)[:2])
            pace()
    g = np.array(guesses)
    return summarize(haversine_km(g[:, 0], g[:, 1], lat, lon))


def train(
    embedding_files: Sequence[Path],
    out_path: Path,
    cfg: TrainConfig | None = None,
    *,
    rounds_path: Path | None = None,
    device: str = "auto",
    log: Callable[[str], None] = print,
    rest: float = 0.0,
    max_temp: float | None = None,
) -> dict[str, float]:
    """Train and save the best checkpoint (by validation mean score). Returns its metrics.

    ``rounds_path`` is an embedded rounds file (see :mod:`.rounds`). Its training rounds are
    mixed into every batch; its test rounds are never used. With no ``embedding_files``, the
    training rounds are all there is to learn from. ``rest`` pauses that many times as long as
    each stretch of work took (see :class:`Pacer`): slower, but cooler. ``max_temp`` waits
    whenever the CPU gets that hot.
    """
    cfg = cfg or TrainConfig()
    pace = Pacer(rest, max_temp)
    rounds_only = not embedding_files
    if rounds_only:
        if rounds_path is None:
            raise ValueError("Nothing to learn from: no photos and no rounds")
        alone, _ = RoundEmbeddings.load(rounds_path).split(cfg.rounds_test_fraction)
        x, lat, lon, backbone = alone.embeddings, alone.lat, alone.lon, alone.backbone
    else:
        x, lat, lon, backbone = load_embeddings(embedding_files)
    if len(x) < 50:
        raise ValueError(f"Need at least 50 embedded images to train, got {len(x)}")

    tr, val = spatial_split(lat, lon, cfg.val_fraction, cfg.val_block_deg, cfg.seed)

    real, n_real = None, 0
    if rounds_path is not None and cfg.real_fraction > 0 and not rounds_only:
        real, _ = RoundEmbeddings.load(rounds_path).split(cfg.rounds_test_fraction)
        if real.backbone != backbone:
            raise ValueError(
                f"{rounds_path} comes from {real.backbone}, the photos from {backbone}"
            )
        if len(real):
            cap = cfg.max_real_repeats * len(real)
            share = min(cfg.real_fraction, cap / (len(tr) + cap))
            n_real = int(np.clip(round(cfg.batch_size * share), 1, cfg.batch_size - 1))
            log(
                f"Mixing in {len(real.round_ids):,} OpenGuessr rounds: "
                f"{n_real} of every {cfg.batch_size} training examples"
            )
    n_photos = cfg.batch_size - n_real
    real_share = n_real / cfg.batch_size

    # Training saves where it got to after every epoch, so a crash costs an epoch, not the run:
    # the same command, on the same data, carries on from there.
    resume_path = Path(out_path).with_name(Path(out_path).name + ".resume")
    fingerprint = {
        "config": asdict(cfg),
        "photos": sorted(str(Path(f).resolve()) for f in embedding_files),
        "train": len(tr),
        "rounds": alone.round_ids if rounds_only else [] if real is None else real.round_ids,
    }
    state = _load_resume(resume_path, fingerprint, log)

    if state is None:
        n_cells = cfg.n_cells or int(np.clip(len(tr) // 40, 64, 4096))
        log(f"{len(tr):,} train / {len(val):,} val images, fitting {n_cells} geocells...")
        cell_lat, cell_lon = lat[tr], lon[tr]
        if n_real:
            cell_lat, cell_lon = (
                np.concatenate([cell_lat, real.lat]),
                np.concatenate([cell_lon, real.lon]),
            )
        cells = GeoCells.fit(cell_lat, cell_lon, n_cells, seed=cfg.seed)
        # Debiasing must divide out the prior the head really trained under: the batch mix.
        prior = cells.cell_share(lat[tr], lon[tr])
        if n_real:
            rounds_prior = cells.cell_share(real.lat, real.lon, pseudo_count=0)
            prior = (1 - real_share) * prior + real_share * rounds_prior
        log_prior = np.log(prior)
        game_log_prior = None
        if n_real:  # one location per round, not per crop
            firsts = np.unique(real.groups, return_index=True)[1]
            game_log_prior = cells.spread_log_prior(real.lat[firsts], real.lon[firsts])
    else:
        cells = GeoCells(state["centroids"])
        log_prior, game_log_prior = state["log_prior"], state["game_log_prior"]

    dev = pick_device(device)
    torch.manual_seed(cfg.seed)
    head = GeoHead(x.shape[1], len(cells), cfg.hidden, cfg.dropout).to(dev)
    steps_per_epoch = math.ceil(len(tr) / n_photos)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch, pct_start=0.1
    )

    # Batches are picked from all the photos in place: a copy of the training ones would take
    # as much memory again.
    x_all, tr_rows = torch.from_numpy(x), torch.from_numpy(tr)
    x_val = x[val]
    xyz_tr = torch.from_numpy(to_unit_vectors(lat[tr], lon[tr])).float()
    if n_real:
        x_real = torch.from_numpy(real.embeddings)
        xyz_real = torch.from_numpy(to_unit_vectors(real.lat, real.lon)).float()
    cell_xyz = torch.from_numpy(cells.unit_vectors).float().to(dev)
    best: dict[str, float] | None = None
    first = 1
    if state is not None:
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        torch.set_rng_state(state["rng"])
        best, first = state["best"], state["epoch"] + 1
        log(f"Carrying on from epoch {state['epoch']} of {cfg.epochs}, saved in {resume_path}")

    for epoch in range(first, cfg.epochs + 1):
        head.train()
        perm = torch.randperm(len(tr))
        total_loss, seen = 0.0, 0
        for i in range(0, len(tr), n_photos):
            idx = perm[i : i + n_photos]
            xb, xyz = x_all[tr_rows[idx]].float(), xyz_tr[idx]
            if n_real:
                pick = torch.randint(len(real), (n_real,))
                xb, xyz = torch.cat([xb, x_real[pick]]), torch.cat([xyz, xyz_real[pick]])
            xb, xyz = xb.to(dev), xyz.to(dev)
            with torch.no_grad():
                dist = torch.acos((xyz @ cell_xyz.T).clamp(-1.0, 1.0)) * EARTH_RADIUS_KM
                target = torch.softmax(-dist / cfg.tau_km, dim=1)
            loss = -(target * torch.log_softmax(head(xb), dim=1)).sum(dim=1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total_loss += loss.item() * len(xb)
            seen += len(xb)
            pace()

        metrics = evaluate(
            head, cells, x_val, lat[val], lon[val], dev, log_prior=log_prior, pace=pace
        )
        log(
            f"epoch {epoch:>3}/{cfg.epochs}  loss {total_loss / seen:.3f}  "
            f"val median {metrics['median_km']:,.0f} km  "
            f"mean score {metrics['mean_score']:,.0f}  "
            f"<750 km {metrics['within_750km']:.0%}"
        )
        if best is None or metrics["mean_score"] > best["mean_score"]:
            best = {**metrics, "epoch": epoch, "seed": cfg.seed}
            Checkpoint(head.cpu(), cells, backbone, best, log_prior, game_log_prior).save(out_path)
            head.to(dev)
        progress = {
            "fingerprint": fingerprint,
            "epoch": epoch,
            "best": best,
            "head": head.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "rng": torch.get_rng_state(),
            "centroids": cells.centroids,
            "log_prior": log_prior,
            "game_log_prior": game_log_prior,
        }
        write_safely(resume_path, lambda file, p=progress: torch.save(p, file))

    resume_path.unlink(missing_ok=True)
    log(f"Saved best checkpoint (epoch {best['epoch']}) to {out_path}")
    return best


def _load_resume(path: Path, fingerprint: dict, log: Callable[[str], None]) -> dict | None:
    """Where an interrupted run of the same training on the same data got to, if one did."""
    if not path.exists():
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as broken:  # noqa: BLE001 - any unreadable file just means starting over
        log(f"Starting over: {path} can't be read ({broken})")
        return None
    if state.get("fingerprint") != fingerprint:
        log(f"Starting over: {path} was saved training something else")
        return None
    return state
