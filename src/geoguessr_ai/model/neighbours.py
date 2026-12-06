"""Places that look alike: once the model has chosen a geocell, the guess moves from the cell's
centre to where the photos and rounds that look most like the views were taken.

The references are every embedded photo and saved round, filed by the cell each lies in. For a
round, the views' embeddings are averaged, and the :data:`NEIGHBOURS` references in the chosen
cell that look most like them vote for where in it the answer is, the closer the look the more
(a softmax over their similarity at :data:`TEMPERATURE`). On 1,052 held-out rounds, with
StreetCLIP and 250,000 photos, that added about 6 OpenGuessr points a round (give or take 2),
on both halves of them; with plain CLIP it had added nothing.

They help choose the cell too: the :data:`VOTERS` references that look most like the views, from
anywhere, vote for the cells they lie in, and each cell's probability is weighed by its share of
the vote (see :meth:`Neighbours.vote`). On the same rounds that added about 14 points a round
more: settings chosen on half of them scored that on the other half, over 2,000 such splits, and
lost points in 11% of them. Every setting tried added 10 to 12 on average.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..geo import from_unit_vectors, to_unit_vectors
from .geocells import GeoCells
from .rounds import ROUNDS_FILE, RoundEmbeddings

NEIGHBOURS = 25
TEMPERATURE = 0.02
VOTERS = 200
VOTE_TEMPERATURE = 0.05
VOTE_FLOOR = 0.01
"""What a cell with no say in the vote keeps of it, so a vote never rules a cell out."""
VOTE_STRENGTH = 0.5
VOTED_GAME_PRIOR_STRENGTH = VOTED_COVERAGE_STRENGTH = 0.0
"""With the vote, where the game sends players and where Street View is are counted already: its
references hold every round played, and every photo is a street-level one. With both priors left
out, the same held-out rounds scored about 16 points a round more (give or take 7), on each half
of them, with the signs read as without."""


@dataclass
class Neighbours:
    embeddings: np.ndarray
    """(N, dim) L2-normalised embeddings of the references."""
    lat: np.ndarray
    lon: np.ndarray
    cell: np.ndarray
    """The geocell each reference lies in."""
    _order: np.ndarray = field(init=False, repr=False)
    _starts: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._order = np.argsort(self.cell, kind="stable")
        self._starts = np.searchsorted(self.cell[self._order], np.arange(self.cell.max() + 2))

    def __len__(self) -> int:
        return len(self.cell)

    @classmethod
    def build(cls, embeddings, lat, lon, cells: GeoCells) -> Neighbours:
        lat, lon = np.asarray(lat, np.float64), np.asarray(lon, np.float64)
        return cls(np.asarray(embeddings), lat, lon, cells.assign(lat, lon))

    def vote(self, query: np.ndarray, n_cells: int) -> np.ndarray:
        """A weight for each of ``n_cells`` cells: the share of the :data:`VOTERS` references most
        like ``query`` (an embedding) that lie in it, the closer the look the more, plus
        :data:`VOTE_FLOOR`, to the power :data:`VOTE_STRENGTH`."""
        query = np.asarray(query, np.float32) / np.linalg.norm(query)
        embeddings = torch.from_numpy(self.embeddings)
        sim = (embeddings @ torch.from_numpy(query).to(embeddings.dtype)).float().numpy()
        take = np.argpartition(-sim, min(VOTERS, len(sim)) - 1)[:VOTERS]
        weight = np.exp((sim[take] - sim[take].max()) / VOTE_TEMPERATURE)
        share = np.bincount(self.cell[take], weights=weight, minlength=n_cells)[:n_cells]
        return (share / share.sum() + VOTE_FLOOR) ** VOTE_STRENGTH

    def near(self, query: np.ndarray, cell: int) -> tuple[float, float] | None:
        """Where in ``cell`` the references most like ``query`` (an embedding) were taken; None
        if no reference lies in it."""
        if cell + 1 >= len(self._starts):
            return None
        refs = self._order[self._starts[cell] : self._starts[cell + 1]]
        if not len(refs):
            return None
        query = np.asarray(query, np.float32)
        sim = self.embeddings[refs].astype(np.float32) @ (query / np.linalg.norm(query))
        take = np.argsort(-sim)[:NEIGHBOURS]
        weight = np.exp((sim[take] - sim[take].max()) / TEMPERATURE)
        towards = (
            to_unit_vectors(self.lat[refs[take]], self.lon[refs[take]]) * weight[:, None]
        ).sum(0)
        lat, lon = from_unit_vectors(towards)
        return float(lat), float(lon)


def load_neighbours(folder: Path, backbone: str, cells: GeoCells) -> Neighbours | None:
    """The photos and rounds embedded in ``folder`` with ``backbone``, as references on ``cells``:
    each round once, its crops averaged. None when there are none.

    The first time, they're gathered into one file in :data:`REFERENCES` (see
    :func:`_gather`), and read from there as Windows pages them in: bots playing side by side
    share the one copy. Each held all 98 OpenStreetView-5M shards, 7.5 GB, as its own."""
    from .train import resolve_embedding_files

    folder = Path(folder)
    try:
        photos = resolve_embedding_files([folder])
    except FileNotFoundError:
        photos = []
    sources = [p for p in photos if _seen_through(p, backbone)]
    rounds_path = folder / ROUNDS_FILE
    if rounds_path.exists() and _seen_through(rounds_path, backbone):
        sources.append(rounds_path)
    if not sources:
        return None
    key = hashlib.sha1(backbone.encode())
    for source in sources:
        stat = source.stat()
        key.update(f"{source.name} {stat.st_size} {stat.st_mtime_ns}\n".encode())
    kept = folder / REFERENCES / key.hexdigest()[:16]
    if not kept.exists():
        print("Gathering the look-alike photos into one file, once: a minute or so...")
        _gather(sources, kept)
    with np.load(kept / "places.npz") as places:
        lat, lon = places["lat"].astype(np.float64), places["lon"].astype(np.float64)
    if not len(lat):
        return None
    # Copy-on-write, which torch can take as it is, though nothing writes to it.
    embeddings = np.load(kept / "embeddings.npy", mmap_mode="c")
    return Neighbours(embeddings, lat, lon, _cells_of(kept, lat, lon, cells))


REFERENCES = "references"
"""The folder, beside the embeddings, that the references are gathered into."""


def _seen_through(path: Path, backbone: str) -> bool:
    with np.load(path) as saved:
        return str(saved["backbone"]) == backbone


def _gather(sources: list[Path], kept: Path) -> None:
    """The photos' embeddings, and each round's crops' averaged, unpacked into one ``.npy`` file in
    ``kept``, a shard at a time, and where each was taken into another. Written beside it and then
    moved into place, so that a bot never reads half of them, nor two gather into one."""
    from .train import saved_shape

    photos, rounds_path = sources, None
    if sources[-1].name == ROUNDS_FILE:
        photos, rounds_path = sources[:-1], sources[-1]
    means, round_lat, round_lon = _round_means(rounds_path)
    sizes = [saved_shape(p, "embeddings") for p in photos]
    dim = sizes[0][1] if sizes else means.shape[1]
    partial = kept.with_name(f"{kept.name}.{os.getpid()}.partial")
    partial.mkdir(parents=True, exist_ok=True)
    total = sum(n for n, _ in sizes) + len(means)
    if total:
        out = np.lib.format.open_memmap(
            partial / "embeddings.npy", mode="w+", dtype=np.float16, shape=(total, dim)
        )
    else:  # nothing to map
        out = np.zeros((0, dim), np.float16)
    lats, lons, at = [], [], 0
    for path, (n, _) in zip(photos, sizes, strict=True):
        with np.load(path) as saved:  # kept 16-bit: 250,000 photos are 400 MB
            out[at : at + n] = saved["embeddings"]
            lats.append(saved["lat"]), lons.append(saved["lon"])
        at += n
    if len(means):
        out[at:] = means
    if total:
        out.flush()
    del out
    lat = np.concatenate([*lats, round_lat]).astype(np.float32)
    lon = np.concatenate([*lons, round_lon]).astype(np.float32)
    np.savez(partial / "places.npz", lat=lat, lon=lon)
    try:
        os.replace(partial, kept)
    except OSError:  # another bot gathered them first
        shutil.rmtree(partial, ignore_errors=True)
    for old in kept.parent.iterdir():  # others gathered before, unless a bot still reads them
        if old.name != kept.name and ".partial" not in old.name:
            shutil.rmtree(old, ignore_errors=True)


def _round_means(path: Path | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each round's crops' embeddings averaged, and where it was."""
    if path is None:
        return np.zeros((0, 0), np.float32), np.zeros(0), np.zeros(0)
    rounds = RoundEmbeddings.load(path)
    ids, first, which = np.unique(rounds.groups, return_index=True, return_inverse=True)
    mean = np.zeros((len(ids), rounds.embeddings.shape[1]), np.float32)
    np.add.at(mean, which, rounds.embeddings)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    return mean, rounds.lat[first], rounds.lon[first]


def _cells_of(kept: Path, lat: np.ndarray, lon: np.ndarray, cells: GeoCells) -> np.ndarray:
    """The cell each reference lies in, worked out once for each set of cells: for millions of
    references that takes most of a minute."""
    path = kept / f"cells-{hashlib.sha1(cells.centroids.tobytes()).hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path)
    found = cells.assign(lat, lon)
    partial = path.with_name(f"{path.stem}.{os.getpid()}.partial.npy")
    np.save(partial, found)
    try:
        os.replace(partial, path)
    except OSError:
        partial.unlink(missing_ok=True)
    return found
