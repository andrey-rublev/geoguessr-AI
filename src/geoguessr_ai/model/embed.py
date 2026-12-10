"""Precompute image embeddings once, so training the head takes minutes instead of hours."""

from __future__ import annotations

import io
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from ..files import write_safely
from .backbone import ImageEncoder
from .data import (
    iter_folder_images,
    iter_zip_images,
    load_osv5m_labels,
    osv5m_labels_path,
    osv5m_shard_path,
    zip_image_ids,
)
from .train import Pacer

# (image_id, JPEG bytes or file path, lat, lon)
Item = tuple[str, "bytes | Path", float, float]
SAVE_EVERY = 5_000
"""Images embedded between saves of the work so far: a shard takes hours, and a laptop that
went down halfway through one would otherwise start it again from nothing."""


def progress_path(out_path: Path) -> Path:
    """Where what has been embedded for ``out_path`` is kept until it's all done. Not an
    ``.npz``, so that training never takes a shard's first part for the whole of it."""
    return Path(out_path).with_name(f"{Path(out_path).stem}.progress")


def _decode(source: bytes | Path) -> Image.Image | None:
    try:
        with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as im:
            return im.convert("RGB")
    except (OSError, ValueError):
        return None  # a handful of dataset images are truncated


def embed_items(
    encoder: ImageEncoder,
    items: Iterable[Item],
    out_path: Path,
    *,
    total: int | None = None,
    batch_size: int = 64,
    workers: int = 4,
    rest: float = 0.0,
    max_temp: float | None = None,
    save_every: int = SAVE_EVERY,
) -> int:
    """Embed ``items`` and save ``ids``, ``lat``, ``lon``, ``embeddings``, ``backbone`` to npz.
    ``rest`` pauses that many times as long as each stretch of work took, and ``max_temp``
    waits whenever the CPU gets that hot, as training does (see :class:`.train.Pacer`): a
    shard takes hours, which a laptop can't take flat out. Every ``save_every`` images, the
    work so far is saved (see :func:`progress_path`), and a run stopped halfway carries on
    from there."""
    pace = Pacer(rest, max_temp)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    progress = progress_path(out_path)
    ids: list[str] = []
    lats: list[float] = []
    lons: list[float] = []
    chunks: list[np.ndarray] = []
    if progress.exists():
        with np.load(progress) as saved:
            if str(saved["backbone"]) == encoder.name:
                ids, chunks = saved["ids"].tolist(), [saved["embeddings"]]
                lats, lons = saved["lat"].tolist(), saved["lon"].tolist()
                print(f"Carrying on from the {len(ids):,} images embedded before")
    done = set(ids)
    iterator: Iterator[Item] = (item for item in items if item[0] not in done)
    unsaved = 0

    prepare = getattr(encoder, "prepare", None)  # an ImageEncoder's, done ahead too

    def next_batch(pool) -> tuple[list[Item], list[tuple[Item, Image.Image]], object]:
        batch = list(islice(iterator, batch_size))
        images = pool.map(_decode, [source for _, source, _, _ in batch])
        kept = [(item, im) for item, im in zip(batch, images, strict=True) if im is not None]
        prepared = prepare([im for _, im in kept]) if prepare is not None and kept else None
        return batch, kept, prepared

    with (
        ThreadPoolExecutor(workers) as pool,
        ThreadPoolExecutor(1) as ahead,
        tqdm(total=total, initial=len(done), unit="img", desc=out_path.stem) as bar,
    ):
        # The next batch is read, decoded and resized while this one is embedded: on a GPU,
        # they took turns, and StreetCLIP ran 36 photos a second where the GPU alone did 47.
        coming = ahead.submit(next_batch, pool)
        while (got := coming.result())[0]:
            batch, kept, prepared = got
            coming = ahead.submit(next_batch, pool)
            if kept:
                if prepared is not None:
                    embeds = encoder.encode_prepared(prepared)
                else:
                    embeds = encoder.encode([im for _, im in kept])
                chunks.append(embeds.numpy().astype(np.float16))
                for (image_id, _, lat, lon), _ in kept:
                    ids.append(image_id)
                    lats.append(lat)
                    lons.append(lon)
            bar.update(len(batch))
            unsaved += len(kept)
            if save_every and unsaved >= save_every:
                chunks = [np.concatenate(chunks)]
                _save(progress, ids, lats, lons, chunks, encoder.name)
                unsaved = 0
            pace()

    if not ids:
        raise RuntimeError(f"No images could be embedded for {out_path}")
    # Only a finished file counts, so interrupted runs resume cleanly.
    _save(out_path, ids, lats, lons, chunks, encoder.name)
    progress.unlink(missing_ok=True)
    return len(ids)


def _save(path: Path, ids, lats, lons, chunks, backbone: str) -> None:
    write_safely(
        path,
        lambda file: np.savez(
            file,
            ids=np.array(ids),
            lat=np.array(lats, dtype=np.float32),
            lon=np.array(lons, dtype=np.float32),
            embeddings=np.concatenate(chunks),
            backbone=np.array(backbone),
        ),
    )


def osv5m_embedding_path(out_dir: Path, split: str, shard: int) -> Path:
    return Path(out_dir) / f"osv5m-{split}-{shard:02d}.npz"


def embed_osv5m_shard(
    encoder: ImageEncoder,
    root: Path,
    split: str,
    shard: int,
    out_dir: Path,
    *,
    limit: int | None = None,
    batch_size: int = 64,
    rest: float = 0.0,
    max_temp: float | None = None,
) -> Path:
    out_path = osv5m_embedding_path(out_dir, split, shard)
    if out_path.exists():
        print(f"{out_path} already exists, skipping")
        return out_path

    zip_path = osv5m_shard_path(root, split, shard)
    if not zip_path.exists():
        raise FileNotFoundError(f"{zip_path} not found. Run `geoguessr-ai download` first.")
    ids = zip_image_ids(zip_path)
    print(f"Reading labels for {len(ids):,} images in {zip_path.name} (streams the label CSV)...")
    labels = load_osv5m_labels(osv5m_labels_path(root, split), ids)
    coords = dict(
        zip(labels.index, zip(labels["latitude"], labels["longitude"], strict=True), strict=True)
    )

    def items() -> Iterator[Item]:
        for image_id, data in iter_zip_images(zip_path):
            if image_id in coords:
                lat, lon = coords[image_id]
                yield image_id, data, float(lat), float(lon)

    total = min(len(coords), limit) if limit else len(coords)
    embed_items(
        encoder,
        islice(items(), limit),
        out_path,
        total=total,
        batch_size=batch_size,
        rest=rest,
        max_temp=max_temp,
    )
    return out_path


STREETVIEW500K = "streetview500k"
"""World StreetView 500k (huggingface.co/datasets/josefbednar/world-streetview-500k): about
500,000 places in Google Street View, as the game shows, each looked at four ways, 512 pixels
square, with where it was. CC BY-NC 4.0. Mixed into the photos, it took the model from 4,276 to
4,371 a round on 6,649 held-out rounds, and the look-alike vote from 4,275 to 4,395 beside them."""


def streetview500k_embedding_path(out_dir: Path, parquet: Path) -> Path:
    """Where a parquet file of World StreetView 500k is embedded to: among the photos, so that
    training and the look-alike photos take it up with them."""
    return Path(out_dir) / f"sv500k-{Path(parquet).stem}.npz"


def streetview500k_items(parquet: Path) -> Iterator[Item]:
    """Each photo in a parquet file of World StreetView 500k, a row group at a time: a file is
    500 MB of JPEGs."""
    import pyarrow.parquet as pq

    columns = ["image_id", "image", "latitude", "longitude"]
    file = pq.ParquetFile(parquet)
    for group in range(file.metadata.num_row_groups):
        table = file.read_row_group(group, columns=columns)
        images = table.column("image").combine_chunks().field("bytes").to_pylist()
        yield from zip(
            table.column("image_id").to_pylist(),
            images,
            table.column("latitude").to_pylist(),
            table.column("longitude").to_pylist(),
            strict=True,
        )


def embed_streetview500k(
    encoder: ImageEncoder,
    root: Path,
    out_dir: Path,
    *,
    batch_size: int = 128,
    rest: float = 0.0,
    max_temp: float | None = None,
) -> list[Path]:
    """Embed each parquet file of World StreetView 500k under ``root`` not embedded yet. All 394
    took 12 hours on an RTX 3060, 46 photos a second."""
    import pyarrow.parquet as pq

    files = sorted(Path(root).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No parquet files under {root}. Download World StreetView 500k there first:\n"
            "  hf download josefbednar/world-streetview-500k --repo-type dataset"
            f" --local-dir {root}"
        )
    done = []
    for i, parquet in enumerate(files, start=1):
        out_path = streetview500k_embedding_path(out_dir, parquet)
        if not out_path.exists():
            print(f"[{i}/{len(files)}] {parquet.name}")
            embed_items(
                encoder,
                streetview500k_items(parquet),
                out_path,
                total=pq.ParquetFile(parquet).metadata.num_rows,
                batch_size=batch_size,
                workers=6,
                rest=rest,
                max_temp=max_temp,
            )
        done.append(out_path)
    return done


def embed_folder(
    encoder: ImageEncoder,
    folder: Path,
    labels_csv: Path,
    out_path: Path,
    *,
    batch_size: int = 64,
    rest: float = 0.0,
    max_temp: float | None = None,
) -> Path:
    items = list(iter_folder_images(folder, labels_csv))
    embed_items(
        encoder,
        items,
        out_path,
        total=len(items),
        batch_size=batch_size,
        rest=rest,
        max_temp=max_temp,
    )
    return Path(out_path)
