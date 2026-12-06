"""Pack the rounds saved on one computer into zip files, to train on them on another.

Only what training reads goes in: each round's ``round.json`` and the views it looked at,
``view_N.jpg``, about half of what ``runs`` holds. The result screen and map pictures stay
behind. Each zip keeps a round's place, ``<session>/round_NN/``, so unzipping them all into the
other computer's ``runs`` folder adds them to its own rounds; ``geoguessr-ai train`` finds them
there. The views are JPEGs already, so they're stored as they are, not squeezed again.
"""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from pathlib import Path

PART_BYTES = 3_900_000_000
"""Each zip stays under this, so it fits on a USB stick formatted FAT32, which holds no file of
4 GB or more."""


def round_files(root: Path) -> Iterator[tuple[Path, list[Path]]]:
    """Each saved round's folder under ``root``, oldest session first, with its files that
    training reads."""
    for info in sorted(Path(root).glob("*/round_*/round.json")):
        folder = info.parent
        yield folder, [info, *sorted(folder.glob("view_*.jpg"))]


def pack_rounds(root: Path, out: Path, part_bytes: int = PART_BYTES) -> list[Path]:
    """Pack the rounds under ``root`` into ``out/rounds-NN.zip``, starting another zip rather
    than letting one grow past ``part_bytes``. A round is never split between two. The zips made."""
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    archive, size, rounds = None, 0, 0
    try:
        for _, files in round_files(root):
            needs = sum(f.stat().st_size for f in files)
            if archive is None or (size and size + needs > part_bytes):
                if archive is not None:
                    archive.close()
                parts.append(out / f"rounds-{len(parts) + 1:02d}.zip")
                archive, size = zipfile.ZipFile(parts[-1], "w", zipfile.ZIP_STORED), 0
                print(f"Packing into {parts[-1]}")
            for file in files:
                archive.write(file, file.relative_to(root).as_posix())
            size += needs
            rounds += 1
            if rounds % 1000 == 0:
                print(f"  {rounds:,} rounds packed")
    finally:
        if archive is not None:
            archive.close()
    print(f"Packed {rounds:,} rounds into {len(parts)} zip file{'s' * (len(parts) != 1)} in {out}")
    return parts
