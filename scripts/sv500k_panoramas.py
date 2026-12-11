"""World StreetView 500k's embedded photos as one look-alike to a panorama, its 4 headings
averaged, for Olympian's pack: a quarter of the room, and on held-out rounds it scores about as
well as all of them (4,199 points a round against 4,204). Run from the repo, after
`geoguessr-ai embed --streetview500k`:

    python scripts/sv500k_panoramas.py sv500k-panoramas.npz
"""

import argparse
from pathlib import Path

import numpy as np

EMBEDDINGS = Path("data/embeddings/geolocal__StreetCLIP")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path, help="not in the embeddings' folder, or they'd count twice")
args = parser.parse_args()

ids, lat, lon, embeddings, backbone = [], [], [], [], None
for path in sorted(EMBEDDINGS.glob("sv500k-*.npz")):
    with np.load(path) as part:
        panorama = np.array([i.rsplit("_", 1)[0] for i in part["ids"]])  # <panorama>_<heading>
        names, first, which = np.unique(panorama, return_index=True, return_inverse=True)
        mean = np.zeros((len(names), part["embeddings"].shape[1]), np.float32)
        np.add.at(mean, which, part["embeddings"].astype(np.float32))
        ids.append(names)
        lat.append(part["lat"][first])
        lon.append(part["lon"][first])
        embeddings.append((mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype(np.float16))
        backbone = part["backbone"]
np.savez(
    args.out,
    ids=np.concatenate(ids),
    lat=np.concatenate(lat),
    lon=np.concatenate(lon),
    embeddings=np.concatenate(embeddings),
    backbone=backbone,
)
print(f"{sum(map(len, ids)):,} panoramas, {args.out.stat().st_size / 1e6:,.0f} MB, in {args.out}")
