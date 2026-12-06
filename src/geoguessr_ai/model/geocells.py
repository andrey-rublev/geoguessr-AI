"""Geocells: split the globe into regions the model classifies images into.

Cells come from k-means on the training locations, so dense areas (Europe, the US)
get small cells and sparse ones (Siberia, the Sahara) get large ones. At inference we
pick the point with the highest *expected GeoGuessr score* under the model's
probabilities, rather than the single most likely cell: when the model is torn
between Paris and Brussels, a guess between them beats flipping a coin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geo import (
    EARTH_RADIUS_KM,
    SCORE_SCALE_KM,
    from_unit_vectors,
    openguessr_score,
    to_unit_vectors,
)

# Measured on held-out rounds by ``scripts/check_strengths.py``: half of them chose these and
# the other half said they were worth about 95 points a round over the 0.6 and 0.5 before.
# Dividing out the training prior doesn't pay any more: on 601 held-out rounds, both this model
# and the one before it did best with little or none of it taken out, and a light touch of
# where the game really goes.
DEFAULT_PRIOR_STRENGTH = 0.0
DEFAULT_GAME_PRIOR_STRENGTH = 0.25
ESTIMATE_SHARPNESS = 1.25
"""The model spreads its probabilities too evenly to say how a guess will score, so they are
raised to this power first. On 1,052 held-out rounds the estimate came to 3,031 OpenGuessr points
against 3,096 really scored, and within about 300 at every level of confidence; unsharpened it
said 2,723, and counting only the likeliest cells, as before, 2,300."""
ASSIGN_CHUNK = 20_000
"""Locations filed into cells at a time: 20,000 against 4,096 cells is 650 MB."""


def debias(
    log_probs: np.ndarray,
    log_prior: np.ndarray | None,
    strength: float,
    game_log_prior: np.ndarray | None = None,
    game_strength: float = DEFAULT_GAME_PRIOR_STRENGTH,
) -> np.ndarray:
    """Turn log-probabilities into probabilities with the training prior divided out.

    Training photos cluster in Europe and North America, so the raw model over-predicts
    them; the game spreads rounds far more evenly. Subtracting ``strength * log_prior``
    (logit adjustment) corrects for that: 0 keeps the raw model, 1 removes the prior.
    ``game_log_prior``, when known from played rounds, is where the game really sends
    players; adding it at ``game_strength`` favours those places.
    """
    adjusted = np.asarray(log_probs, dtype=np.float64)
    if log_prior is not None and strength:
        adjusted = adjusted - strength * log_prior
    if game_log_prior is not None and game_strength:
        adjusted = adjusted + game_strength * game_log_prior
    adjusted = adjusted - adjusted.max(axis=-1, keepdims=True)
    probs = np.exp(adjusted)
    return probs / probs.sum(axis=-1, keepdims=True)


@dataclass
class GeoCells:
    centroids: np.ndarray
    """(K, 2) array of cell centres as (lat, lon) degrees."""

    @classmethod
    def fit(cls, lat: np.ndarray, lon: np.ndarray, n_cells: int, seed: int = 0) -> GeoCells:
        from sklearn.cluster import MiniBatchKMeans

        xyz = to_unit_vectors(lat, lon)
        n_cells = min(n_cells, len(xyz))
        kmeans = MiniBatchKMeans(
            n_clusters=n_cells, random_state=seed, batch_size=4096, n_init=3, max_iter=200
        ).fit(xyz)
        counts = np.bincount(kmeans.labels_, minlength=n_cells)
        centres = kmeans.cluster_centers_[counts > 0]  # drop clusters nothing was assigned to
        c_lat, c_lon = from_unit_vectors(centres)
        return cls(np.stack([c_lat, c_lon], axis=1))

    def __len__(self) -> int:
        return len(self.centroids)

    @property
    def unit_vectors(self) -> np.ndarray:
        return to_unit_vectors(self.centroids[:, 0], self.centroids[:, 1])

    def assign(self, lat, lon) -> np.ndarray:
        """Index of the nearest cell for each location: :data:`ASSIGN_CHUNK` at a time, as every
        location against every cell at once, for millions of photos, is a hundred gigabytes."""
        xyz, centres = to_unit_vectors(lat, lon), self.unit_vectors.T
        if xyz.ndim == 1:
            return np.argmax(xyz @ centres, axis=-1)
        found = [
            np.argmax(xyz[i : i + ASSIGN_CHUNK] @ centres, axis=-1)
            for i in range(0, len(xyz), ASSIGN_CHUNK)
        ]
        return np.concatenate(found) if found else np.zeros(0, np.int64)

    def distances_km(self, lat, lon) -> np.ndarray:
        """(N, K) great-circle distances from each location to each cell centre."""
        cos = np.clip(to_unit_vectors(lat, lon) @ self.unit_vectors.T, -1.0, 1.0)
        return EARTH_RADIUS_KM * np.arccos(cos)

    def cell_share(self, lat, lon, pseudo_count: float = 1.0) -> np.ndarray:
        """Share of locations in each cell, after adding ``pseudo_count`` to every cell."""
        counts = np.bincount(self.assign(lat, lon), minlength=len(self)) + pseudo_count
        return counts / counts.sum()

    def log_prior(self, lat, lon) -> np.ndarray:
        """Log share of training photos per cell (add-one smoothed)."""
        return np.log(self.cell_share(lat, lon))

    def spread_log_prior(
        self, lat, lon, tau_km: float = 300.0, pseudo_count: float = 50.0
    ) -> np.ndarray:
        """Log share of places per cell, each place spread over the cells within ~``tau_km``.

        Made for small samples like a few hundred played rounds: the spreading, plus
        ``pseudo_count`` places' worth of even share, keeps a few rounds from dominating.
        Estimated from 300 OSV-5M test photos, it added 70-100 points on other test photos.
        """
        d = self.distances_km(lat, lon)
        weights = np.exp(-(d - d.min(axis=1, keepdims=True)) / tau_km)
        weights /= weights.sum(axis=1, keepdims=True)
        share = (weights.sum(axis=0) + pseudo_count / len(self)) / (len(d) + pseudo_count)
        return np.log(share)

    def soft_targets(self, lat, lon, tau_km: float) -> np.ndarray:
        """Haversine label smoothing: cells near the true location share the target mass."""
        logits = -self.distances_km(lat, lon) / tau_km
        logits -= logits.max(axis=-1, keepdims=True)
        weights = np.exp(logits)
        return weights / weights.sum(axis=-1, keepdims=True)

    def best_guess(self, probs: np.ndarray, top_n: int = 64) -> tuple[float, float, float]:
        """Choose the candidate centre that maximises expected score.

        Returns ``(lat, lon, expected_points)``: candidates are the ``top_n`` likeliest cells, and
        ``expected_points`` what the guess should score in OpenGuessr (see :meth:`expected_points`).
        Choosing for OpenGuessr's own curve, or against every cell, did no better on held-out
        rounds (-1 and -86 points a round, give or take 9 and 19), so the choice is as it was.
        """
        probs = np.asarray(probs, dtype=np.float64)
        top = np.argsort(-probs)[:top_n]
        xyz = self.unit_vectors[top]
        dist = EARTH_RADIUS_KM * np.arccos(np.clip(xyz @ xyz.T, -1.0, 1.0))
        expected = (5000.0 * np.exp(-dist / SCORE_SCALE_KM)) @ probs[top]
        best = top[int(np.argmax(expected))]
        lat, lon = float(self.centroids[best, 0]), float(self.centroids[best, 1])
        return lat, lon, self.expected_points(probs, best)

    def expected_points(self, probs: np.ndarray, cell: int) -> float:
        """The OpenGuessr points a guess at ``cell``'s centre should score, over every cell the
        answer may be in, by the model's probabilities sharpened (:data:`ESTIMATE_SHARPNESS`)."""
        sharp = np.asarray(probs, dtype=np.float64) ** ESTIMATE_SHARPNESS
        xyz = self.unit_vectors
        dist = EARTH_RADIUS_KM * np.arccos(np.clip(xyz @ xyz[cell], -1.0, 1.0))
        return float(openguessr_score(dist) @ sharp / sharp.sum())
