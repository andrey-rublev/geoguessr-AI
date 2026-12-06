import numpy as np
import pytest

from geoguessr_ai.geo import haversine_km
from geoguessr_ai.model import neighbours
from geoguessr_ai.model.geocells import GeoCells
from geoguessr_ai.model.neighbours import (
    VOTE_FLOOR,
    VOTE_STRENGTH,
    Neighbours,
    load_neighbours,
)
from geoguessr_ai.model.rounds import ROUNDS_FILE, RoundEmbeddings

PARIS, TOKYO = (48.86, 2.35), (35.68, 139.69)
CELLS = GeoCells(np.array([PARIS, TOKYO]))
NANTES, LYON = (47.22, -1.55), (45.76, 4.84)  # both nearer Paris than Tokyo
LOOKS = np.eye(4, dtype=np.float32)  # four ways a place can look


def test_moves_the_guess_towards_the_reference_that_looks_most_alike():
    refs = Neighbours.build(LOOKS[:2], [NANTES[0], LYON[0]], [NANTES[1], LYON[1]], CELLS)

    lat, lon = refs.near(LOOKS[1] * 3, cell=0)  # looks like Lyon; the query needn't be unit length

    assert haversine_km(lat, lon, *LYON) < 1


def test_only_looks_in_the_chosen_cell():
    refs = Neighbours.build(LOOKS[:2], [NANTES[0], TOKYO[0]], [NANTES[1], TOKYO[1]], CELLS)

    lat, lon = refs.near(LOOKS[1], cell=0)  # looks like Tokyo, but the model chose Paris's cell

    assert haversine_km(lat, lon, *NANTES) < 1


def test_says_nothing_for_a_cell_without_references():
    refs = Neighbours.build(LOOKS[:1], [NANTES[0]], [NANTES[1]], CELLS)
    assert refs.near(LOOKS[0], cell=1) is None


def test_loads_photos_and_each_round_once(tmp_path):
    np.savez(
        tmp_path / "osv5m-train-00.npz",
        ids=np.array(["a"]),
        lat=np.array([NANTES[0]], np.float32),
        lon=np.array([NANTES[1]], np.float32),
        embeddings=LOOKS[:1].astype(np.float16),
        backbone=np.array("fake/backbone"),
    )
    crops = np.array([[0, 1, 0, 0], [0, 1, 0.2, 0]], np.float32)  # two crops of one round
    RoundEmbeddings(
        crops,
        np.array(["s/round_01"] * 2),
        np.full(2, LYON[0]),
        np.full(2, LYON[1]),
        "fake/backbone",
    ).save(tmp_path / ROUNDS_FILE)

    refs = load_neighbours(tmp_path, "fake/backbone", CELLS)

    assert len(refs) == 2
    lat, lon = refs.near(LOOKS[1], cell=0)
    assert haversine_km(lat, lon, *LYON) < 1


def test_loads_nothing_seen_through_another_image_model(tmp_path):
    RoundEmbeddings(
        LOOKS[:1],
        np.array(["s/round_01"]),
        np.array([LYON[0]]),
        np.array([LYON[1]]),
        "other/backbone",
    ).save(tmp_path / ROUNDS_FILE)
    assert load_neighbours(tmp_path, "fake/backbone", CELLS) is None
    assert load_neighbours(tmp_path / "missing", "fake/backbone", CELLS) is None


def test_says_nothing_for_a_cell_beyond_the_references():
    refs = Neighbours.build(LOOKS[:1], [NANTES[0]], [NANTES[1]], CELLS)
    assert refs.near(LOOKS[0], cell=5) is None


def test_the_references_most_alike_vote_for_their_cells():
    refs = Neighbours.build(LOOKS[:2], [NANTES[0], TOKYO[0]], [NANTES[1], TOKYO[1]], CELLS)

    votes = refs.vote(LOOKS[1], n_cells=3)  # looks like Tokyo; a third cell has no references

    assert votes[1] > 9 * votes[0]
    assert votes[2] == pytest.approx(VOTE_FLOOR**VOTE_STRENGTH)  # nothing ruled out


def test_votes_from_16_bit_references():
    refs = Neighbours.build(
        LOOKS[:2].astype(np.float16), [NANTES[0], TOKYO[0]], [NANTES[1], TOKYO[1]], CELLS
    )
    assert np.argmax(refs.vote(LOOKS[0], n_cells=2)) == 0


def _photos(path, places, looks):
    np.savez(
        path,
        ids=np.array([str(i) for i in range(len(places))]),
        lat=np.array([p[0] for p in places], np.float32),
        lon=np.array([p[1] for p in places], np.float32),
        embeddings=np.asarray(looks, np.float16),
        backbone=np.array("fake/backbone"),
    )


def test_references_are_gathered_once_and_shared_from_one_file(tmp_path, monkeypatch):
    _photos(tmp_path / "osv5m-train-00.npz", [NANTES], LOOKS[:1])
    _photos(tmp_path / "osv5m-train-01.npz", [TOKYO], LOOKS[1:2])
    first = load_neighbours(tmp_path, "fake/backbone", CELLS)

    def gather_again(*_):
        raise AssertionError("gathered again")

    monkeypatch.setattr(neighbours, "_gather", gather_again)
    again = load_neighbours(tmp_path, "fake/backbone", CELLS)

    assert isinstance(again.embeddings, np.memmap)
    assert np.array_equal(again.embeddings, first.embeddings)
    assert np.array_equal(again.cell, CELLS.assign([NANTES[0], TOKYO[0]], [NANTES[1], TOKYO[1]]))
    assert np.argmax(again.vote(LOOKS[1], n_cells=len(CELLS))) == again.cell[1]


def test_references_are_gathered_again_with_a_new_shard_and_the_old_let_go(tmp_path):
    _photos(tmp_path / "osv5m-train-00.npz", [NANTES], LOOKS[:1])
    assert len(load_neighbours(tmp_path, "fake/backbone", CELLS)) == 1
    _photos(tmp_path / "osv5m-train-01.npz", [TOKYO], LOOKS[1:2])

    refs = load_neighbours(tmp_path, "fake/backbone", CELLS)

    assert len(refs) == 2
    del refs  # Windows can't remove a file still mapped
    load_neighbours(tmp_path, "fake/backbone", CELLS)
    assert len(list((tmp_path / neighbours.REFERENCES).iterdir())) == 1


def test_references_are_filed_into_each_models_cells(tmp_path):
    _photos(tmp_path / "osv5m-train-00.npz", [NANTES, TOKYO], LOOKS[:2])
    load_neighbours(tmp_path, "fake/backbone", CELLS)
    other = GeoCells(CELLS.centroids[::-1].copy())

    refs = load_neighbours(tmp_path, "fake/backbone", other)

    assert np.array_equal(refs.cell, other.assign([NANTES[0], TOKYO[0]], [NANTES[1], TOKYO[1]]))
