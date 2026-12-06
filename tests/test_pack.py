import json
import zipfile

from geoguessr_ai.cli import main
from geoguessr_ai.model.pack import pack_rounds
from geoguessr_ai.model.rounds import find_rounds


def _save_round(runs, session, number, view_bytes=1000):
    folder = runs / session / f"round_{number:02d}"
    folder.mkdir(parents=True)
    (folder / "round.json").write_text(json.dumps({"answer": {"lat": 48.8, "lon": 2.3}}))
    for view in range(2):
        (folder / f"view_{view}.jpg").write_bytes(b"\xff" * view_bytes)
    (folder / "result.png").write_bytes(b"result screen")
    (folder / "map.png").write_bytes(b"map")


def test_packs_what_training_reads_and_unpacks_into_the_same_rounds(tmp_path):
    runs, out, other = tmp_path / "runs", tmp_path / "packed", tmp_path / "other-runs"
    _save_round(runs, "20261203-172055", 1)
    _save_round(runs, "20261203-172055", 2)
    _save_round(runs, "20261205-181823", 1)

    (part,) = pack_rounds(runs, out)

    with zipfile.ZipFile(part) as packed:
        names = packed.namelist()
        packed.extractall(other)
    assert "20261203-172055/round_02/view_1.jpg" in names
    assert not [name for name in names if name.endswith(".png")]
    assert [r.id for r in find_rounds(other)] == [r.id for r in find_rounds(runs)]


def test_starts_another_zip_before_one_grows_too_big_never_splitting_a_round(tmp_path):
    runs = tmp_path / "runs"
    for number in range(1, 6):
        _save_round(runs, "20261203-172055", number, view_bytes=1000)

    parts = pack_rounds(runs, tmp_path / "packed", part_bytes=4500)  # two rounds a zip

    assert [p.name for p in parts] == ["rounds-01.zip", "rounds-02.zip", "rounds-03.zip"]
    rounds = []
    for part in parts:
        with zipfile.ZipFile(part) as packed:
            rounds += sorted({name.rsplit("/", 1)[0] for name in packed.namelist()})
    assert rounds == [f"20261203-172055/round_{n:02d}" for n in range(1, 6)]


def test_pack_rounds_command(tmp_path, capsys):
    runs = tmp_path / "runs"
    _save_round(runs, "20261203-172055", 1)

    main(["pack-rounds", "--runs", str(runs), "--out", str(tmp_path / "packed")])

    assert (tmp_path / "packed" / "rounds-01.zip").exists()
    assert "Expand-Archive" in capsys.readouterr().out
