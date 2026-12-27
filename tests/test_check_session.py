"""``scripts/check_session.py``: every reason not to start is named before any GPU work."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from medcompress.utils.kaggle_dataset import DatasetError

REPO = Path(__file__).resolve().parents[1]
DATA = ("soheiljafarifard/medcompress-data", "stamir/x2s-e0-s0")


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):  # noqa: ANN201
    spec = importlib.util.spec_from_file_location("cs_", REPO / "scripts" / "check_session.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr("medcompress.inputs.input_root", lambda: tmp_path)
    monkeypatch.setattr(module, "gpu_count", lambda: 2)
    monkeypatch.setattr(module, "login", lambda: "soheiljafarifard")
    monkeypatch.setenv("MEDCOMPRESS_SHARE_WITH", "stamir")
    (tmp_path / "datasets" / "soheiljafarifard" / "medcompress-data" / "x").mkdir(parents=True)
    (tmp_path / "x2s-e0-s0" / "x").mkdir(parents=True)  # the older place
    return module


ARGS = ["--user", "soheiljafarifard", "--gpus", "1", "--share-with", "stamir"]


def test_a_complete_session_passes(script, capsys) -> None:  # noqa: ANN001
    assert script.main([*ARGS, *DATA]) == 0
    assert "SESSION OK: 2 datasets" in capsys.readouterr().out


def test_every_problem_is_named_at_once(script, capsys, monkeypatch, tmp_path) -> None:  # noqa: ANN001
    def off() -> str:
        raise DatasetError("no Kaggle login: add the Secret KAGGLE_API_TOKEN")

    monkeypatch.setattr(script, "login", off)
    monkeypatch.setattr(script, "gpu_count", lambda: 0)
    monkeypatch.delenv("MEDCOMPRESS_SHARE_WITH")
    (tmp_path / "datasets" / "stamir" / "empty").mkdir(parents=True)
    assert script.main([*ARGS, *DATA, "stamir/none", "stamir/empty"]) == 3
    said = capsys.readouterr().out
    assert "SESSION OK" not in said and said.count("STOP:") == 5
    for part in ("stamir/none", "stamir/empty", "no Kaggle login", "MEDCOMPRESS_SHARE_WITH",
                 "0 GPU(s), 1 needed"):  # fmt: skip
        assert part in said


def test_the_wrong_account_and_polypgen_on_account_3_stop(script, capsys) -> None:  # noqa: ANN001
    argv = ["--user", "alexbd79", "--share-with", "stamir", *DATA]
    assert script.main(argv) == 3
    said = capsys.readouterr().out
    assert "log in as soheiljafarifard, not alexbd79" in said and "never to alexbd79" in said


def test_more_than_fifty_datasets_stop(script, capsys) -> None:  # noqa: ANN001
    assert script.main([*ARGS, "--no-login", *DATA, *(f"a/b{i}" for i in range(49))]) == 3
    assert "51 datasets" in capsys.readouterr().out


def test_an_address_needs_its_owner(script) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit):
        script.main([*ARGS, "medcompress-data"])
