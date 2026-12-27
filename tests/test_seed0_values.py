"""docs/results/SEED0_VALUES.md holds the committed rows, unchanged and up to date."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]


def _script() -> Any:
    spec = importlib.util.spec_from_file_location("seed0_values", REPO / "scripts/seed0_values.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_page_is_what_the_committed_rows_give() -> None:
    script = _script()
    page = script.OUT.read_text(encoding="utf-8")
    assert page == script.document(REPO / "results")


def test_every_seed_0_arm_of_each_test_has_its_row() -> None:
    script = _script()
    page = script.OUT.read_text(encoding="utf-8").split("\n## ")[1:]
    assert len(page) == 3
    skipped = {"exploratory", "superseded", "smoke", "summary"}
    for text, (name, split, _title) in zip(page, script.TESTS, strict=True):
        files = [p for p in (REPO / "results").rglob(f"seed0/{name}")
                 if p.relative_to(REPO / "results").parts[0] not in skipped]  # fmt: skip
        main = text.split("**Ulcerative")[0]
        assert main.count("\n| ") - 1 == len(files), name
        assert ("does not exist for PolypGen" in text) == (split is None)


def test_one_value_is_the_one_in_its_file() -> None:
    path = REPO / "results/E2/nobudget/seed0/metrics_test.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = {r["metric"]: r for r in csv.DictReader(handle)}
    page = _script().OUT.read_text(encoding="utf-8").split("\n## ")[1]
    line = next(x for x in page.splitlines() if x.startswith("| E2 |"))
    assert line.split(" | ")[1] == f"{float(rows['overall_accuracy']['value']):.3f}"
