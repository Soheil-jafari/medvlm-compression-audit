"""The post hoc GPU stages on the tiny model (amendment of 2026-12-27): seed 0's settings and
calibration set, thresholds from validation only, the reload check, nothing scored twice and
nothing in a registered run's folder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("torchvision")
pytest.importorskip("tokenizers")
pytest.importorskip("peft")

import tiny_vlm  # noqa: E402
import yaml  # noqa: E402
from eval_fixtures import eval_config, write_dataset  # noqa: E402

from medcompress.compression import fbr_followup as fu  # noqa: E402
from medcompress.compression.quantization.kernels import DECODER_TARGETS  # noqa: E402
from medcompress.compression.quantization.ptq import (  # noqa: E402
    MANIFEST_NAME,
    quantized_dir,
    run_quantization,
)
from medcompress.config import ConfigError, RunContext  # noqa: E402
from medcompress.data.calibration import calibration_set  # noqa: E402
from medcompress.evaluation import post_hoc as ph  # noqa: E402
from medcompress.evaluation import runner  # noqa: E402
from medcompress.evaluation.polypgen_centres import committed_values  # noqa: E402

W4 = {"backend": "gptq", "weight_bits": 4, "group_size": 16}


def _config(root: Path) -> dict:
    config = eval_config(root)
    config["evaluation"]["bootstrap_resamples"] = 5
    config["inputs"] = {"image_longest_side": 64}
    config["quantization"] = {"recipe": "by_variant", "targets": list(DECODER_TARGETS),
                              "calibration": {"size": 3}, "recipes": {"w4": dict(W4)}}  # fmt: skip
    (root / "weights.yaml").write_text(
        yaml.safe_dump({"preregistration": {"frozen_on": "2026-11-08"}})
    )
    return config


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, list, list[str]]:
    """The tiny data for every split; seed 0's quantized model as the attached hand-off."""
    samples = write_dataset(tmp_path)
    config = _config(tmp_path)
    asked: list[str] = []

    def split_samples(cfg, settings):  # noqa: ANN001, ANN202
        asked.append(settings.split)
        return samples, {}

    monkeypatch.setattr(runner, "split_samples", split_samples)
    monkeypatch.setattr(runner, "split_data_root", lambda cfg, split: tmp_path)
    run_quantization(config, RunContext("E3", seed=0, variant="w4"),
                     model=tiny_vlm.tiny_wrapper(seed=0), train=samples)  # fmt: skip
    return config, samples, asked


ARM = RunContext("E3", seed=1, variant="w4")


def _quantize(config: dict, samples: list, arm: RunContext = ARM) -> None:
    ph.quantize_seed(config, arm, calibration_seed=0, model=tiny_vlm.tiny_wrapper(seed=1),
                     train=samples)  # fmt: skip


def test_a_seed_is_quantized_with_seed_0s_images_and_settings(setup, capsys) -> None:  # noqa: ANN001
    config, samples, _ = setup
    capsys.readouterr()
    _quantize(config, samples)
    read = {s: json.loads((quantized_dir(config, RunContext("E3", seed=s, variant="w4"))
                           / MANIFEST_NAME).read_text()) for s in (0, 1)}  # fmt: skip
    for key in ("recipe", "calibration_sample_ids"):
        assert read[0][key] == read[1][key]
    own = [s.sample_id for s in calibration_set(config, samples, 3, 1, None)]
    assert own != read[1]["calibration_sample_ids"]  # not the seed's own set
    assert read[1]["start_from"]["seed"] == 1  # its own E2
    results = Path(config["paths"]["results_root"])
    rows = results / "exploratory/post_hoc/E3_w4_seed1/quantization.csv"
    assert committed_values(rows)["quantization_calibration_images"] == 3
    assert not ARM.run_dir(results).exists()  # the registered folder stays empty
    said = capsys.readouterr().out
    assert "calibration set: 3 images, seed 0's" in said and "s0" not in said.split()


def test_other_settings_images_or_no_seed_0_stop_before_quantizing(setup) -> None:  # noqa: ANN001
    config, samples, _ = setup
    path = quantized_dir(config, RunContext("E3", seed=0, variant="w4")) / MANIFEST_NAME
    good = json.loads(path.read_text())
    for change, match in (
        ({"recipe": good["recipe"] | {"group_size": 32}}, "settings differ.*group_size"),
        ({"calibration_sample_ids": good["calibration_sample_ids"][::-1]}, "not seed 0's"),
    ):
        path.write_text(json.dumps(good | change))
        with pytest.raises(ConfigError, match=match):
            _quantize(config, samples)
    path.unlink()
    with pytest.raises(ConfigError, match="not attached"):
        _quantize(config, samples)
    assert not quantized_dir(config, ARM).exists()
    for arm in (RunContext("E3", seed=0, variant="w4"), RunContext("E3", seed=1, variant="w8a8")):
        with pytest.raises(ConfigError, match="not one of the post hoc models"):
            _quantize(config, samples, arm)


def test_a_quantized_seed_is_scored_once_with_its_validation_thresholds(setup) -> None:  # noqa: ANN001
    config, _, asked = setup
    model = tiny_vlm.tiny_wrapper(seed=1)
    ph.evaluate_internal(config, ARM, model=model)
    assert asked == ["val", "test", "test_unfiltered"]
    ph.evaluate_external(config, ARM, recipe=False, model=model)
    assert asked[-1] == "external_test"
    outputs, results = (Path(config["paths"][k]) for k in ("output_root", "results_root"))
    mine = ph.model_of(ARM, False)
    fitted = committed_values(ph.rows_file(results, mine, "val"))
    for split in ("test", "test_unfiltered", "external_test"):
        saved = np.load(ph.outcomes_file(outputs, mine, split))
        for f, t in zip(saved["probe_findings"], saved["probe_op_threshold"], strict=True):
            assert t == pytest.approx(fitted[f"op_threshold:{f}"])
    names = sorted(p.relative_to(outputs).as_posix() for p in outputs.rglob("*.npz"))
    assert names == [f"post_hoc/E3_w4_seed1/{n}" for n in (
        "external/outcomes_external.npz", "internal/outcomes.npz", "internal/outcomes_test.npz",
        "internal/outcomes_test_unfiltered.npz")]  # fmt: skip
    assert not ARM.run_dir(results).exists() and not ARM.run_dir(outputs).exists()
    with pytest.raises(ConfigError, match="scored twice"):
        ph.evaluate_internal(config, ARM, model=model)
    with pytest.raises(ConfigError, match="scored twice"):
        ph.evaluate_external(config, ARM, recipe=False, model=model)


def test_polypgen_needs_the_validation_outcomes_first(setup) -> None:  # noqa: ANN001
    config, _, asked = setup
    with pytest.raises(ConfigError, match="thresholds"):
        ph.evaluate_external(config, ARM, recipe=False, model=tiny_vlm.tiny_wrapper(seed=1))
    assert asked == []


def test_a_follow_up_model_must_reproduce_its_margins_and_keeps_its_thresholds(
    setup,
    monkeypatch: pytest.MonkeyPatch,  # noqa: ANN001
) -> None:
    config, _, asked = setup
    e2 = RunContext("E2", seed=0)
    model = tiny_vlm.tiny_wrapper(seed=0)
    monkeypatch.setattr(fu, "load_with_adapter", lambda cfg, arm, adapter: model)
    with pytest.raises(ConfigError):  # no committed validation rows
        ph.evaluate_external(config, e2, recipe=True)
    results = Path(config["paths"]["results_root"])
    rows = fu.rows_path(results / "exploratory" / fu.SUBDIR, "E2", "val")
    rows.parent.mkdir(parents=True)
    rows.write_text("experiment,budget,seed,metric,value,ci_low,ci_high\n" + "".join(
        f"sampling_only:E2,,0,op_threshold:{f},{t},,\n" for f, t in (("polyp", 0.25),
                                                                     ("bleeding", -0.5))
    ))  # fmt: skip
    with pytest.raises(ConfigError, match="no follow-up model"):
        ph.evaluate_external(config, e2, recipe=True)
    margins = fu._validation_margins(model, fu.split_config(config, "val"))
    folder = fu.model_dir(config, "E2")
    folder.mkdir(parents=True)
    other = margins | {"probe_margin": margins["probe_margin"] + 1}
    np.savez(folder / fu.RELOAD_FILE, **other)
    asked.clear()
    with pytest.raises(ValueError, match="does not reproduce"):
        ph.evaluate_external(config, e2, recipe=True)
    assert "external_test" not in asked  # stopped before PolypGen
    np.savez(folder / fu.RELOAD_FILE, **margins)
    ph.evaluate_external(config, e2, recipe=True)
    mine = ph.model_of(e2, True)
    saved = np.load(ph.outcomes_file(config["paths"]["output_root"], mine, "external_test"))
    used = dict(zip(saved["probe_findings"], saved["probe_op_threshold"], strict=True))
    assert used == {"polyp": 0.25}  # PolypGen has polyps only
    assert ph.rows_file(results, mine, "external_test").is_file()
