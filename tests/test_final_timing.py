"""RC-T1's runner: models, GPU checks, pass criteria and the zip (no GPU, no network)."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from medcompress import final_timing as ft
from medcompress.config import ConfigError, load_config

REPO = Path(__file__).resolve().parents[1]
L4 = "NVIDIA L4"


def _config() -> dict[str, Any]:
    return load_config("base.yaml")


def _reading(name: str = L4, used: int = 1, load: int = 0, uuid: str = "GPU-a") -> str:
    return f"0, {name}, {uuid}, 580.1, 23034, {used}, {load}, 40, 11.5\n"


def _smi(*readings: str, processes: str = ""):
    queue = list(readings)

    def answer(query: str) -> str:
        if "compute-apps" in query:
            return processes
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return answer


def _write(work: Path, model: ft.TimedModel, *, gpu: str = L4, kernels: float | None = 1.0,
           dry_run: bool = False, drop: str = "") -> None:  # fmt: skip
    from medcompress.evaluation.efficiency import QUANTIZED_ARMS

    rows_file, setup_file, prefix = ft.names_for(dry_run)
    folder = model.run.run_dir(work / "results")
    folder.mkdir(parents=True, exist_ok=True)
    values = {"peak_memory_bytes": 5e9, "cold_latency_s": 2.0, "warm_latency_s": 1.0,
              "throughput_samples_per_s": 1.0}  # fmt: skip
    if model.run.experiment_id in QUANTIZED_ARMS and kernels is not None:
        values["low_precision_kernels_ok"] = kernels
    values.pop(drop, None)
    with (folder / rows_file).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "budget", "seed", "metric", "value"])
        for metric, value in values.items():
            writer.writerow([model.run.experiment_tag, model.run.budget or "", 0,
                             prefix + metric, value])  # fmt: skip
    _expected, protocol = ft.expected_run(_config(), dry_run)
    setup = {"hardware": {"gpus": [{"name": gpu}]}, "protocol": {**protocol, "n_samples": 32}}
    (folder / setup_file).write_text(json.dumps(setup))
    (folder / "environment.json").write_text("{}")


def _gpus(uuid: str = "GPU-a", name: str = L4) -> list[dict[str, str]]:
    return ft.read_gpus(_smi(_reading(name, uuid=uuid)))


def test_the_models_are_the_rows_of_t5() -> None:
    import pandas as pd

    from medcompress.evaluation.report import efficiency_table

    table = efficiency_table(pd.DataFrame()).splitlines()
    rows = {r.split(" &")[0].replace("\\_", "_") for r in table if r.startswith("E")}
    tags = [m.run.experiment_tag for m in ft.MODELS]
    assert len(tags) == 15 and set(tags) == rows
    assert all(m.run.seed == 0 for m in ft.MODELS)
    assert all((m.run.budget == "B2") == (m.run.experiment_id in ("E5", "E6", "E7", "E8"))
               for m in ft.MODELS)  # fmt: skip
    assert [m.key for m in ft.MODELS][:2] == ["E0", "E9"] and ft.MODELS[-1].key == "E3-awq_w4"


def test_no_dataset_of_the_timing_holds_polypgen_and_the_card_lists_each() -> None:
    card = (REPO / "docs/runs/RC-T1_final_timing.md").read_text(encoding="utf-8")
    refs = ft.datasets_of(ft.MODELS)
    assert len(refs) == len(set(refs)) == 13
    for ref in refs:
        ft.refuse_polypgen(ref, ["x/bundle_manifest.json"])
        assert "/x2s-" not in ref and ref in card, ref
    with pytest.raises(ft.TimingError, match="PolypGen"):
        ft.refuse_polypgen("stamir/polypgen-raw-packed", [])
    with pytest.raises(ft.TimingError, match="PolypGen"):
        ft.refuse_polypgen("stamir/other", ["E2_seed0_external_outcomes/a.npz"])


def test_only_one_gpu_of_the_decided_type_is_accepted() -> None:
    from medcompress.evaluation.efficiency import require_timing_gpu, timing_target

    config = _config()
    assert config["hardware"]["final_timing"] == L4 and config["hardware"]["precision"] == "fp16"
    assert config["hardware"]["timing_role"] == "development"
    config["hardware"]["timing_role"] = "final"
    target, measurement = timing_target(config)
    require_timing_gpu(target, measurement, [{"name": L4}])
    ft.require_one(_gpus(), L4)
    for names in ([], ["Tesla T4"], ["NVIDIA L40S"], ["NVIDIA L40"], [L4, L4]):
        with pytest.raises(ConfigError, match="NVIDIA L4"):
            require_timing_gpu(target, measurement, [{"name": n} for n in names])
        with pytest.raises(ft.TimingError, match="exactly one"):
            ft.require_one([{"name": n} for n in names], L4)


def test_the_final_role_stops_before_a_model_is_loaded(tmp_path: Path) -> None:
    from medcompress.config import RunContext
    from medcompress.evaluation import efficiency

    config = _config()
    config["hardware"] = {**config["hardware"], "timing_role": "final", "final_timing": "No GPU"}
    config["paths"]["results_root"] = str(tmp_path)
    with pytest.raises(ConfigError, match="the final timing runs on one No GPU"):
        efficiency.run_efficiency_benchmark(config, RunContext("E2", seed=0))
    assert not list(tmp_path.iterdir())


def test_a_dry_run_has_its_own_files_and_no_table_reads_them(tmp_path: Path) -> None:
    from medcompress.evaluation.aggregate import iter_result_files
    from medcompress.evaluation.efficiency import EfficiencyProtocol, timing_target

    config = _config()
    config["hardware"]["timing_role"] = "dry_run"
    target, measurement = timing_target(config)
    protocol = EfficiencyProtocol.from_config(measurement)
    assert (target.rows_file, target.setup_file, target.prefix) == ft.names_for(True)
    assert (protocol.warmup_runs, protocol.repeats, protocol.samples) == (1, 1, 32)
    config["hardware"]["timing_role"] = "final"
    final, measurement = timing_target(config)
    protocol = EfficiencyProtocol.from_config(measurement)
    assert (final.rows_file, final.setup_file, final.prefix) == ft.names_for(False)
    assert (protocol.warmup_runs, protocol.repeats, protocol.samples) == (3, 5, 32)
    _write(tmp_path, ft.MODELS[2], dry_run=True)
    _write(tmp_path, ft.MODELS[2])
    found = [f.path.name for f in iter_result_files(tmp_path / "results")]
    assert found == ["efficiency_final.csv"]


def test_the_gpu_must_be_idle_in_every_reading() -> None:
    quiet, waits = _reading(), []
    assert ft.require_idle(smi=_smi(quiet), sleep=waits.append)[0]["name"] == L4
    assert waits == [1.0] * 4
    for busy in (_reading(used=900), _reading(load=7)):
        with pytest.raises(ft.GPUBusyError, match="not idle"):
            ft.require_idle(smi=_smi(quiet, quiet, busy), sleep=lambda _s: None)
    with pytest.raises(ft.GPUBusyError, match="1 process"):
        ft.require_idle(smi=_smi(quiet, processes="123, 500\n"), sleep=lambda _s: None)
    # right after our own run: a little patience, then the same rule
    late = _smi(_reading(used=900), quiet)
    assert ft.require_idle(smi=late, sleep=lambda _s: None, patience_s=10)
    with pytest.raises(ft.GPUBusyError):
        ft.require_idle(smi=_smi(_reading(load=5)), sleep=lambda _s: None, patience_s=10)
    with pytest.raises(ft.TimingError, match="no GPU"):
        ft.read_gpus(_smi(""))


def test_the_criteria_of_the_card(tmp_path: Path) -> None:
    ok, lines = ft.verify(tmp_path, _config())
    assert not ok and lines[0] == "E0: FAIL: not timed" and lines[-1].startswith("NOT COMPLETE")
    for model in ft.MODELS:
        _write(tmp_path, model)
        ft.log_gpu(tmp_path, model.key, "before", _gpus())
    ok, lines = ft.verify(tmp_path, _config())
    assert ok and lines[-1] == "ALL PASS (15 models)" and "same machine: PASS" in lines
    by_key = {m.key: m for m in ft.MODELS}

    def failure(key: str, **wrong: Any) -> str:
        _write(tmp_path, by_key[key], **wrong)
        ok, lines = ft.verify(tmp_path, _config())
        _write(tmp_path, by_key[key])
        assert not ok
        return next(x for x in lines if x.startswith(f"{key}: FAIL"))

    assert "kernel check: 0.0" in failure("E3-w4", kernels=0.0)
    assert "kernel check: None" in failure("E9", kernels=None)
    assert "GPU ['Tesla T4']" in failure("E2", gpu="Tesla T4")
    assert "no peak memory" in failure("E7-B2", drop="peak_memory_bytes")
    ft.log_gpu(tmp_path, "E2", "before", _gpus(uuid="GPU-b"))
    ok, lines = ft.verify(tmp_path, _config())
    assert not ok and any("different values of uuid" in x for x in lines)


@pytest.fixture()
def inputs(tmp_path: Path) -> Path:
    """The folders of the datasets as Kaggle or the download lays them out."""
    root = tmp_path / "input"
    for ref in ft.datasets_of(ft.MODELS):
        folder = root / ref / "bundle"
        folder.mkdir(parents=True)
        kind = "shared_data" if ref == ft.SHARED_DATA else "adapter"
        (folder / "bundle_manifest.json").write_text(json.dumps({"kind": kind}))
        if ref == ft.SHARED_DATA:
            (folder / "private").mkdir()
    return root


def test_each_model_gets_its_own_inputs_and_roots(inputs: Path, tmp_path: Path) -> None:
    by_key = {m.key: m for m in ft.MODELS}
    args = ft.command(by_key["E8-B2"], input_root=inputs, work=tmp_path, repo=REPO, dry_run=False)
    text = " ".join(args).replace("\\", "/")
    assert "--exp E8 --seed 0 --budget B2 -o hardware.timing_role=final" in text
    assert text.count("--from") == 3 and "/stamir/e8-b2-seed0/bundle" in text
    assert "medcompress-data/bundle --from" in text and "removal_root=" in text
    env = ft.run_environment(tmp_path, "E8-B2")
    assert Path(env["MEDCOMPRESS_RESULTS_ROOT"]) == tmp_path / "results"
    assert "E8-B2" in env["MEDCOMPRESS_CHECKPOINT_ROOT"]
    with pytest.raises(ft.TimingError, match="not under"):
        ft.handoff_paths(["stamir/unknown-model"], inputs)


def test_stage_07_accepts_the_command_of_every_model(inputs: Path, tmp_path: Path) -> None:
    from medcompress.cli import build_parser, parse_stage_args

    for model in ft.MODELS:
        args = ft.command(model, input_root=inputs, work=tmp_path, repo=REPO, dry_run=False)
        assert Path(args[1]).is_file()
        _args, run = parse_stage_args(
            build_parser("x"), args[2:], script="scripts/07_benchmark_efficiency.py"
        )
        assert run == model.run, model.key


def test_the_login_never_reaches_a_timed_process(monkeypatch: Any, tmp_path: Path) -> None:
    for key in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        monkeypatch.setenv(key, "fixture-value")
    assert "fixture-value" not in ft.run_environment(tmp_path, "E2").values()


def test_a_stopped_run_continues_and_a_failure_does_not_stop_the_rest(
    inputs: Path, tmp_path: Path
) -> None:
    models = ft.pick(["E2", "e3-w4", "E7-B2"])
    by_exp = {m.run.experiment_id: m for m in models}
    called: list[str] = []

    def call(args: list[str], _env: Any, _log: Path) -> int:
        exp = args[args.index("--exp") + 1]
        called.append(exp)
        if exp == "E3" and called.count("E3") == 1:
            return 1
        _write(tmp_path, by_exp[exp])
        return 0

    def run() -> list[str]:
        return ft.run_models(models, config=_config(), input_root=inputs, work=tmp_path, repo=REPO,
                             dry_run=False, call=call, idle=lambda **_k: _gpus())  # fmt: skip

    first = run()
    assert [x.split(":")[1].split()[0] for x in first] == ["PASS", "FAIL", "PASS"]
    assert "exit code 1 (logs/E3-w4.txt); not timed" in first[1]
    second = run()
    assert called == ["E2", "E3", "E7", "E3"]
    assert second[0] == "E2: already timed" and second[1].startswith("E3-w4: PASS")
    with pytest.raises(ft.TimingError, match="unknown model"):
        ft.pick(["E11"])


def test_a_model_timed_next_to_something_else_is_not_kept(inputs: Path, tmp_path: Path) -> None:
    model = ft.pick(["E2"])[0]

    def idle(patience_s: float = 0.0) -> list[dict[str, str]]:
        if patience_s:
            raise ft.GPUBusyError("GPU 0 is not idle")
        return _gpus()

    def call(*_args: Any) -> int:
        _write(tmp_path, model)
        return 0

    with pytest.raises(ft.GPUBusyError, match="E2 is not kept"):
        ft.run_models([model], config=_config(), input_root=inputs, work=tmp_path, repo=REPO,
                      dry_run=False, call=call, idle=idle)  # fmt: skip
    assert not list(tmp_path.rglob("efficiency_final.csv"))


def test_the_dry_run_skips_the_teacher_on_one_t4(inputs: Path, tmp_path: Path) -> None:
    t4 = [{**_gpus(name="Tesla T4")[0], "memory.total": "15360"}]
    seen: list[dict[str, str]] = []

    def call(_args: list[str], env: Any, _log: Path) -> int:
        seen.append(env)
        _write(tmp_path, ft.pick(["E2"])[0], gpu="Tesla T4", dry_run=True)
        return 0

    lines = ft.run_models(ft.pick(["E0", "E2"]), config=_config(), input_root=inputs,
                          work=tmp_path, repo=REPO, dry_run=True, call=call,
                          idle=lambda **_k: t4)  # fmt: skip
    assert "skipped" in lines[0] and lines[1].startswith("E2: PASS")
    assert len(seen) == 1 and seen[0]["CUDA_VISIBLE_DEVICES"] == "0"


def test_the_zip_never_overwrites_the_development_records(tmp_path: Path) -> None:
    models = ft.pick(["E2", "E7-B2"])
    for model in models:
        _write(tmp_path, model)
        ft.log_gpu(tmp_path, model.key, "before", _gpus())
    ok, target = ft.pack(tmp_path, _config(), commit="abc", models=models)
    assert ok and target.name == "results_RC-T1.zip"
    names = zipfile.ZipFile(target).namelist()
    assert "results/E7/B2/seed0/environment_final.json" in names
    assert "results/E2/nobudget/seed0/efficiency_final.csv" in names
    assert not [n for n in names if n.endswith("/environment.json") or n.endswith("efficiency.csv")]
    ok, target = ft.pack(tmp_path, _config(), commit="abc")
    assert not ok and target.name == "results_RC-T1_INCOMPLETE.zip"
    assert [p.name for p in tmp_path.glob("*.zip")] == [target.name]


class _Api:
    """A Kaggle client that writes one small hand-off."""

    def __init__(self, source: Path) -> None:
        self.source, self.calls = source, 0

    def dataset_download_files(self, ref: str, path: str, unzip: bool, quiet: bool) -> None:
        import shutil

        self.calls += 1
        shutil.copytree(self.source, Path(path) / self.source.name)


def test_a_download_is_verified_and_done_once(tmp_path: Path) -> None:
    from medcompress.utils.bundles import BundleError, export_handoff

    adapter = tmp_path / "ckpt/E2/seed0/adapter"
    adapter.mkdir(parents=True)
    (adapter / "weights.bin").write_bytes(b"fixture")
    config = {"paths": {"checkpoint_root": str(tmp_path / "ckpt")}}
    source = tmp_path / "E2_seed0_adapter"
    export_handoff(config, [("checkpoint_root", "E2/seed0")], source, kind="adapter", meta={})
    listed = {f"{source.name}/{p.relative_to(source).as_posix()}": p.stat().st_size
              for p in source.rglob("*") if p.is_file()}  # fmt: skip
    api, root = _Api(source), tmp_path / "input"
    assert "verified" in ft.download_dataset(api, "me/e2-seed0-adapter", root, listed)
    assert "already there" in ft.download_dataset(api, "me/e2-seed0-adapter", root, listed)
    assert api.calls == 1 and ft.handoff_paths(["me/e2-seed0-adapter"], root)
    weights = next(source.rglob("weights.bin"))
    weights.unlink()  # export_handoff may have hard-linked it
    weights.write_bytes(b"changed")
    with pytest.raises(BundleError):
        ft.download_dataset(api, "me/other-name", root, listed)
    with pytest.raises(ft.TimingError, match="hand-offs here"):
        ft.download_dataset(api, "me/third-name", root, {**listed, "b/bundle_manifest.json": 1})


def test_the_7b_fits_one_l4_with_the_room_e9_keeps() -> None:
    from medcompress.compression.quantization.ptq import gptq_max_memory

    weights = 2 * 8_292_166_656  # the teacher in 16 bit
    caps = gptq_max_memory([ft.MIN_GPU_BYTES], weights, 18944, 3584)
    assert caps[0] >= weights
    assert ft.MIN_GPU_BYTES / ft.GIB < 21.5  # an L4 shows about 22 GiB
