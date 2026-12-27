"""The final timing of RC-T1 on one rented GPU: which models, from which datasets, and the steps.

``scripts/final_timing.py`` is the command line; the guide is ``docs/runs/RC-T1_final_timing.md``.
The timing itself is stage 07 (``scripts/07_benchmark_efficiency.py``), one fresh process per
model, with ``hardware.timing_role=final``. This module finds the inputs, checks that the GPU is
the decided one and idle, keeps a log of it, checks the card's pass criteria and packs the zip.

A dry run (``hardware.timing_role=dry_run``) takes the same way on a Kaggle T4 with one pass
instead of five. Its files are called ``efficiency_dry_run.csv`` and no table reads them.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medcompress.config import ConfigError, RunContext

SHARED_DATA = "soheiljafarifard/medcompress-data"
"""The images (public Kvasir), the splits and the masks' links. The timing reads 32 images of it."""

TEACHER = "soheiljafarifard/e0-teacher-adapter"
STUDENT = "soheiljafarifard/e2-seed0-adapter"
E3 = "alexbd79/e3-seed0-handoff"
TAYLOR_E6 = "alexbd79/g2-b2-seed0-pruned-s2"
E7 = "soheiljafarifard/g2-b2-seed0-pruned-s4"


@dataclass(frozen=True)
class TimedModel:
    """One row of T5: the run and the Kaggle datasets that hold it."""

    run: RunContext
    datasets: tuple[str, ...]
    teacher: bool = False  # the 7B: more than one T4 in 16 bit

    @property
    def key(self) -> str:
        """``E3-w4``, ``E7-B2``: the name used by ``--only``, the logs and the report."""
        parts = (self.run.experiment_id, self.run.variant, self.run.budget)
        return "-".join(p for p in parts if p)


def _model(exp: str, *datasets: str, variant: str | None = None, budget: str | None = None,
           teacher: bool = False) -> TimedModel:  # fmt: skip
    return TimedModel(RunContext(exp, seed=0, budget=budget, variant=variant), datasets, teacher)


MODELS: tuple[TimedModel, ...] = (
    # the 7B first: the only two that need more than 16 GB, so a problem shows early
    _model("E0", TEACHER, teacher=True),
    _model("E9", TEACHER, "soheiljafarifard/e9-seed0-quantized", teacher=True),
    _model("E2", STUDENT),
    _model("E1", "soheiljafarifard/1-seed0-adapter"),  # the address; its title is e1-seed0-adapter
    _model("E3", STUDENT, E3, variant="w8"),
    _model("E3", STUDENT, E3, variant="w4"),
    _model("E3", STUDENT, E3, variant="w8a8"),
    _model("E4", "soheiljafarifard/e4-seed0-quantized"),
    _model("E5", STUDENT, "soheiljafarifard/g2-b2-seed0-pruned-s1a", variant="magnitude",
           budget="B2"),
    _model("E5", STUDENT, "soheiljafarifard/g2-b2-seed0-pruned-s1b", variant="activation",
           budget="B2"),
    _model("E5", STUDENT, TAYLOR_E6, variant="taylor", budget="B2"),
    _model("E6", STUDENT, TAYLOR_E6, budget="B2"),
    _model("E7", STUDENT, E7, budget="B2"),
    _model("E8", STUDENT, E7, "stamir/e8-b2-seed0", budget="B2"),
    # last: its kernel is by far the slowest (15 s per answer on a T4)
    _model("E3", STUDENT, "alexbd79/e3-seed0-awq", variant="awq_w4"),
)  # fmt: skip
"""The 15 rows of T5 at seed 0, in the order they are timed."""

GIB = 2**30
MIN_GPU_BYTES = 22_900_000_000
"""E9's loader keeps 5.8 GiB free next to 15.4 GiB of weights (``ptq.gptq_max_memory``)."""
IDLE_MIB = 100
"""More GPU memory in use than this before a model is loaded: something else is running."""
IDLE_READINGS = 5
GPU_FIELDS: tuple[str, ...] = (
    "index", "name", "uuid", "driver_version", "memory.total", "memory.used",
    "utilization.gpu", "temperature.gpu", "power.draw",
)  # fmt: skip
GPU_LOG = "gpu_log.csv"
REPORT = "run_report_RC-T1.md"


class TimingError(ConfigError):
    """The timing cannot start or is not complete; the message says why."""


class GPUBusyError(TimingError):
    """Something else uses the GPU."""


def pick(only: Sequence[str] | None) -> list[TimedModel]:
    """The models named by ``only`` (keys, any case), in the timing order; all 15 without it."""
    if not only:
        return list(MODELS)
    known = {m.key.lower(): m for m in MODELS}
    unknown = [k for k in only if k.lower() not in known]
    if unknown:
        raise TimingError(f"unknown model(s) {unknown}; use {[m.key for m in MODELS]}")
    wanted = {k.lower() for k in only}
    return [m for m in MODELS if m.key.lower() in wanted]


def datasets_of(models: Sequence[TimedModel]) -> list[str]:
    """The shared data and every dataset the models need, each once."""
    return list(dict.fromkeys([SHARED_DATA, *(d for m in models for d in m.datasets)]))


# ------------------------------------------------------------------------------- the GPU


def _smi(query: str) -> str:
    try:
        done = subprocess.run(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=False,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError) as exc:
        raise TimingError(f"nvidia-smi did not answer: {exc}") from exc
    if done.returncode != 0:
        raise TimingError(f"nvidia-smi failed: {(done.stderr or done.stdout).strip()[:300]}")
    return done.stdout


def read_gpus(smi: Callable[[str], str] = _smi) -> list[dict[str, str]]:
    """One reading of every GPU of the machine (:data:`GPU_FIELDS`)."""
    lines = [x for x in smi("--query-gpu=" + ",".join(GPU_FIELDS)).splitlines() if x.strip()]
    gpus = []
    for line in lines:
        values = [v.strip() for v in line.split(",")]
        if len(values) != len(GPU_FIELDS):
            raise TimingError(f"nvidia-smi answered {line!r}: expected {len(GPU_FIELDS)} values")
        gpus.append(dict(zip(GPU_FIELDS, values, strict=True)))
    if not gpus:
        raise TimingError("nvidia-smi lists no GPU")
    return gpus


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:  # "[N/A]" or "[Not Supported]"
        return 0.0


def require_one(gpus: Sequence[Mapping[str, str]], expected: str) -> None:
    """The final timing: exactly one GPU, of the decided type."""
    names = [g["name"] for g in gpus]
    if names != [expected]:
        raise TimingError(f"the final timing needs exactly one {expected}; this machine has "
                          f"{names}. Nothing was timed")  # fmt: skip


def require_idle(
    *,
    readings: int = IDLE_READINGS,
    patience_s: float = 0.0,
    smi: Callable[[str], str] = _smi,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, str]]:
    """Stop if anything else uses a GPU: memory in use, load, or a listed process, in any of
    ``readings`` readings one second apart. Inside a container the process list can be empty
    although another process runs, so the memory and the load decide too. ``patience_s``: how
    long to try again, for the moment after our own run has ended."""
    waited = 0.0
    while True:
        try:
            return _idle_readings(readings, smi, sleep)
        except GPUBusyError:
            if waited >= patience_s:
                raise
            sleep(5.0)
            waited += 5.0


def _idle_readings(
    readings: int, smi: Callable[[str], str], sleep: Callable[[float], None]
) -> list[dict[str, str]]:
    gpus: list[dict[str, str]] = []
    for i in range(readings):
        if i:
            sleep(1.0)
        gpus = read_gpus(smi)
        for g in gpus:
            used, load = _number(g["memory.used"]), _number(g["utilization.gpu"])
            if used > IDLE_MIB or load > 0:
                raise GPUBusyError(f"GPU {g['index']} is not idle: {used:.0f} MiB in use, "
                                   f"{load:.0f} % load. Something else runs on it")  # fmt: skip
    processes = [x for x in smi("--query-compute-apps=pid,used_memory").splitlines() if x.strip()]
    if processes:
        raise GPUBusyError(f"{len(processes)} process(es) use the GPU: {processes}")
    return gpus


def log_gpu(work: Path, model: str, when: str, gpus: Sequence[Mapping[str, str]]) -> None:
    """Add the readings to ``gpu_log.csv`` (the same machine for every run is checked on it)."""
    path = Path(work) / GPU_LOG
    new = not path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["model", "when", "utc", *GPU_FIELDS])
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for g in gpus:
            writer.writerow([model, when, stamp, *(g[f] for f in GPU_FIELDS)])


def check_machine(expected: str, work: Path, *, dry_run: bool = False) -> list[str]:
    """What the machine must have before anything large is downloaded; returns printed lines."""
    lines = []
    gpus = require_idle()
    if not dry_run:
        require_one(gpus, expected)
    lines.append("GPU: " + "; ".join(f"{g['name']}, driver {g['driver_version']}, "
                                     f"{g['memory.used']} MiB in use" for g in gpus))  # fmt: skip
    import torch

    if not torch.cuda.is_available():
        raise TimingError(f"torch {torch.__version__} does not see the GPU (its CUDA build "
                          f"{torch.version.cuda} may be newer than the driver)")  # fmt: skip
    (torch.ones(8, device="cuda", dtype=torch.float16) * 2).sum().item()
    memory = torch.cuda.get_device_properties(0).total_memory
    if not dry_run and memory < MIN_GPU_BYTES:
        raise TimingError(f"the GPU shows {memory / GIB:.1f} GiB; E9 needs "
                          f"{MIN_GPU_BYTES / GIB:.1f} GiB")  # fmt: skip
    lines.append(f"torch {torch.__version__}, CUDA {torch.version.cuda}, {memory / GIB:.1f} GiB")
    from importlib import import_module, metadata

    for name in ("transformers", "peft", "gptqmodel", "bitsandbytes"):
        import_module(name)
        lines.append(f"{name} {metadata.version(name)}: imported")
    Path(work).mkdir(parents=True, exist_ok=True)
    lines.append(f"free disk at {work}: {shutil.disk_usage(work).free / 1e9:.0f} GB")
    return lines


# ---------------------------------------------------------------------------- the inputs


def refuse_polypgen(ref: str, names: Sequence[str]) -> None:
    """No PolypGen file goes to the rented machine: neither its images nor its outcomes."""
    from medcompress.utils.kaggle_dataset import SourceFile, polypgen_kind

    owner_slug = ref.rpartition("/")[2]
    if polypgen_kind(owner_slug, [SourceFile("", n, 0) for n in names]) is not None:
        raise TimingError(f"{ref} holds PolypGen files: it must not go to this machine")


def base_models(config: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(hub id, pinned revision)`` of the teacher and the student (public, no login)."""
    from medcompress.config import load_config
    from medcompress.models.loading import ModelSpec

    specs = [ModelSpec.from_config(load_config(config["components"][k]))
             for k in ("student", "teacher")]  # fmt: skip
    return [(s.source, str(s.resolved_revision)) for s in specs]


def listed_sizes(api: Any, refs: Sequence[str]) -> dict[str, dict[str, int]]:
    """``{dataset: {file: bytes}}``; stops if one is not readable or holds PolypGen files."""
    from medcompress.utils.kaggle_dataset import list_files

    out = {}
    for ref in refs:
        try:
            files = list_files(api, ref)
        except Exception as exc:
            raise TimingError(f"this Kaggle login cannot read {ref}: {type(exc).__name__}: "
                              f"{str(exc).splitlines()[0][:160] if str(exc) else ''}. Its owner "
                              "shares it on the dataset's page") from exc  # fmt: skip
        if not files:
            raise TimingError(f"{ref}: Kaggle lists no files")
        refuse_polypgen(ref, list(files))
        out[ref] = files
    return out


def download_dataset(api: Any, ref: str, input_root: Path, listed: Mapping[str, int]) -> str:
    """Download and unpack one dataset to ``<input_root>/<owner>/<name>`` and check every file
    against the SHA-256 of its manifest. A finished one is kept, a broken one starts again."""
    from medcompress.inputs import bundle_folders
    from medcompress.utils.bundles import MANIFEST_NAME, verify_bundle

    refuse_polypgen(ref, list(listed))
    target = Path(input_root) / ref
    done = (
        Path(input_root) / f".complete-{ref.replace('/', '-')}"
    )  # not inside: it is no file of it
    total = sum(max(v, 0) for v in listed.values())
    if done.is_file():
        return f"{ref}: already there"
    shutil.rmtree(target, ignore_errors=True)  # a broken download of our own
    target.mkdir(parents=True)
    free = shutil.disk_usage(target).free
    if free < 2 * total + 2 * 10**9:  # the archive and the unpacked files, side by side
        raise TimingError(f"{ref}: {total / 1e9:.1f} GB need twice that while unpacking; only "
                          f"{free / 1e9:.1f} GB are free")  # fmt: skip
    started = time.monotonic()
    api.dataset_download_files(ref, path=str(target), unzip=True, quiet=True)
    found = {p.relative_to(target).as_posix(): p.stat().st_size
             for p in target.rglob("*") if p.is_file()}  # fmt: skip
    bundles = bundle_folders(target)
    expected = sum(Path(name).name == MANIFEST_NAME for name in listed)
    if not bundles or len(bundles) != expected:
        raise TimingError(f"{ref}: {len(bundles)} hand-offs here, Kaggle lists {expected}")
    for folder in bundles:
        verify_bundle(folder)
    done.write_text("ok\n", encoding="utf-8")
    seconds = max(time.monotonic() - started, 1e-9)
    return f"{ref}: {len(found)} files, {total / 1e9:.2f} GB, {seconds / 60:.1f} min, verified"


def handoff_paths(datasets: Sequence[str], input_root: Path) -> list[Path]:
    """The hand-offs of these datasets under ``input_root``, found by their manifests. Matches the
    dataset's name as a whole folder of the path, so it also finds Kaggle's own mounts."""
    from medcompress.inputs import find_handoffs

    root = Path(input_root)
    found = [(p, p.relative_to(root).parts) for p in find_handoffs(root)]
    out: list[Path] = []
    for ref in datasets:
        name = ref.rpartition("/")[2]
        mine = [p for p, parts in found if name in parts]
        if not mine:
            raise TimingError(f"{ref} is not under {root}: download or attach it first")
        out += [p for p in mine if p not in out]
    return out


# ------------------------------------------------------------------------------ the runs


def names_for(dry_run: bool) -> tuple[str, str, str]:
    """``(rows file, setup file, metric prefix)`` of stage 07 for this kind of run."""
    if dry_run:
        return "efficiency_dry_run.csv", "efficiency_dry_run_setup.json", "dry_run:"
    return "efficiency_final.csv", "efficiency_final_setup.json", "final:"


def command(model: TimedModel, *, input_root: Path, work: Path, repo: Path,
            dry_run: bool) -> list[str]:  # fmt: skip
    """Stage 07 for one model. Results go to ``<work>/results``, never into the clone, so the
    committed development files (and their ``environment.json``) are not touched; the pruned
    models are checked against the clone's committed ``removal.json``."""
    from medcompress.inputs import find_shared_data

    run = model.run
    args = [sys.executable, str(repo / "scripts/07_benchmark_efficiency.py"),
            "--exp", run.experiment_id, "--seed", str(run.seed)]  # fmt: skip
    if run.variant:
        args += ["--variant", run.variant]
    if run.budget:
        args += ["--budget", run.budget]
    args += ["-o", f"hardware.timing_role={'dry_run' if dry_run else 'final'}",
             "-o", f"evaluation.removal_root={(repo / 'results').as_posix()}",
             "--data-root", str(find_shared_data(input_root))]  # fmt: skip
    for path in handoff_paths(model.datasets, input_root):
        args += ["--from", str(path)]
    return args


def run_environment(work: Path, key: str) -> dict[str, str]:
    """The path roots of a run, all under ``work`` (one results root; the links to the hand-offs
    apart for each model, so two datasets never meet at one path); no Kaggle login in it."""
    login = ("KAGGLE_KEY", "KAGGLE_USERNAME", "KAGGLE_API_TOKEN")
    env = {k: v for k, v in os.environ.items() if k not in login}
    env["MEDCOMPRESS_RESULTS_ROOT"] = str(Path(work) / "results")
    for root in ("output", "checkpoint", "cache"):
        env[f"MEDCOMPRESS_{root.upper()}_ROOT"] = str(Path(work) / "links" / key / root)
    env["MEDCOMPRESS_RECORD_ENVIRONMENT"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # as run_card.py
    return env


def read_rows(path: Path) -> dict[str, float]:
    """``{metric: value}`` of one result file."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return {r["metric"]: float(r["value"]) for r in csv.DictReader(handle)}


def problems_of(model: TimedModel, work: Path, *, expected: str, protocol: Mapping[str, Any],
                dry_run: bool) -> list[str]:  # fmt: skip
    """The card's pass criteria for one model (section 5); an empty list is a pass."""
    from medcompress.evaluation.efficiency import QUANTIZED_ARMS

    rows_file, setup_file, prefix = names_for(dry_run)
    folder = model.run.run_dir(Path(work) / "results")
    if not (folder / rows_file).is_file() or not (folder / setup_file).is_file():
        return ["not timed"]
    rows = read_rows(folder / rows_file)
    setup = json.loads((folder / setup_file).read_text(encoding="utf-8"))
    problems = []
    if not dry_run:
        names = [g["name"] for g in setup["hardware"]["gpus"]]
        if names != [expected]:
            problems.append(f"GPU {names}, not one {expected}")
    if {k: setup["protocol"].get(k) for k in protocol} != dict(protocol):
        problems.append(f"protocol {setup['protocol']}, not {dict(protocol)}")
    if not rows.get(f"{prefix}peak_memory_bytes", 0) > 0:
        problems.append("no peak memory")
    for metric in ("cold_latency_s", "warm_latency_s", "throughput_samples_per_s"):
        if not rows.get(prefix + metric, 0) > 0:
            problems.append(f"no {metric}")
    if model.run.experiment_id in QUANTIZED_ARMS:
        kernels = rows.get(f"{prefix}low_precision_kernels_ok")
        if kernels != 1.0:
            problems.append(f"low-precision kernel check: {kernels} (must be 1)")
    return problems


def same_machine(work: Path) -> list[str]:
    """Problems with "the same machine for every run", from ``gpu_log.csv``."""
    path = Path(work) / GPU_LOG
    if not path.is_file():
        return [f"no {GPU_LOG}"]
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = []
    for column in ("uuid", "driver_version"):
        values = sorted({r[column] for r in rows})
        if len(values) != 1:
            out.append(f"{len(values)} different values of {column}: {values}")
    return out


def run_models(
    models: Sequence[TimedModel], *, config: Mapping[str, Any], input_root: Path, work: Path,
    repo: Path, dry_run: bool,
    call: Callable[[list[str], Mapping[str, str], Path], int] | None = None,
    idle: Callable[..., list[dict[str, str]]] = require_idle,
) -> list[str]:  # fmt: skip
    """Time each model in its own process, one after another; returns the summary lines.

    A model that already passes is skipped, so the same command continues after a stop. A model
    that fails does not stop the others. The GPU must be idle before and after each run."""
    call = call or _call
    expected, protocol = expected_run(config, dry_run)
    lines = []
    for model in models:
        check = {"expected": expected, "protocol": protocol, "dry_run": dry_run}
        if not problems_of(model, work, **check):  # type: ignore[arg-type]
            lines.append(f"{model.key}: already timed")
            print(lines[-1], flush=True)
            continue
        gpus = idle()
        env = run_environment(work, model.key)
        if not dry_run:
            require_one(gpus, expected)
        elif model.teacher and len(gpus) < 2 and _number(gpus[0]["memory.total"]) < 20_000:
            lines.append(f"{model.key}: skipped (the 7B needs Kaggle's T4 x2)")
            print(lines[-1], flush=True)
            continue
        elif not model.teacher:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        log_gpu(work, model.key, "before", gpus)
        args = command(model, input_root=input_root, work=work, repo=repo, dry_run=dry_run)
        started = time.monotonic()
        code = call(args, env, Path(work) / "logs" / f"{model.key}.txt")
        minutes = (time.monotonic() - started) / 60
        try:
            log_gpu(work, model.key, "after", idle(patience_s=60.0))
        except GPUBusyError as exc:  # its numbers are not trusted: timed again next time
            (model.run.run_dir(Path(work) / "results") / names_for(dry_run)[0]).unlink(
                missing_ok=True
            )
            raise GPUBusyError(f"after {model.key}: {exc}. {model.key} is not kept") from exc
        problems = problems_of(model, work, **check)  # type: ignore[arg-type]
        if code != 0:
            problems = [f"exit code {code} (logs/{model.key}.txt)", *problems]
        lines.append(f"{model.key}: {'PASS' if not problems else 'FAIL: ' + '; '.join(problems)} "
                     f"({minutes:.1f} min)")  # fmt: skip
        print(lines[-1], flush=True)
    with (Path(work) / "summary.txt").open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return lines


def _call(args: list[str], env: Mapping[str, str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        return subprocess.run(args, env=dict(env), stdout=handle, stderr=subprocess.STDOUT,
                              check=False).returncode  # fmt: skip


def expected_run(config: Mapping[str, Any], dry_run: bool) -> tuple[str, dict[str, Any]]:
    """The decided GPU's name and the protocol every setup file must show."""
    from medcompress.evaluation.efficiency import EfficiencyProtocol, timing_target

    hardware = {**(config.get("hardware") or {}), "timing_role": "dry_run" if dry_run else "final"}
    _target, measurement = timing_target({**config, "hardware": hardware})
    return str(hardware.get("final_timing")), EfficiencyProtocol.from_config(measurement).to_dict()


# --------------------------------------------------------------------- the check and the zip


def verify(work: Path, config: Mapping[str, Any], *, dry_run: bool = False,
           models: Sequence[TimedModel] = MODELS) -> tuple[bool, list[str]]:  # fmt: skip
    """The card's pass criteria for every model; ``(all pass, one line each)``."""
    expected, protocol = expected_run(config, dry_run)
    lines, ok = [], True
    for model in models:
        problems = problems_of(model, work, expected=expected, protocol=protocol, dry_run=dry_run)
        ok = ok and not problems
        lines.append(f"{model.key}: {'PASS' if not problems else 'FAIL: ' + '; '.join(problems)}")
    machine = [] if dry_run else same_machine(work)
    ok = ok and not machine
    if not dry_run:
        lines.append("same machine: " + ("PASS" if not machine else "FAIL: " + "; ".join(machine)))
    lines.append(f"{'ALL PASS' if ok else 'NOT COMPLETE'} ({len(models)} models)")
    return ok, lines


def pack(work: Path, config: Mapping[str, Any], *, commit: str | None, dry_run: bool = False,
         models: Sequence[TimedModel] = MODELS) -> tuple[bool, Path]:  # fmt: skip
    """The zip to send: each model's two result files and its environment (as
    ``environment_final.json``, never over the development record), the GPU log, the logs and a
    run report. Incomplete runs are packed too, under a name that says so."""
    work = Path(work)
    ok, lines = verify(work, config, dry_run=dry_run, models=models)
    kind = "dry_run" if dry_run else "results"
    target = work / f"{kind}_RC-T1{'' if ok else '_INCOMPLETE'}.zip"
    for old in work.glob(f"{kind}_RC-T1*.zip"):
        old.unlink()
    summary = work / "summary.txt"
    report = ["# Run report: RC-T1" + (" (dry run: no result)" if dry_run else ""), "",
              f"- Commit: {commit}", f"- Packed (UTC): {time.strftime('%Y-%m-%d %H:%M')}", "",
              "## Pass criteria", "", *(f"- {x}" for x in lines), "", "## Wall times", "",
              *(f"- {x}" for x in (summary.read_text(encoding="utf-8").splitlines()
                                   if summary.is_file() else []))]  # fmt: skip
    rows_file, setup_file, _ = names_for(dry_run)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"docs/runs/reports/{REPORT}", "\n".join(report) + "\n")
        for model in models:
            folder = model.run.run_dir(work / "results")
            inside = model.run.run_dir("results").as_posix()
            for name, saved in ((rows_file, rows_file), (setup_file, setup_file),
                                ("environment.json", "environment_final.json")):  # fmt: skip
                if (folder / name).is_file():
                    archive.write(folder / name, f"{inside}/{saved}")
        for path in [work / GPU_LOG, *sorted((work / "logs").glob("*.txt"))]:
            if path.is_file():
                archive.write(path, f"logs/{path.name}")
    return ok, target
