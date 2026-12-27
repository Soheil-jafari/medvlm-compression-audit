#!/usr/bin/env python
"""Run one run card unattended (Kaggle "Save & Run All"): check, run, hand off, report.

Steps: refuse a card that is not `ready` (docs/runs/); check the library versions (torchao,
optimum and the pins of requirements/) and the GPUs; verify the shared data (--data-root) and
the hand-offs (--from) and check that everything the card reads is there; run the card's
steps (src/medcompress/cards.py); write the hand-offs for other accounts under
<out>/handoff/; copy the results files to commit to <out>/results_to_commit/; print the
card's section 6 and save it as <out>/run_report_<label>.md (label: card, seed, variant and
budget, e.g. RC-E5_seed0_magnitude_B1). With --save-dataset <slug>, a run that ended ok saves
<out>/handoff/ as that private Kaggle dataset (scripts/save_dataset.py; Kaggle Secrets
KAGGLE_USERNAME and KAGGLE_KEY attached; Internet on); a failed run skips it and the report says
so. At the end it writes <out>/results_<label>.zip: results_to_commit/, the run report and the
card log (<out>/card_log_<label>.txt), the one file to download (2026-11-29).

Without --data-root and --from, the attached inputs are found by their manifests
(src/medcompress/inputs.py): the shared data is the folder of a bundle_manifest.json with
private/ next to it, and every other manifest folder under /kaggle/input is a hand-off. A card
that needs the shared data stops with a clear message when it is not attached.

Examples (Kaggle, from the repository root):
    python scripts/run_card.py --card RC-E2 --seed 1          # inputs found by their manifests
    python scripts/run_card.py --card RC-D1 --kvasir-seg /kaggle/input/<kvasir-seg>
    python scripts/run_card.py --card RC-E5 --seed 2 --dry-run
    python scripts/run_card.py --card RC-E7 --seed 0 --budget B3 --save-dataset e7-b3-seed0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from medcompress.card_runner import (  # noqa: E402
    ENVIRONMENT_FAILED,
    INPUT_CHECK_FAILED,
    Session,
    Tee,
    collect_results,
    export_handoffs,
    missing_needs,
    now_utc,
    report_text,
    run_label,
    run_steps,
    save_handoff_dataset,
    session_env,
    step_command,
    write_report,
    write_results_zip,
)
from medcompress.cards import CardError, build_plan, card_file, card_status  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--card", required=True, help="e.g. RC-E2 (RC-D1-counts: second pass)")
    parser.add_argument("--seed", type=int, default=None, help="cards split by seed: 0, 1 or 2")
    parser.add_argument("--data-root", type=Path, default=None, help="the shared-data dataset")
    parser.add_argument("--from", dest="handoffs", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, default=None, help="default /kaggle/working")
    parser.add_argument("--variant", action="append", default=None, help="only these variants")
    parser.add_argument("--budget", action="append", default=None, help="only these budgets")
    parser.add_argument(
        "--only", action="append", default=None,
        help="RC-G2: only these parts (E5:magnitude, E5:activation, E5:taylor, E6, E7:scores, "
        "E7, E7:check), one session each; RC-E3 and RC-E9: 'benchmark' (the timing pass alone, "
        "from the attached quantized hand-off); RC-X2S: the one model to score (e.g. "
        "E5-magnitude-B2-s0), or 'compare'; RC-PH1: the one post hoc model to score",
    )  # fmt: skip
    parser.add_argument("--kvasir-seg", type=Path, default=None, help="RC-D1: Kvasir-SEG input")
    parser.add_argument("--external-images", type=Path, default=None,
                        help="RC-X1: EndoBench; RC-X2S: PolypGen's root")  # fmt: skip
    parser.add_argument("--external-set", type=Path, default=None,
                        help="RC-X2S: the private frozen set of part A")  # fmt: skip
    parser.add_argument(
        "--embed-dir",
        type=Path,
        default=None,
        help="RC-D1-label, RC-D1 run 4: RC-D1-embed's output",
    )
    parser.add_argument(
        "--labels", type=Path, nargs="+", default=(), help="RC-D1-label: the filled label files"
    )
    parser.add_argument(
        "--topup-dir", type=Path, default=None, help="RC-D1-label: the top-up's output, if any"
    )
    parser.add_argument("--allow-blocked", action="store_true", help="tests only")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    parser.add_argument("--save-dataset", metavar="SLUG", default=None,
                        help="save <out>/handoff as this private Kaggle dataset after a run that "
                             "ended ok")  # fmt: skip
    return parser


def _out_dir(args: argparse.Namespace) -> Path | None:
    if args.out is not None:
        return args.out.resolve()
    return Path("/kaggle/working") if Path("/kaggle/working").is_dir() else None


def _environment(session: Session) -> list[str]:
    from medcompress.utils.kaggle import (
        check_gpus,
        check_quantization_imports,
        check_versions,
        gpu_report,
        parse_requirements,
    )

    plan = session.plan
    requirements = REPO / "requirements" / ("train.txt" if plan.gpus else "base.txt")
    problems, session.environment = check_versions(
        parse_requirements(requirements), quantization=plan.quantization
    )
    session.environment.insert(0, f"python {sys.version.split()[0]}")
    if plan.quantization and not problems:  # before hours of work, not after them (E4)
        problems += check_quantization_imports()
    if any("export" in step.argv for step in plan.steps):  # it downloads with `datasets`
        from medcompress.utils.kaggle import installed_version

        if installed_version("datasets") is None:
            problems.append("datasets is not installed (pip install datasets)")
    if plan.gpus:
        visible, session.gpus = gpu_report()
        problems += check_gpus(plan.gpus, visible)
    return problems


def _finish(session: Session, code: int) -> int:
    if code != 0 and session.failure is None and not session.steps:
        session.failure = f"stopped before any step (exit code {code})"
    path = write_report(session)
    committed = session.out / "results_to_commit" / "docs" / "runs" / "reports" / path.name
    committed.parent.mkdir(parents=True, exist_ok=True)  # each run's report is its own file
    committed.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    print("\n" + report_text(session))
    print(f"report saved to {path}")
    target = write_results_zip(session, path)  # last: the one file to download (2026-11-29)
    print(f"results zip: {target} (download this file)")
    return code


def _makes_the_data(card: str) -> bool:
    """RC-D1 builds the shared data (only its counts pass reads them)."""
    upper = card.upper()
    return upper.startswith("RC-D1") and upper != "RC-D1-COUNTS"


def find_inputs(args: argparse.Namespace) -> str | None:
    """Fill ``--data-root`` and ``--from`` from the attached manifests when they are not given.

    Returns why the shared data were not found (``None`` when found or given): the caller
    stops only if the card needs them.
    """
    from medcompress.inputs import InputNotFound, classify_bundles, find_shared_data

    if _makes_the_data(args.card):
        return None
    missing = None
    if args.data_root is None:
        try:
            args.data_root = find_shared_data()
            print(f"shared data found by its manifest: {args.data_root}")
        except InputNotFound as exc:
            missing = str(exc)
    if not args.handoffs:
        args.handoffs, notes = classify_bundles()
        for note in notes:
            print(f"note: {note}")
        for path in args.handoffs:
            print(f"hand-off found by its manifest: {path}")
    return missing


def main(argv: list[str] | None = None) -> int:
    tee = Tee()  # the card log (2026-11-29); what is printed before its path is known is kept
    try:
        return _main(argv, tee)
    finally:
        tee.close()


def _main(argv: list[str] | None, tee: Tee) -> int:
    args = build_parser().parse_args(argv)
    if args.save_dataset is not None:  # a bad name stops now, not after hours of running
        from medcompress.utils.kaggle_dataset import DatasetError, check_slug

        try:
            check_slug(args.save_dataset)
        except DatasetError as exc:
            print(exc, file=sys.stderr)
            return 2
    no_data = find_inputs(args)
    out = _out_dir(args)
    try:
        plan = build_plan(
            args.card, args.seed, variants=args.variant, budgets=args.budget,
            out=out or Path("/kaggle/working"), kvasir_seg=args.kvasir_seg,
            data_root=args.data_root, external_images=args.external_images,
            external_set=args.external_set,
            embed_dir=args.embed_dir, labels=args.labels, topup_dir=args.topup_dir,
            only=args.only,
        )  # fmt: skip
        status = card_status(card_file(plan.card, REPO / "docs" / "runs"))
    except CardError as exc:
        print(exc, file=sys.stderr)
        return 2
    allowed = {"ready", "running", "done"} if plan.card == "RC-D1-COUNTS" else {"ready"}
    if status not in allowed and not args.allow_blocked:  # pass 2 follows a finished RC-D1
        print(f"{plan.card} is `{status}`, not `ready`: see its card, section 2", file=sys.stderr)
        return 2
    from medcompress.smoke import passed_cards, smoke_gate

    gate = smoke_gate(plan.card, passed_cards())
    if gate is not None and not (args.allow_blocked or args.dry_run):
        print(gate, file=sys.stderr)
        return 2
    print(f"{plan.card}: {plan.title} ({plan.gpus} GPU(s); card status `{status}`)")
    if no_data is not None and any(step.inputs for step in plan.steps):
        print(f"STOP: {no_data}", file=sys.stderr)
        print(f"Outcome: FAILED: input check failed: {no_data}")
        return INPUT_CHECK_FAILED
    if args.dry_run:
        for step in plan.steps:
            print(f"  {step.label}: {' '.join(step_command(step, args.data_root, args.handoffs))}")
        print("  reads: " + ("; ".join(n.label for n in plan.needs) or "nothing from other runs"))
        print("  hand-offs: " + (", ".join(h.name for h in plan.handoffs) or "none"))
        return 0
    if out is None:
        print("give --out (a folder outside the repository); on Kaggle it is /kaggle/working")
        return 2
    if out.is_relative_to(REPO):
        print(f"--out must be outside the repository: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    label = run_label(plan.tag, args.variant, args.budget)
    tee.open(out / f"card_log_{label}.txt")
    from medcompress.utils.bundles import (
        VERIFIED_ENV,
        BundleError,
        attach_data,
        git_commit,
        verified_token,
    )

    session = Session(plan, out, now_utc(), commit=git_commit(REPO), label=label,
                      log_path=out / f"card_log_{label}.txt")  # fmt: skip
    problems = _environment(session)
    if problems:
        session.unusual += problems
        session.failure = "environment check failed: " + "; ".join(problems)
        print("environment check failed:\n  " + "\n  ".join(problems), file=sys.stderr)
        return _finish(session, ENVIRONMENT_FAILED)
    env = session_env(out, plan.gpus, quantization=plan.quantization)
    os.environ.update(env)  # the path roots of this session, for the checks below
    from medcompress.config import ConfigError, load_config

    config = load_config("base.yaml")
    from medcompress.card_runner import attach_card_handoffs, select_handoffs

    args.handoffs, ignored = select_handoffs(plan, config, args.handoffs)
    for note in ignored:  # an extra hand-off never stops the run
        print(f"ignored: {note}")
        session.unusual.append(f"ignored: {note}")
    tokens = []
    try:
        if args.data_root is not None:
            shared = attach_data(config, args.data_root)
            tokens.append(verified_token(shared))
            session.inputs.append(f"shared data {shared.root} (commit {shared.meta.get('commit')})")
        # each hand-off is checked against the config of every step that reads it, as the
        # steps themselves will check it (2026-12-06); the links go to the session's paths
        for bundle in attach_card_handoffs(plan, config, args.handoffs):
            tokens.append(verified_token(bundle))
            session.inputs.append(f"{bundle.label} {bundle.root}")
    except (BundleError, ConfigError) as exc:
        session.unusual.append(f"input check failed: {exc}")
        session.failure = f"input check failed: {exc}"
        return _finish(session, INPUT_CHECK_FAILED)
    missing = missing_needs(plan, config)
    if missing:
        session.unusual.append("missing inputs (attach with --from): " + "; ".join(missing))
        session.failure = "missing inputs: " + "; ".join(missing)
        return _finish(session, INPUT_CHECK_FAILED)
    env[VERIFIED_ENV] = os.pathsep.join(tokens)
    os.chdir(REPO)
    run_steps(session, config, env, repo=REPO, data_root=args.data_root, handoffs=args.handoffs)
    export_handoffs(session, config)
    from medcompress.card_runner import report_step_handoffs

    report_step_handoffs(session)
    collect_results(session, REPO)
    if args.save_dataset is not None:  # after a run that ended ok only; never fatal
        save_handoff_dataset(session, args.save_dataset, REPO)
    failed = [s for s in session.steps
              if s.status in ("failed", "stopped: setting open", "paused")]  # fmt: skip
    code = 0 if session.ok else next((s.code for s in failed if s.code), 1)
    return _finish(session, code or (0 if session.ok else 1))


if __name__ == "__main__":
    sys.exit(main())
