#!/usr/bin/env python
"""Rebuild one B2 pruning arm's model before recovery from E2 seed 0 and its committed
removal.json, and check it against the committed parameter count and removed parameters per
layer (the FBR follow-up's rebuild check, decision file section 15.3; E6, E5R and E7U).

Runs on the CPU when no GPU is visible (``CUDA_VISIBLE_DEVICES=``): the model loads in fp16 into
host memory (about 7.6 GB for the 3B), so a CPU notebook works. Prints the check and exits 0, or
stops with the difference. Writes nothing.

    CUDA_VISIBLE_DEVICES= python scripts/fbr_rebuild_check.py --exp E6 --budget B2 --seed 0 \
        --data-root "$DATA" --from .../E2_seed0_adapter
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medcompress.cli import (  # noqa: E402
    build_parser,
    main_guard,
    parse_stage_args,
    resolve_config,
    run_stage,
)
from medcompress.compression.fbr_followup import rebuild_check  # noqa: E402

SCRIPT = "scripts/05_prune_and_recover.py"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser(__doc__.splitlines()[0])
    args, run = parse_stage_args(parser, argv, script=SCRIPT, default_exp=None)
    config = resolve_config(args)
    return run_stage("fbr_rebuild_check", rebuild_check, config=config, arm=run)


if __name__ == "__main__":
    main_guard(main)
