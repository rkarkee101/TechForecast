from __future__ import annotations

import argparse
import sys
from pathlib import Path

from techforecast.pipeline.prerun import prerun_main
from techforecast.pipeline.run import run_main
from techforecast.pipeline.postrun import postrun_main


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="techforecast",
        description="Technology forecasting toolkit (prerun/run/postrun).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("prerun", help="Fit models from basic inputs and write artifacts.")
    p_pre.add_argument("--tech", required=True, help="Technology key (e.g., pv_utility, battery_ev, electrolyzer_ammonia, ccs_cement, ai_inference, quantum_ft, hts_magnet).")
    p_pre.add_argument("--input_dir", required=True, type=Path, help="Directory with basic input CSVs.")
    p_pre.add_argument("--out_dir", required=True, type=Path, help="Artifacts output directory.")
    p_pre.add_argument(
        "--analogue_library",
        type=Path,
        default=None,
        help="Optional path to an analogue library CSV used to learn hierarchical coefficient priors. If omitted, prerun will look for input_dir/analogue_library.csv then the packaged analogues/analogue_library.csv.",
    )

    p_run = sub.add_parser("run", help="Run Monte Carlo simulation from prerun artifacts.")
    p_run.add_argument("--tech", required=True)
    # Support both --artifacts_dir (preferred) and legacy --artifacts
    p_run.add_argument("--artifacts_dir", "--artifacts", dest="artifacts_dir", required=True, type=Path, help="Artifacts directory from prerun.")
    p_run.add_argument("--out_dir", required=True, type=Path, help="Results output directory.")
    p_run.add_argument("--n_samples", type=int, default=3000, help="Monte Carlo samples.")
    p_run.add_argument("--seed", type=int, default=123, help="Random seed.")

    p_post = sub.add_parser("postrun", help="Generate plots and PDF report from run results.")
    p_post.add_argument("--tech", required=True)
    # Support both --results_dir (preferred) and legacy --results
    p_post.add_argument("--results_dir", "--results", dest="results_dir", required=True, type=Path, help="Results directory from run.")
    p_post.add_argument("--out_dir", required=True, type=Path, help="Report output directory.")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "prerun":
        prerun_main(tech=args.tech, input_dir=args.input_dir, out_dir=args.out_dir, analogue_library=args.analogue_library)
        return 0
    if args.cmd == "run":
        run_main(tech=args.tech, artifacts_dir=args.artifacts_dir, out_dir=args.out_dir, n_samples=args.n_samples, seed=args.seed)
        return 0
    if args.cmd == "postrun":
        postrun_main(tech=args.tech, results_dir=args.results_dir, out_dir=args.out_dir)
        return 0

    raise RuntimeError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
