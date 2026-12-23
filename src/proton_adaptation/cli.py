"""Command-line interface for proton-adaptation-benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import analyze_and_export
from .config import DEFAULT_CONFIG_PATH, load_config
from .physics import run_full_study, run_smoke


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="proton-adapt",
        description="Reproducible fixed-budget proton plan adaptation benchmark.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_smoke = sub.add_parser("smoke", help="Run reference + single extreme perturbation check.")
    p_smoke.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)

    p_run = sub.add_parser("run", help="Run full 12-scenario matrix, control, sensitivity, and exports.")
    p_run.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p_run.add_argument("--raw-out", type=Path, default=Path(".cache/study_raw.json"))
    p_run.add_argument("--slices-out", type=Path, default=Path(".cache/slices.npz"))
    p_run.add_argument("--phase", choices=["all", "reference", "cases", "fine", "merge"], default="all")
    p_run.add_argument("--cases", type=str, default=None, help="Comma-separated case IDs for --phase cases.")

    p_ana = sub.add_parser("analyze", help="Recompute policy tables and explorer data from cached raw results.")
    p_ana.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p_ana.add_argument("--raw-in", type=Path, default=Path(".cache/study_raw.json"))
    p_ana.add_argument("--slices-in", type=Path, default=Path(".cache/slices.npz"))

    p_fig = sub.add_parser("figures", help="Rebuild static figures and silent animation from exported results.")
    p_fig.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p_fig.add_argument("--results-dir", type=Path, default=Path("results"))
    p_fig.add_argument("--slices-in", type=Path, default=Path(".cache/slices.npz"))
    p_fig.add_argument("--skip-video", action="store_true", help="Skip MP4/GIF rendering.")

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "smoke":
        out = run_smoke(cfg)
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "run":
        case_filter = [x.strip() for x in args.cases.split(",") if x.strip()] if args.cases else None
        raw = run_full_study(
            cfg,
            output_raw_path=args.raw_out,
            slice_cache_path=args.slices_out,
            phase=args.phase,
            case_filter=case_filter,
        )
        if args.phase in ("all", "merge"):
            summary = analyze_and_export(cfg, raw, slice_cache_path=args.slices_out)
            print(json.dumps({"k3_comparison": summary["k3_comparison"], "checks": summary["checks"], "timing": summary["timing"]}, indent=2))
        return 0

    if args.command == "analyze":
        raw = json.loads(args.raw_in.read_text(encoding="utf-8"))
        summary = analyze_and_export(cfg, raw, slice_cache_path=args.slices_in)
        print(json.dumps({"k3_comparison": summary["k3_comparison"], "checks": summary["checks"]}, indent=2))
        return 0

    if args.command == "figures":
        from .figures import build_all_figures

        outputs = build_all_figures(
            cfg,
            results_dir=args.results_dir,
            slice_cache_path=args.slices_in,
            render_video=not args.skip_video,
        )
        print(json.dumps({k: str(v) for k, v in outputs.items()}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
