from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import DistillConfig, distill_history

EXAMPLE = r"""
Examples:
  bash-history-distiller \
    ~/.bash_history \
    '/Volumes/Backup/*/Macintosh HD - Data/Users/$USER/.bash_history' \
    --output-history ./distilled.bash_history \
    --output-report ./distilled_audit.md \
    --output-report-json ./distilled_audit.json
""".strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bash-history-distiller",
        description="Merge and heuristically distill bash history files into a bash-readable output history plus audit report.",
        epilog=EXAMPLE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("inputs", nargs="+", help="Input files, directories, or glob patterns")
    parser.add_argument(
        "--output-history", required=True, type=Path, help="Path to the distilled bash history file"
    )
    parser.add_argument(
        "--output-report", required=True, type=Path, help="Path to the Markdown audit report"
    )
    parser.add_argument("--output-report-json", type=Path, help="Optional JSON audit report")
    parser.add_argument(
        "--keep-recent-per-template",
        type=int,
        default=3,
        help="How many recent commands to keep from an overrepresented similarity template",
    )
    parser.add_argument(
        "--similarity-group-min-count",
        type=int,
        default=6,
        help="Only cap similarity templates seen at least this many times",
    )
    parser.add_argument(
        "--trivial-short-command-max-len",
        type=int,
        default=16,
        help="Maximum length for trivial short command filtering",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run analysis without writing files")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = DistillConfig(
        inputs=args.inputs,
        output_history=args.output_history,
        output_report_md=args.output_report,
        output_report_json=args.output_report_json,
        keep_recent_per_template=args.keep_recent_per_template,
        similarity_group_min_count=args.similarity_group_min_count,
        trivial_short_command_max_len=args.trivial_short_command_max_len,
        dry_run=args.dry_run,
    )

    try:
        result = distill_history(config)
    except Exception as exc:  # pragma: no cover - CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 2

    summary = result.report["summary"]
    print(
        "distillation complete: "
        f"{summary['parsed_entries']} parsed, "
        f"{summary['kept_entries']} kept, "
        f"{summary['dropped_entries']} dropped",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
