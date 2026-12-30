from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

import requests

from .contract import MODELS, PEAK_HEIGHT, PEAK_WEEK, Contract, reference_saturday
from .data import refresh, latest_snapshot
from .pipeline import latest_run, preview_seasonal, print_notices, run_forecasts, verify_run
from .publish import archive_run, prepare_publication, publish_report, repository
from .report import build_report
from .submit import register, submit
from .util import project_root


def main():
    parser = argparse.ArgumentParser(description="MIGHTE weekly forecasts: forecast → submit")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("refresh", help="Download complete current hub/CDC histories, including revisions")
    for command in ["forecast", "preview"]:
        p = sub.add_parser(command, help="Generate the submission models" if command == "forecast"
                           else "Non-submittable rehearsal, including pre-season dates")
        p.add_argument("--reference-date", default=None)
        p.add_argument("--no-open", action="store_true")
        if command == "forecast":
            p.add_argument("--ignore-window", action="store_true", help="Override the production date window for this command")
        if command == "preview":
            p.add_argument("--quick", action="store_true", help="Two bags and fewer rounds; never submittable")
            p.add_argument("--snapshot", type=Path, help="Reuse a local data snapshot for this preview only")
            p.add_argument("--reuse-run", type=Path, help="Reuse a frozen run and fit only a seasonal component")
            p.add_argument("--peak-timing", action="store_true", help="With --reuse-run, preview peak timing instead of peak height")
    p = sub.add_parser("resume", help="Continue an interrupted run using its original immutable inputs")
    p.add_argument("run", type=Path)
    p.add_argument("--no-open", action="store_true")
    p.add_argument("--ignore-window", action="store_true", help="Override the production date window for this command")
    for command in ["review", "validate", "submit", "publish"]:
        p = sub.add_parser(command)
        p.add_argument("--run", type=Path, default=None)
        if command != "submit":
            p.add_argument("--preview", action="store_true")
        if command == "review":
            p.add_argument("--refresh", action="store_true", help="Refresh revised truth before recalculating accuracy")
            p.add_argument("--no-open", action="store_true")
            p.add_argument("--offline", action="store_true", help="Skip fetching public benchmark forecasts")
            p.add_argument("--include-pr", type=int, action="append", default=[], metavar="NUMBER",
                           help="Include an open hub PR in a local-only comparison (repeatable)")
        if command == "submit":
            p.add_argument("--yes", action="store_true", help=argparse.SUPPRESS)
            p.add_argument("--ignore-window", action="store_true", help="Override submission date checks for this command")
        if command == "publish":
            p.add_argument("--yes", action="store_true", help="Confirm publishing this reviewed dashboard and its forecast files to GitHub")
    p = sub.add_parser("register", help="Review and confirm the metadata-only registration/update PR")
    p.add_argument("--yes", action="store_true", help="Confirm that the metadata and PR text were reviewed")
    sub.add_parser("check", help="Check local metadata, environment and fixed model settings")
    args = parser.parse_args()
    if args.command == "preview" and args.reuse_run and (args.quick or args.snapshot or args.reference_date):
        parser.error("--reuse-run cannot be combined with --quick, --snapshot or --reference-date")
    if args.command == "preview" and args.peak_timing and not args.reuse_run:
        parser.error("--peak-timing requires --reuse-run")
    if args.command == "review" and args.include_pr:
        if args.offline or any(number <= 0 for number in args.include_pr):
            parser.error("--include-pr requires positive PR numbers and an online review")
    root = project_root()
    try:
        if args.command == "refresh":
            refresh(root)
            return
        if args.command == "check":
            Contract(root / "hub-contract").validate_metadata(root / "model-metadata")
            from .pipeline import environment
            print(json.dumps(environment(), indent=2))
            print("Metadata and standalone imports OK")
            return
        if args.command == "register":
            Contract(root / "hub-contract").validate_metadata(root / "model-metadata")
            print((root / "docs/REGISTRATION_PR.md").read_text())
            print("Files: " + ", ".join(f"model-metadata/{model}.yml" for model in MODELS))
            if not args.yes and input("Type register to open the CDC metadata pull request: ").strip() != "register":
                print("Registration cancelled.")
                return
            print(register(root))
            return
        if args.command in {"forecast", "preview", "resume"}:
            if getattr(args, "reuse_run", None):
                run = preview_seasonal(root, args.reuse_run, target=PEAK_WEEK if args.peak_timing else PEAK_HEIGHT)
            else:
                run = run_forecasts(root, getattr(args, "reference_date", None)
                                or (None if args.command == "preview" else reference_saturday()),
                                preview=args.command == "preview", quick=getattr(args, "quick", False),
                                resume=args.run if args.command == "resume" else None,
                                snapshot=getattr(args, "snapshot", None),
                                ignore_window=getattr(args, "ignore_window", False))
            path = build_report(root, run)
        elif args.command == "review":
            if args.refresh:
                refresh(root)
            run = args.run or latest_run(root, preview=args.preview)
            path = build_report(root, run, online=not args.offline, include_prs=args.include_pr)
        elif args.command == "validate":
            run = args.run or latest_run(root, preview=args.preview)
            manifest = verify_run(root, run)
            print(json.dumps(manifest["validation"], indent=2))
            return
        elif args.command == "publish":
            run = args.run or latest_run(root, preview=args.preview)
            html, metadata = prepare_publication(root, run, preview=args.preview)
            repo = repository(root)
            print(f"Publish the reviewed {'PREVIEW' if metadata['preview'] else 'forecast'} dashboard and forecast "
                  f"files for {metadata['reference_date']} to {repo}?\nRun: {run}")
            if not args.yes and input("Type publish to update the public dashboard: ").strip() != "publish":
                print("Publication cancelled.")
                return
            receipt = publish_report(root, repo, html, metadata)
            print(f"Publication requested: {receipt['url']}\nDeployment status: {receipt['workflow_url']}")
            print(f"Forecast files: {archive_run(root, repo, metadata)}")
            return
        else:
            run = args.run or latest_run(root)
            override = {"ignore_window": True} if args.ignore_window else {}
            manifest = verify_run(root, run, for_submission=True, **override)
            models = manifest.get("models", list(MODELS))
            print(f"Submitting {', '.join(models)} for {manifest['reference_date']}\nRun: {run}")
            print_notices(manifest.get("notices", []))
            print(submit(root, run, **override))
            return
        print(f"Review: {path}")
        if not args.no_open:
            webbrowser.open(path.resolve().as_uri())
    except KeyboardInterrupt:
        if args.command not in {"forecast", "preview", "resume"}:
            raise
        print("\nMIGHTE interrupted.", file=sys.stderr)
        sys.exit(130)
    except (ValueError, RuntimeError, FileNotFoundError, requests.RequestException) as exc:
        print(f"MIGHTE: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
