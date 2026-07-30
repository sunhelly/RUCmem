"""CLI entry: python -m rucmem.cli <command>."""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="rucmem")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("initdb")
    sub.add_parser("ingest")
    p = sub.add_parser("embed")
    p.add_argument("--kind", choices=["messages", "chunks", "all"], default="all")
    sub.add_parser("stats")

    p = sub.add_parser("run")
    p.add_argument("--run-id", default="rucmem-v1")
    p.add_argument("--limit", type=int)
    p.add_argument("--qtypes", nargs="*")

    p = sub.add_parser("judge")
    p.add_argument("--run-id", default="rucmem-v1")

    p = sub.add_parser("report")
    p.add_argument("--run-id", default="rucmem-v1")

    p = sub.add_parser("memlayer")
    p.add_argument("--limit-sessions", type=int)
    p.add_argument("--questions-per-type", type=int)

    args = ap.parse_args()

    if args.cmd == "initdb":
        from .db import init_schema
        init_schema()
    elif args.cmd == "ingest":
        from .ingest import ingest
        ingest()
    elif args.cmd == "embed":
        from .ingest import embed_missing
        kinds = ["messages", "chunks"] if args.kind == "all" else [args.kind]
        for k in kinds:
            embed_missing(k)
    elif args.cmd == "stats":
        from .ingest import stats
        stats()
    elif args.cmd == "run":
        from .runner import run_reader
        run_reader(args.run_id, args.limit, set(args.qtypes) if args.qtypes else None)
    elif args.cmd == "judge":
        from .runner import run_judge
        run_judge(args.run_id)
    elif args.cmd == "report":
        from .runner import report
        report(args.run_id)
    elif args.cmd == "memlayer":
        from .memlayer import extract_all
        extract_all(args.limit_sessions, args.questions_per_type)


if __name__ == "__main__":
    main()
