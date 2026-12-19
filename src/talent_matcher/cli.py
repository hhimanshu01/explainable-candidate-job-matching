"""Command-line interface.

  python -m talent_matcher.cli generate --n 1000 --out data/candidates.jsonl
  python -m talent_matcher.cli match --candidates data/candidates.jsonl --job examples/job_search_engineer.txt
  python -m talent_matcher.cli evaluate --n 1000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data_gen import generate_population, write_candidates
from .embedder import get_embedder
from .evaluate import format_report, run
from .ranker import match
from .retrieval import Candidate, HybridIndex


def _load_candidates(path: Path) -> list[Candidate]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [Candidate.from_text(r["id"], r["name"], r["text"], r.get("group")) for r in rows]


def cmd_generate(args) -> None:
    population = generate_population(args.n, args.seed)
    write_candidates(population, Path(args.out))
    print(f"wrote {len(population)} synthetic candidates to {args.out}")


def cmd_match(args) -> None:
    candidates = _load_candidates(Path(args.candidates))
    index = HybridIndex(candidates, get_embedder(args.embedder, args.seed))
    job, matches = match(Path(args.job).read_text(encoding="utf-8"), index,
                         top_n=args.top_n, top_k=args.top)
    print(f"Job: {job.title}  |  required={sorted(job.required)}  "
          f"preferred={sorted(job.preferred)}  min_years={job.min_years:g}\n")
    for rank, m in enumerate(matches, 1):
        print(f"{rank:2d}. {m.name} ({m.candidate_id})  score={m.score:.3f}")
        if args.explain:
            for feat, value in m.features.items():
                print(f"      {feat:20s} value={value:.2f}  contribution={m.contributions[feat]:.3f}")
            print(f"      matched required: {m.matched_required or '-'}")
            print(f"      missing required: {m.missing_required or '-'}")
            for sentence in m.evidence:
                print(f"      evidence: \"{sentence}\"")
            print()


def cmd_evaluate(args) -> None:
    result = run(n=args.n, jobs_per_family=args.jobs_per_family, seed=args.seed,
                 embedder=get_embedder(args.embedder, args.seed))
    print(format_report(result))


def cmd_serve(args) -> None:
    from .web import make_server

    server = make_server(Path(args.candidates), args.host, args.port, args.embedder, args.seed)
    print(f"Open http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="talent-matcher")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="create synthetic candidates")
    g.add_argument("--n", type=int, default=1000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", default="data/candidates.jsonl")
    g.set_defaults(func=cmd_generate)

    m = sub.add_parser("match", help="rank candidates for a job posting")
    m.add_argument("--candidates", required=True)
    m.add_argument("--job", required=True, help="text file with the job posting")
    m.add_argument("--top", type=int, default=10)
    m.add_argument("--top-n", type=int, default=100, help="size of the retrieval pool")
    m.add_argument("--embedder", default="lsa", help="'lsa' or 'st:<model name>'")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--explain", action="store_true")
    m.set_defaults(func=cmd_match)

    e = sub.add_parser("evaluate", help="offline metrics and fairness audit")
    e.add_argument("--n", type=int, default=1000)
    e.add_argument("--jobs-per-family", type=int, default=10)
    e.add_argument("--seed", type=int, default=7)
    e.add_argument("--embedder", default="lsa")
    e.set_defaults(func=cmd_evaluate)

    w = sub.add_parser("serve", help="start the web UI")
    w.add_argument("--candidates", default="data/candidates.jsonl")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--embedder", default="lsa")
    w.add_argument("--seed", type=int, default=0)
    w.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
