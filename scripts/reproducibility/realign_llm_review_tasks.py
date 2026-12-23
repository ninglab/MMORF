#!/usr/bin/env python3
"""Materialize correctly keyed copies of LLM route-review cache entries.

The LLM exports were realigned to current benchmark task IDs after their
reviews had been computed.  Route-derived metrics can be safely reused only
when the stored reaction list is identical; this utility verifies that before
copying each review to its current ``task<id>_<route_hash>.json`` cache key.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def digest(reactions: list[str]) -> str:
    payload = json.dumps(reactions, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    reviews_dir = args.results_dir / "route_reviews"
    by_hash: dict[str, list[tuple[Path, dict]]] = {}
    for path in reviews_dir.glob("task*_*.json"):
        review = json.loads(path.read_text())
        by_hash.setdefault(review["route_hash"], []).append((path, review))

    added: list[str] = []
    for source in sorted((args.results_dir / "LLM").glob("*.jsonl")):
        for line in source.read_text().splitlines():
            row = json.loads(line)
            reactions = row.get("reactions")
            if not reactions:
                continue
            task_id = int(row["task_id"])
            route_hash = digest(reactions)
            output = reviews_dir / f"task{task_id}_{route_hash}.json"
            if output.exists():
                existing = json.loads(output.read_text())
                if existing["reactions"] != reactions or existing["product"] != row["product"]:
                    raise RuntimeError(f"conflicting existing review: {output}")
                continue
            matches = [(path, review) for path, review in by_hash.get(route_hash, [])
                       if review.get("reactions") == reactions and review.get("product") == row["product"]]
            if len(matches) != 1:
                raise RuntimeError(f"expected exactly one verified review for task {task_id}, route {route_hash}; found {len(matches)}")
            old_path, review = matches[0]
            copied = dict(review)
            copied.update({"task_id": task_id, "product": row["product"],
                           "reactions": reactions, "route_hash": route_hash})
            sources = list(copied.get("source_files", []))
            label = str(source.relative_to(args.results_dir)) + " (realigned task ID)"
            if label not in sources:
                sources.append(label)
            copied["source_files"] = sources
            added.append(f"{old_path.name} -> {output.name}")
            if not args.dry_run:
                output.write_text(json.dumps(copied, indent=2, default=str) + "\n")
                by_hash.setdefault(route_hash, []).append((output, copied))
    print(json.dumps({"mode": "dry-run" if args.dry_run else "written", "added": added,
                      "count": len(added)}, indent=2))


if __name__ == "__main__":
    main()
