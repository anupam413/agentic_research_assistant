"""Rescore the unanswerable questions of eval runs made before NOT_FOUND_RE was broadened (2026-12-22).

Whether an answer to an unanswerable question declines is decided by a pattern (`ara.evals.metrics.NOT_FOUND_RE`),
not by the judge, so it can be recomputed from the saved answers without running the agent or the judge again.
Only `unanswerable_ok` and `correct` of those records change; each variant's summary is then recomputed from its
records with the harness's own `aggregate()`, the change is recorded in summary.json, and the report re-rendered.
A run whose summary does not match its records is left alone.

    python scripts/rescore_unanswerable.py runs/<id>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ara.evals.harness import aggregate
from ara.evals.metrics import NOT_FOUND_RE
from ara.evals.report import write_report


def rescore(run_dir: Path) -> list[str]:
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    changed: list[str] = []
    for variant in s["variants"]:
        path = run_dir / variant / "records.jsonl"
        records = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        stored, before = s["variants"][variant], aggregate(records)
        if any(stored.get(k) != v for k, v in before.items()):
            raise SystemExit(f"{variant}: summary.json does not match its records, so this run is left alone")
        extra = {k: v for k, v in stored.items() if k not in before}  # added by run_eval, e.g. judge_mode
        for r in records:
            if r.get("unanswerable_ok") is None:  # answerable, or the question failed before it was scored
                continue
            ok = bool(NOT_FOUND_RE.search(r["answer"]))
            if ok != r["unanswerable_ok"]:
                changed.append(f"{variant}/{r['id']}: {'declined' if ok else 'not declined'}")
            r["unanswerable_ok"] = r["correct"] = ok
        with path.open("w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, default=str) + "\n" for r in records)
        s["variants"][variant] = aggregate(records) | extra
    s["rescored"] = {"date": time.strftime("%Y-%m-%d"), "script": "scripts/rescore_unanswerable.py",
                     "why": "the decline pattern was broadened after the run", "changed": changed}
    (run_dir / "summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_report(run_dir)
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path, help="eval run directories (runs/<id>)")
    for run_dir in ap.parse_args().runs:
        changed = rescore(run_dir)
        print(f"{run_dir.name}: {len(changed)} answers rescored" + "".join(f"\n  {c}" for c in changed))


if __name__ == "__main__":
    main()
