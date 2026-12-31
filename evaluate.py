"""Summarize recorded episodes, or re-run selected episodes in LIBERO-Pro."""

import argparse
import csv
import hashlib
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_episode(row):
    sys.path.insert(0, str(ROOT / "controller"))
    import adapter
    import bridge
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    adapter.INIT = int(row["init"])
    adapter.SEED = int(row["seed"])
    random.seed(adapter.SEED)
    np.random.seed(adapter.SEED)
    task = int(row["task"])
    (spec,) = [
        r
        for r in adapter.tasks
        if r["case_id"] == row["case"]
        and adapter.ids[r["suite"], r["base_task_id"]] == task
    ]
    env = adapter.Wrap(spec)
    try:
        digest = hashlib.sha256()
        step = env.step

        def send(action):
            digest.update(np.asarray(action, np.float32).tobytes())
            return step(action)

        env.step = send
        result = bridge.play(env, env.obs(), env.raw["language_instruction"])
        assert result["pred"] == task and result["steps"] <= spec["max_steps"]
        print(
            "success",
            result["success"],
            "steps",
            result["steps"],
            "action hash matches",
            digest.hexdigest() == row["act"],
        )
        return int(result["success"])
    finally:
        env.a.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Start simulator")
    parser.add_argument("--task", help="Internal task number, e.g. 35")
    parser.add_argument("--case", help="Perturbation, e.g. S06")
    parser.add_argument("--seed", help="One of the 12 recorded seeds")
    args = vars(parser.parse_args())
    with open(ROOT / "results/episodes.csv") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if all(args[k] in (None, r[k]) for k in ("task", "case", "seed"))
        ]
    if not rows:
        parser.error("No matching episode")
    assert len({(r["task"], r["case"], r["seed"]) for r in rows}) == len(rows)
    counts = Counter()
    for row in rows:
        counts[row["task"]] += run_episode(row) if args["run"] else int(row["success"])
    for task in sorted(counts, key=int):
        print("Task", task, counts[task], "/", sum(r["task"] == task for r in rows))
    total = sum(counts.values())
    print(
        "Simulated" if args["run"] else "Recorded",
        total,
        "/",
        len(rows),
        f"({total / len(rows):.2%})",
    )


if __name__ == "__main__":
    main()
