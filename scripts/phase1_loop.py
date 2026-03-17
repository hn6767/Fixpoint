"""
Phase 1 Discovery as a Banach Fixed-Point Loop
===============================================
The candidate x_n is the full ranked target list.
The metric d(x_n, x_{n-1}) measures how much the ranking changed.
Convergence means the ranking has stabilized — further mining
doesn't change the picture.

Metric components:
  1. new_targets:     number of new target IDs added
  2. removed_targets: number of target IDs removed
  3. score_changes:   sum of |score_new - score_old| across all shared targets
  4. rank_displacement: sum of |rank_new - rank_old| for top 10 targets (Spearman-like)

d = new_targets + removed_targets + score_changes + 0.5 * rank_displacement

This is a proper metric on the space of ranked target lists.
"""

import os
import json
import yaml
import time
from pathlib import Path
from datetime import datetime

TARGETS_DIR = Path(__file__).parent.parent / "targets"
LOGS_DIR = Path(__file__).parent.parent / "logs"
ITERATION_LOG = LOGS_DIR / "phase1_iterations.jsonl"


def load_current_state():
    """Load all YAML targets and return {id: {score, rank, name}}."""
    targets = []
    for f in TARGETS_DIR.glob("*.yaml"):
        with open(f) as fh:
            data = yaml.safe_load(fh)
            if data and "problem" in data:
                p = data["problem"]
                score = p.get("score", {})
                total = sum([
                    score.get("verifier_quality", 0),
                    score.get("gap_size", 0),
                    score.get("num_targets", 0),
                    score.get("novelty", 0),
                    score.get("publication_ease", 0),
                ])
                targets.append({
                    "id": p.get("id", f.stem),
                    "name": p.get("name", ""),
                    "total_score": total,
                    "scores": {
                        "verifier_quality": score.get("verifier_quality", 0),
                        "gap_size": score.get("gap_size", 0),
                        "num_targets": score.get("num_targets", 0),
                        "novelty": score.get("novelty", 0),
                        "publication_ease": score.get("publication_ease", 0),
                    },
                    "file": f.name,
                })

    # Sort by score descending, then by name for stability
    targets.sort(key=lambda t: (-t["total_score"], t["name"]))

    # Assign ranks
    state = {}
    for rank, t in enumerate(targets, 1):
        state[t["id"]] = {
            "rank": rank,
            "total_score": t["total_score"],
            "scores": t["scores"],
            "name": t["name"],
        }
    return state


def compute_distance(prev_state, curr_state):
    """
    d(x_prev, x_curr) — metric on the space of ranked target lists.

    Components:
      1. new_targets: count of IDs in curr but not prev
      2. removed_targets: count of IDs in prev but not curr
      3. score_changes: sum of absolute score differences for shared IDs
      4. rank_displacement: sum of |rank change| for targets in top 10 of either list
    """
    prev_ids = set(prev_state.keys())
    curr_ids = set(curr_state.keys())

    new_targets = len(curr_ids - prev_ids)
    removed_targets = len(prev_ids - curr_ids)

    shared_ids = prev_ids & curr_ids
    score_changes = sum(
        abs(curr_state[tid]["total_score"] - prev_state[tid]["total_score"])
        for tid in shared_ids
    )

    # Rank displacement for top-10 in either state
    top_ids = set()
    for tid, info in prev_state.items():
        if info["rank"] <= 10:
            top_ids.add(tid)
    for tid, info in curr_state.items():
        if info["rank"] <= 10:
            top_ids.add(tid)

    rank_displacement = 0
    for tid in top_ids:
        prev_rank = prev_state.get(tid, {}).get("rank", len(prev_state) + 5)
        curr_rank = curr_state.get(tid, {}).get("rank", len(curr_state) + 5)
        rank_displacement += abs(curr_rank - prev_rank)

    distance = new_targets + removed_targets + score_changes + 0.5 * rank_displacement
    return {
        "distance": distance,
        "new_targets": new_targets,
        "removed_targets": removed_targets,
        "score_changes": score_changes,
        "rank_displacement": rank_displacement,
    }


def load_previous_state():
    """Load the most recent state from the iteration log."""
    if not ITERATION_LOG.exists():
        return None
    last_line = None
    with open(ITERATION_LOG) as f:
        for line in f:
            line = line.strip()
            if line:
                last_line = line
    if last_line:
        record = json.loads(last_line)
        return record.get("state")
    return None


def record_iteration(iteration, state, distance_info, prev_distance):
    """Append iteration record to JSONL log."""
    LOGS_DIR.mkdir(exist_ok=True)

    distance = distance_info["distance"] if distance_info else None
    contraction_ratio = None
    if distance is not None and prev_distance is not None and prev_distance > 0:
        contraction_ratio = distance / prev_distance

    record = {
        "iteration": iteration,
        "timestamp": time.time(),
        "datetime": datetime.now().isoformat(),
        "num_targets": len(state),
        "top_10": [
            {"id": tid, "rank": info["rank"], "score": info["total_score"], "name": info["name"]}
            for tid, info in sorted(state.items(), key=lambda x: x[1]["rank"])
            if info["rank"] <= 10
        ],
        "distance": distance_info,
        "contraction_ratio": contraction_ratio,
        "state": state,
    }

    with open(ITERATION_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")

    return record


def print_status(record):
    """Print loop status line."""
    d = record["distance"]
    c = record["contraction_ratio"]
    d_val = d["distance"] if d else "---"
    c_val = f"{c:.4f}" if c is not None else "---"

    if c is not None:
        symbol = "↓" if c < 1.0 else ("↑" if c > 1.0 else "·")
        health = "CONTRACTING" if c < 1.0 else ("EXPANDING" if c > 1.0 else "STALLED")
    else:
        symbol = "·"
        health = "MEASURING"

    print(f"  [{record['iteration']:2d}] "
          f"targets={record['num_targets']:3d}  "
          f"d={str(d_val):>8s}  "
          f"c={str(c_val):>8s}  "
          f"{symbol} {health}")

    if d:
        print(f"       new={d['new_targets']} removed={d['removed_targets']} "
              f"score_Δ={d['score_changes']} rank_Δ={d['rank_displacement']}")


def get_iteration_count():
    """How many iterations have been recorded?"""
    if not ITERATION_LOG.exists():
        return 0
    count = 0
    with open(ITERATION_LOG) as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def get_prev_distance():
    """Get distance from second-to-last iteration."""
    if not ITERATION_LOG.exists():
        return None
    records = []
    with open(ITERATION_LOG) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if len(records) < 2:
        return None
    d = records[-1].get("distance")
    return d["distance"] if d else None


if __name__ == "__main__":
    print("=" * 60)
    print("  PHASE 1 — BANACH DISCOVERY LOOP")
    print("=" * 60)

    curr_state = load_current_state()
    prev_state = load_previous_state()
    iteration = get_iteration_count() + 1
    prev_dist = get_prev_distance()

    if prev_state:
        distance_info = compute_distance(prev_state, curr_state)
    else:
        distance_info = None

    record = record_iteration(iteration, curr_state, distance_info, prev_dist)
    print()
    print_status(record)

    print()
    print("  Top 10:")
    for entry in record["top_10"]:
        print(f"    {entry['rank']:2d}. [{entry['score']}/25] {entry['name']}")

    print()
    if distance_info:
        d = distance_info["distance"]
        if d == 0:
            print(f"  ✓ CONVERGED — ranking unchanged from previous iteration")
        elif record["contraction_ratio"] is not None and record["contraction_ratio"] < 1.0:
            print(f"  ↓ Contracting (c={record['contraction_ratio']:.4f}). Continue iterating.")
        elif record["contraction_ratio"] is not None and record["contraction_ratio"] >= 1.0:
            print(f"  ⚠ Not contracting (c={record['contraction_ratio']:.4f}). Review search strategy.")
        else:
            print(f"  · Distance measured: {d}. Need one more iteration for contraction ratio.")
    else:
        print(f"  . Iteration {iteration} recorded (x_0). Need iteration 2 for distance.")
    print("=" * 60)
