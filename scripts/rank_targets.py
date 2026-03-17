"""
Rank all discovered targets by attackability score.
Reads YAML files from targets/, outputs ranking.csv and summary.md.
"""

import os
import csv
import yaml
from pathlib import Path


TARGETS_DIR = Path(__file__).parent.parent / "targets"
OUTPUT_CSV = TARGETS_DIR / "ranking.csv"
OUTPUT_MD = TARGETS_DIR / "summary.md"


def load_targets():
    targets = []
    for f in TARGETS_DIR.glob("*.yaml"):
        with open(f) as fh:
            data = yaml.safe_load(fh)
            if data and "problem" in data:
                data["problem"]["_file"] = f.name
                targets.append(data["problem"])
    return targets


def rank(targets):
    for t in targets:
        score = t.get("score", {})
        total = sum([
            score.get("verifier_quality", 0),
            score.get("gap_size", 0),
            score.get("num_targets", 0),
            score.get("novelty", 0),
            score.get("publication_ease", 0),
        ])
        t["total_score"] = total
    return sorted(targets, key=lambda t: t["total_score"], reverse=True)


def write_csv(ranked):
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "rank", "id", "name", "source", "gap",
            "verifier_q", "gap_score", "num_targets",
            "novelty", "pub_ease", "total", "file"
        ])
        for i, t in enumerate(ranked, 1):
            s = t.get("score", {})
            writer.writerow([
                i,
                t.get("id", ""),
                t.get("name", ""),
                t.get("source", ""),
                t.get("current_bounds", {}).get("gap", ""),
                s.get("verifier_quality", ""),
                s.get("gap_size", ""),
                s.get("num_targets", ""),
                s.get("novelty", ""),
                s.get("publication_ease", ""),
                t["total_score"],
                t.get("_file", ""),
            ])
    print(f"Wrote {len(ranked)} entries to {OUTPUT_CSV}")


def write_summary(ranked):
    top10 = ranked[:10]
    lines = ["# Target Ranking Summary\n"]
    lines.append(f"**Total targets discovered: {len(ranked)}**\n")
    lines.append("## Top 10 Targets\n")
    for i, t in enumerate(top10, 1):
        s = t.get("score", {})
        bounds = t.get("current_bounds", {})
        lines.append(f"### {i}. {t.get('name', 'Unknown')} (Score: {t['total_score']}/25)")
        lines.append(f"- **Source**: {t.get('source', '?')}")
        lines.append(f"- **Gap**: {bounds.get('lower', '?')} to {bounds.get('upper', '?')} (gap {bounds.get('gap', '?')})")
        lines.append(f"- **Scores**: V={s.get('verifier_quality','?')} G={s.get('gap_size','?')} N={s.get('num_targets','?')} Nov={s.get('novelty','?')} P={s.get('publication_ease','?')}")
        lines.append(f"- **Strategy**: {t.get('generator_strategy', {}).get('description', '?')}")
        lines.append(f"- **Est. time**: {t.get('estimated_time_to_result', '?')}")
        lines.append("")

    with open(OUTPUT_MD, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote summary to {OUTPUT_MD}")


if __name__ == "__main__":
    targets = load_targets()
    if not targets:
        print(f"No YAML files found in {TARGETS_DIR}/")
        print("Run Phase 1 discovery first.")
        exit(1)
    ranked = rank(targets)
    write_csv(ranked)
    write_summary(ranked)
    print(f"\nTop 5:")
    for i, t in enumerate(ranked[:5], 1):
        print(f"  {i}. [{t['total_score']}/25] {t.get('name', '?')}")
