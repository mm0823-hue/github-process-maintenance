"""Validate and tabulate the saved CK+ weak-intensity experiment."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import median

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "experiments" / "results" / "intensity" / "intensity_metrics.json"
OUTPUT_DIR = INPUT_PATH.parent


def main() -> int:
    payload = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    rows = payload["sequences"]
    finite_rows = [
        row
        for row in rows
        if row.get("spearman") is not None
        and math.isfinite(float(row["spearman"]))
    ]
    rho_values = [float(row["spearman"]) for row in finite_rows]
    consistency_values = [
        float(row["pairwise_consistency"])
        for row in rows
        if row.get("pairwise_consistency") is not None
        and math.isfinite(float(row["pairwise_consistency"]))
    ]
    recomputed_mean = sum(rho_values) / len(rho_values)
    if abs(recomputed_mean - float(payload["mean_spearman"])) > 1e-10:
        raise RuntimeError("保存的 Mean Spearman 与序列值重算结果不一致")

    with (OUTPUT_DIR / "sequence_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "sequence_count": len(rows),
        "finite_spearman_count": len(rho_values),
        "mean_spearman": recomputed_mean,
        "median_spearman": float(median(rho_values)),
        "min_spearman": min(rho_values),
        "max_spearman": max(rho_values),
        "mean_pairwise_consistency": (
            sum(consistency_values) / len(consistency_values)
            if consistency_values
            else None
        ),
        "test_subjects": sorted({str(row["subject"]) for row in rows}),
        "target": payload["target"],
        "verification": "recomputed from every saved test-sequence row",
    }
    (OUTPUT_DIR / "intensity_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
