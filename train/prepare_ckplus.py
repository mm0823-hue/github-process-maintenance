"""Build the CK+ manifest, dataset statistics, and subject-level splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ckplus import load_ckplus_catalog, write_dataset_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    catalog = load_ckplus_catalog()
    payload = write_dataset_outputs(
        catalog,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(payload["statistics"], ensure_ascii=False, indent=2))
    print(
        json.dumps(payload["split_counts"], ensure_ascii=False, indent=2)
    )
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
