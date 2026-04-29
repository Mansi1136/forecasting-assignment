"""Train all models and write artifacts/registry.json."""



from __future__ import annotations



import argparse

import json

import sys

from pathlib import Path



ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:

    sys.path.insert(0, str(ROOT))



from src.training import run_training, summarize_best_models  # noqa: E402





def main():

    p = argparse.ArgumentParser(description="Train forecasting models per US state")

    p.add_argument("--csv", type=str, default=None, help="Path to sales CSV (default: data/raw/sales.csv)")

    p.add_argument("--limit-states", type=int, default=None, help="Train only first N states (debug)")

    p.add_argument(

        "--no-progress",

        action="store_true",

        help="Disable tqdm progress bar (e.g. for log files)",

    )

    args = p.parse_args()



    registry = run_training(

        csv_path=args.csv,

        limit_states=args.limit_states,

        show_progress=not args.no_progress,

    )

    n = len(registry["states"])

    print(f"\nDone. States trained: {n}")

    print(f"Registry: {ROOT / 'artifacts' / 'registry.json'}")



    report_text, summary = summarize_best_models(registry)

    print("\n" + report_text + "\n")



    report_path = ROOT / "artifacts" / "model_selection_report.txt"

    summary_path = ROOT / "artifacts" / "model_selection_summary.json"

    report_path.write_text(report_text, encoding="utf-8")

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Report written: {report_path}")

    print(f"Summary JSON: {summary_path}")





if __name__ == "__main__":

    main()

