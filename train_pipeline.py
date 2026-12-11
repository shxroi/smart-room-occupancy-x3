"""CLI entry point to run the full Hybrid AI pipeline (GA -> PSO -> RNN -> Fuzzy) and save artifacts."""

import argparse
from pathlib import Path
from src.config import ARTIFACTS_DIR
from src.hybrid_pipeline import run_full_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Smart Room Occupancy Estimation Hybrid AI Pipeline (Kelompok X3)"
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use smaller GA/PSO budgets for quick testing (default: full final configuration).",
    )
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR,
                        help="Output folder; use a separate folder to preserve previous experiment results.")
    args = parser.parse_args()
    print("Training budget: " + ("FAST (diagnostics only)" if args.fast else "FULL (5 seeds, up to 45 final epochs)"), flush=True)
    run_full_pipeline(fast_mode=args.fast, artifacts_dir=args.artifacts_dir)


if __name__ == "__main__":
    main()
