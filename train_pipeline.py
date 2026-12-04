"""CLI entry point to run the full Hybrid AI pipeline (GA -> PSO -> RNN -> Fuzzy) and save artifacts."""

import argparse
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
    args = parser.parse_args()
    run_full_pipeline(fast_mode=args.fast)


if __name__ == "__main__":
    main()
