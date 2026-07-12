"""
Entry point.

Usage:
    python run.py                 # auto: uses Claude API if ANTHROPIC_API_KEY is set, else mock mode
    python run.py --mode api      # force real Claude API calls (needs ANTHROPIC_API_KEY)
    python run.py --mode mock     # force offline heuristic mode (no API key / network needed)
"""
import argparse
from src.pipeline import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["api", "mock"], default=None)
    args = parser.parse_args()
    run(mode=args.mode)
