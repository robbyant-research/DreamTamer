"""DreamTamer entry point for world-model RL training."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_file", type=Path, dest="config", required=True)
    parser.add_argument("--mode", choices=["train"], default="train")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--downside-scale", type=float)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    from runner.train import train
    train(args)


if __name__ == "__main__":
    main()
