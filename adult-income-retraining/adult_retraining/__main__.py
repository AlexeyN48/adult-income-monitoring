import argparse
import json
from pathlib import Path

import yaml

from .baseline import age_shift, predict, train
from .batches import prepare_batches
from .data import prepare


def main():
    parser = argparse.ArgumentParser(description="Adult Income: baseline model A")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "train", "age-shift", "prepare-batches"):
        commands.add_parser(name)
    commands.add_parser("predict").add_argument("sample", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.command == "prepare":
        result = prepare(args.config)["row_counts"]
    elif args.command == "train":
        result = train(cfg)
    elif args.command == "age-shift":
        result = age_shift(cfg)
    elif args.command == "prepare-batches":
        result = prepare_batches(cfg)
    else:
        result = predict(cfg, json.loads(args.sample.read_text(encoding="utf-8-sig")))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
