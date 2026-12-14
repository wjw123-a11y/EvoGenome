import argparse
import json
from pathlib import Path
from .config import load_config
from .runtime import EvoGenome, ReplayEnvironment


def main():
    parser = argparse.ArgumentParser(prog="evogenome")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    model, replay, budget, cap, planner_cost = load_config(args.config)
    result = EvoGenome(model, ReplayEnvironment(model, replay)).run(budget, cap, planner_cost)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
