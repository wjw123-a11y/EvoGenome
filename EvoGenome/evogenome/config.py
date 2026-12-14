from pathlib import Path
import json
import yaml
from .model import EnvironmentModel, Settings, money


def read_data(path):
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        return json.load(handle) if path.suffix.lower() == ".json" else yaml.safe_load(handle)


def load_config(path):
    path = Path(path).resolve()
    config = read_data(path)
    if "base" in config:
        base_path = path.parent / config.pop("base")
        base = read_data(base_path)
        for key, value in config.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                base[key].update(value)
            else:
                base[key] = value
        config = base
    settings = Settings(**config["planning"])
    model = EnvironmentModel(read_data(path.parent / config["environment"]), settings)
    resources = config["resources"]
    n = sum(model.epoch_sizes)
    budget = money(resources["lifetime_budget_per_query"]) * n
    cap = resources.get("diagnostic_budget_per_query")
    diagnostic_budget = None if cap is None else money(cap) * n
    expected_population = config.get("initial_population")
    if expected_population is not None and len(model.initial_memory) != expected_population:
        raise ValueError("Initial population does not match configuration")
    replay = read_data(path.parent / config["replay"])
    planner_cost = float(money(resources.get("planner_cost_per_second", 0)))
    return model, replay, budget, diagnostic_budget, planner_cost
