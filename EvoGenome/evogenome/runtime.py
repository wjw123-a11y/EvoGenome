from dataclasses import dataclass
from math import fsum
from .model import money
from .belief import posterior, task_posterior, commit_successor
from .planner import DSMP


@dataclass(frozen=True)
class Feedback:
    context: int
    feedback: int
    relevance: float
    cost: float


class ReplayEnvironment:
    def __init__(self, model, spec):
        self.model = model
        self.epochs = spec["epochs"]
        if len(self.epochs) != model.T:
            raise ValueError("Replay lifetime mismatch")
        self.positions = {}
        self.committed = set()
        for t, epoch in enumerate(self.epochs):
            queries = epoch["queries"]
            if len(queries) != model.epoch_sizes[t]:
                raise ValueError("Replay epoch size mismatch")
            ids = [q["id"] for q in queries]
            if len(set(ids)) != len(ids):
                raise ValueError("Duplicate evaluation query")
            diagnostic_ids = set()
            for name, observations in epoch.get("diagnostics", {}).items():
                e = model.diagnostic_names.index(name)
                for observation in observations:
                    identifier = observation["id"]
                    if identifier in diagnostic_ids or identifier in ids:
                        raise ValueError("Diagnostic and evaluation samples must be disjoint")
                    diagnostic_ids.add(identifier)
                    model.diagnostic_outcomes[e].index(observation["outcome"])
            for query in queries:
                x = model.contexts.index(query["context"])
                for p in model.regional_feasible((x,)):
                    row = query["plans"][model.plans[p]]
                    model.feedback.index(row["feedback"])
                    relevance = float(row["relevance"])
                    if not 0 <= relevance <= 1:
                        raise ValueError("Invalid measured relevance")
                    money(row["cost"])

    def diagnose(self, t, action):
        if t in self.committed:
            raise ValueError("Epoch already committed")
        name = self.model.diagnostic_names[action.diagnostic]
        key = (t, name)
        position = self.positions.get(key, 0)
        values = self.epochs[t].get("diagnostics", {}).get(name, [])
        if position >= len(values):
            raise RuntimeError(f"Diagnostic cache exhausted: epoch {t + 1}, {name}, observation {position + 1}")
        self.positions[key] = position + 1
        return self.model.diagnostic_outcomes[action.diagnostic].index(values[position]["outcome"])

    def commit(self, t, policy):
        if t in self.committed or t != len(self.committed):
            raise ValueError("Commitment must be chronological and unique")
        result = []
        for query in self.epochs[t]["queries"]:
            x = self.model.contexts.index(query["context"])
            p = policy[x]
            if not self.model.feasible[x, p]:
                raise ValueError("Infeasible committed plan")
            row = query["plans"][self.model.plans[p]]
            result.append(Feedback(x, self.model.feedback.index(row["feedback"]), float(row["relevance"]), float(row["cost"])))
        self.committed.add(t)
        return tuple(result)

    def regret(self, t, policy):
        if t not in self.committed:
            raise ValueError("Retrospective data cannot precede commitment")
        result = []
        for query in self.epochs[t]["queries"]:
            x = self.model.contexts.index(query["context"])
            values = {p: float(query["plans"][self.model.plans[p]]["relevance"]) - self.model.settings.task_weight * float(query["plans"][self.model.plans[p]]["cost"]) for p in self.model.regional_feasible((x,))}
            result.append(max(values.values()) - values[policy[x]])
        return fsum(result)


class EvoGenome:
    def __init__(self, model, environment):
        self.model = model
        self.environment = environment
        self.planner = DSMP(model)

    def memory_record(self, state):
        m = self.model
        return [{"contexts": [m.contexts[x] for x in g.contexts], "plans": [m.plans[p] for p in g.plans], "dependencies": list(g.dependencies), "diagnostics": [m.diagnostic_names[e] for e in g.diagnostics], "mass": m.genome_mass(state.belief, g), "incumbent": m.plans[m.incumbent(state.belief, g)], "certificate": m.certificate(state.belief, g)} for g in state.memory]

    def run(self, budget, diagnostic_budget=None, planner_cost_per_second=0.0):
        m = self.model
        state = m.initial_state(budget, diagnostic_budget)
        initial_budget = state.budget
        n = sum(m.epoch_sizes)
        records = []
        epochs = []
        epoch_actions = []
        epoch_relevance = epoch_cost = epoch_evolution = epoch_planning = 0.0
        total_regret = 0.0
        while state.t < m.T:
            decision = self.planner.decide(state)
            action = decision.action
            epoch_planning += decision.elapsed
            record = {"epoch": state.t + 1, "action": action.kind, "key": action.key, "cost": float(action.cost), "planned_value": decision.value, "planning_complete": decision.complete, "planning_termination": decision.termination, "planning_seconds": decision.elapsed, "successor_evaluations": decision.successor_evaluations, "evaluated_root_actions": decision.evaluated_root_actions}
            if action.kind == "commit":
                policy = m.policy(state.belief, state.memory)
                record["policy"] = {x: m.plans[p] for x, p in zip(m.contexts, policy)}
                record["memory"] = self.memory_record(state)
                feedback = self.environment.commit(state.t, policy)
                epoch_relevance = fsum(f.relevance for f in feedback)
                epoch_cost = fsum(f.cost for f in feedback)
                next_belief = task_posterior(m, state, tuple((f.context, f.feedback) for f in feedback))
                regret = self.environment.regret(state.t, policy) if hasattr(self.environment, "regret") else None
                if regret is not None:
                    total_regret += regret
                planning_cost = epoch_planning * planner_cost_per_second
                net = epoch_relevance - m.settings.task_weight * (epoch_cost + planning_cost) - m.settings.evolution_weight * epoch_evolution
                epochs.append({"epoch": state.t + 1, "queries": len(feedback), "relevance_sum": epoch_relevance, "task_cost": epoch_cost, "evolution_cost": epoch_evolution, "planning_cost": planning_cost, "planning_seconds": epoch_planning, "net_utility": net, "cumulative_dynamic_regret": None if regret is None else total_regret / n, "capacity": m.memory_capacity(state.memory), "population": len(state.memory), "evolution_actions": epoch_actions})
                state = commit_successor(m, state, next_belief)
                epoch_actions = []
                epoch_relevance = epoch_cost = epoch_evolution = epoch_planning = 0.0
            elif action.kind == "diagnostic":
                observation = self.environment.diagnose(state.t, action)
                _, belief = posterior(state.belief, m.diagnostic_likelihood[action.diagnostic][:, observation])
                record["diagnostic"] = m.diagnostic_names[action.diagnostic]
                record["outcome"] = m.diagnostic_outcomes[action.diagnostic][observation]
                state = self.planner.evolution.diagnostic_successor(state, action, belief)
                epoch_evolution += float(action.cost)
                epoch_actions.append(action.kind)
            else:
                state = self.planner.evolution.structural_successor(state, action)
                epoch_evolution += float(action.cost)
                epoch_actions.append(action.kind)
            record["remaining_budget"] = float(state.budget)
            record["remaining_operations"] = state.operations
            record["remaining_diagnostic_budget"] = None if state.diagnostic_budget is None else float(state.diagnostic_budget)
            record["belief"] = dict(zip(m.states, state.belief))
            records.append(record)
        relevance = fsum(e["relevance_sum"] for e in epochs) / n
        task_cost = fsum(e["task_cost"] for e in epochs) / n
        planning_cost = fsum(e["planning_cost"] for e in epochs) / n
        evolution_cost = float(initial_budget - state.budget) / n
        metrics = {"queries": n, "ndcg": relevance, "task_cost_per_query": task_cost, "planning_cost_per_query": planning_cost, "evolution_cost_per_query": evolution_cost, "total_cost_per_query": task_cost + planning_cost + evolution_cost, "nlu": relevance - m.settings.task_weight * (task_cost + planning_cost) - m.settings.evolution_weight * evolution_cost, "discounted_lifetime_utility": fsum(m.settings.gamma ** i * e["net_utility"] for i, e in enumerate(epochs)), "dynamic_regret": total_regret / n if hasattr(self.environment, "regret") else None, "budget_spent": float(initial_budget - state.budget), "remaining_budget": float(state.budget), "planning_timeouts": sum(r["planning_termination"] == "time_limit" for r in records), "planning_interruptions": sum(not r["planning_complete"] for r in records)}
        return {"metrics": metrics, "epochs": epochs, "trajectory": records, "final_memory": self.memory_record(state), "final_belief": dict(zip(m.states, state.belief))}
