from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable
import numpy as np


def money(value):
    result = Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError("Invalid resource quantity")
    return result


def probability_array(value, shape, axis=-1):
    array = np.array(value, dtype=np.float64, copy=True)
    if array.shape != shape or not np.isfinite(array).all() or (array < 0).any():
        raise ValueError(f"Invalid probability array: expected {shape}, got {array.shape}")
    total = array.sum(axis=axis, keepdims=True)
    if not np.allclose(total, 1.0, atol=1e-10, rtol=0):
        raise ValueError("Probability distributions must sum to one")
    array /= total
    array.setflags(write=False)
    return array


def numeric_array(value, shape, name):
    array = np.array(value, dtype=np.float64, copy=True)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid {name}: expected {shape}")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, order=True)
class Genome:
    contexts: tuple[int, ...]
    plans: tuple[int, ...]
    dependencies: tuple[str, ...]
    diagnostics: tuple[int, ...]


Memory = tuple[Genome, ...]


@dataclass(frozen=True)
class State:
    t: int
    belief: tuple[float, ...]
    memory: Memory
    budget: Decimal
    operations: int
    diagnostic_budget: Decimal | None = None


@dataclass(frozen=True)
class Action:
    kind: str
    key: tuple
    cost: Decimal
    diagnostic: int | None = None
    memory: Memory | None = None


COMMIT = Action("commit", (), Decimal(0))


@dataclass(frozen=True)
class Settings:
    horizon: int = 3
    width: int = 8
    operation_limit: int = 32
    capacity: int = 64
    gamma: float = 1.0
    task_weight: float = 0.03
    evolution_weight: float = 0.03
    delta: float = 0.10
    validity_tolerance: float = 1e-12
    planning_seconds: float | None = 1.0
    cache_entries: int = 20000
    planner_memory_mb: int | None = 8192

    def __post_init__(self):
        for value in (self.horizon, self.width, self.operation_limit, self.capacity, self.cache_entries):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError("Integer settings required")
        if min(self.horizon, self.width, self.capacity, self.cache_entries) < 1 or self.operation_limit < 0:
            raise ValueError("Invalid planning limits")
        values = (self.gamma, self.task_weight, self.evolution_weight, self.delta, self.validity_tolerance)
        if not all(np.isfinite(values)) or not 0 < self.gamma <= 1 or not 0 <= self.delta < 1 or min(self.task_weight, self.evolution_weight, self.validity_tolerance) < 0:
            raise ValueError("Invalid planning weights")
        if self.planner_memory_mb is not None and (not isinstance(self.planner_memory_mb, int) or self.planner_memory_mb <= 0):
            raise ValueError("Invalid planner memory limit")
        if self.planning_seconds is not None and (not np.isfinite(self.planning_seconds) or self.planning_seconds <= 0):
            raise ValueError("Invalid planning time")


class EnvironmentModel:
    def __init__(self, spec, settings):
        self.settings = settings
        self.contexts = self._names(spec["contexts"])
        self.plans = self._names(spec["plans"])
        self.states = self._names(spec["states"])
        self.feedback = self._names(spec["feedback"])
        self.X, self.P, self.Z, self.F = map(len, (self.contexts, self.plans, self.states, self.feedback))
        self.epoch_sizes = tuple(spec["epoch_sizes"])
        if not self.epoch_sizes or any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in self.epoch_sizes):
            raise ValueError("Invalid epoch sizes")
        self.T = len(self.epoch_sizes)
        self.q = probability_array(spec["context_probabilities"], (self.Z, self.X))
        self.relevance = numeric_array(spec["relevance"], (self.Z, self.X, self.P), "relevance")
        self.cost = numeric_array(spec["execution_cost"], (self.X, self.P), "execution cost")
        self.latency = numeric_array(spec["latency"], (self.X, self.P), "latency")
        self.latency_budget = numeric_array(spec["latency_budget"], (self.X,), "latency budget")
        if (self.relevance < 0).any() or (self.relevance > 1).any() or any((v < 0).any() for v in (self.cost, self.latency, self.latency_budget)):
            raise ValueError("Invalid relevance or cost")
        raw = np.asarray(spec["preconditions"])
        if raw.shape != (self.X, self.P) or raw.dtype != np.bool_:
            raise ValueError("Preconditions must be a boolean context-plan matrix")
        self.feasible = raw & (self.latency <= self.latency_budget[:, None])
        if not self.feasible.any(axis=1).all():
            raise ValueError("Every context requires a feasible plan")
        self.feasible.setflags(write=False)
        self.utility = self.relevance - settings.task_weight * self.cost[None, :, :]
        self.utility.setflags(write=False)
        self.task_likelihood = probability_array(spec["task_likelihood"], (self.Z, self.X, self.P, self.F))
        transition = spec["transition"]
        if self.T == 1 and transition == []:
            transition = np.empty((0, self.Z, self.Z))
        self.transition = probability_array(transition, (self.T - 1, self.Z, self.Z))
        self.initial_belief = tuple(probability_array(spec["initial_belief"], (self.Z,)).tolist())
        self.dependencies = tuple(tuple(tuple(sorted(set(cell))) for cell in row) for row in spec["dependencies"])
        if len(self.dependencies) != self.X or any(len(row) != self.P for row in self.dependencies) or any(not isinstance(d, str) or not d for row in self.dependencies for cell in row for d in cell):
            raise ValueError("Invalid dependency matrix")
        diagnostics = spec["diagnostics"]
        self.diagnostic_names = tuple(d["id"] for d in diagnostics)
        if len(set(self.diagnostic_names)) != len(diagnostics) or any(not isinstance(d, str) or not d for d in self.diagnostic_names):
            raise ValueError("Diagnostic identifiers must be unique")
        self.diagnostic_dependencies = tuple(frozenset(d["dependencies"]) for d in diagnostics)
        self.diagnostic_outcomes = tuple(self._names(d["outcomes"]) for d in diagnostics)
        self.diagnostic_likelihood = tuple(probability_array(d["likelihood"], (self.Z, len(o))) for d, o in zip(diagnostics, self.diagnostic_outcomes))
        self.diagnostic_cost = tuple(money(d["cost"]) for d in diagnostics)
        self.predicates = tuple(sorted(set(tuple(sorted({self.contexts.index(x) for x in p})) for p in spec["predicates"])))
        self.structural_cost = {k: money(spec["structural_cost"][k]) for k in ("genesis", "mutation", "fission", "fusion", "extinction")}
        if any(c <= 0 for c in (*self.diagnostic_cost, *self.structural_cost.values())):
            raise ValueError("Evolution costs must be positive")
        self.initial_memory = self.validate_memory(self.genome(tuple(self.contexts.index(x) for x in g["contexts"]), tuple(self.plans.index(p) for p in g["plans"])) for g in spec["initial_memory"])

    @staticmethod
    def _names(values):
        values = tuple(values)
        if not values or any(not isinstance(v, str) or not v for v in values) or len(set(values)) != len(values):
            raise ValueError("Names must be nonempty unique strings")
        return values

    def regional_feasible(self, contexts):
        return tuple(np.flatnonzero(self.feasible[list(contexts)].all(axis=0)).tolist())

    def genome(self, contexts: Iterable[int], plans: Iterable[int]):
        contexts, plans = tuple(sorted(contexts)), tuple(sorted(plans))
        if not contexts or len(set(contexts)) != len(contexts) or not all(0 <= x < self.X for x in contexts):
            raise ValueError("Invalid contextual region")
        feasible = self.regional_feasible(contexts)
        if not plans or len(set(plans)) != len(plans) or not set(plans).issubset(feasible):
            raise ValueError("Infeasible candidate configuration")
        dependencies = tuple(sorted({d for x in contexts for p in feasible for d in self.dependencies[x][p]}))
        diagnostics = tuple(i for i, ds in enumerate(self.diagnostic_dependencies) if ds.intersection(dependencies))
        return Genome(contexts, plans, dependencies, diagnostics)

    def validate_memory(self, memory):
        memory = tuple(sorted(memory))
        if sorted(x for g in memory for x in g.contexts) != list(range(self.X)):
            raise ValueError("Memory must partition the context space")
        if self.memory_capacity(memory) > self.settings.capacity:
            raise ValueError("Memory capacity exceeded")
        for g in memory:
            if g != self.genome(g.contexts, g.plans):
                raise ValueError("Invalid genome")
        return memory

    @staticmethod
    def memory_capacity(memory):
        return sum(1 + len(g.plans) for g in memory)

    def initial_state(self, budget, diagnostic_budget=None):
        return State(0, self.initial_belief, self.initial_memory, money(budget), self.settings.operation_limit, None if diagnostic_budget is None else money(diagnostic_budget))

    def regional_utility(self, genome):
        xs = list(genome.contexts)
        return np.einsum("zx,zxp->zp", self.q[:, xs], self.utility[:, xs, :])

    def genome_mass(self, belief, genome):
        return float(np.asarray(belief) @ self.q[:, list(genome.contexts)].sum(axis=1))

    def incumbent(self, belief, genome):
        expected = np.asarray(belief) @ self.regional_utility(genome)
        return max(genome.plans, key=lambda p: expected[p])

    def genome_value(self, belief, genome, plan):
        if plan not in self.regional_feasible(genome.contexts):
            raise ValueError("Infeasible regional plan")
        mass = self.genome_mass(belief, genome)
        if mass == 0:
            raise ValueError("Zero-mass regional utility is undefined")
        return float(np.asarray(belief) @ self.regional_utility(genome)[:, plan] / mass)

    def certificate(self, belief, genome, plan=None):
        plan = self.incumbent(belief, genome) if plan is None else plan
        feasible = self.regional_feasible(genome.contexts)
        if plan not in feasible:
            raise ValueError("Infeasible regional plan")
        regional = self.regional_utility(genome)
        gap = regional[:, feasible].max(axis=1) - regional[:, plan]
        return float(np.asarray(belief) @ (gap <= self.settings.validity_tolerance))

    def policy(self, belief, memory):
        policy = [-1] * self.X
        for g in memory:
            p = self.incumbent(belief, g)
            for x in g.contexts:
                policy[x] = p
        return tuple(policy)

    def expected_utility(self, belief, memory):
        policy = self.policy(belief, memory)
        return float(np.asarray(belief) @ np.sum(self.q * self.utility[:, np.arange(self.X), list(policy)], axis=1))

    def immediate(self, state):
        return self.epoch_sizes[state.t] * self.expected_utility(state.belief, state.memory)
