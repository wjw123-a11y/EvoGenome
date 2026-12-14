from collections import OrderedDict
from dataclasses import dataclass
from math import fsum
from time import monotonic
import os
import sys
from .model import COMMIT
from .belief import batch_outcomes, commit_successor, diagnostic_outcomes
from .evolution import Evolution


class PlanningInterrupted(Exception):
    pass


@dataclass(frozen=True)
class ScoredAction:
    action: object
    score: float
    priority: float


@dataclass(frozen=True)
class Decision:
    action: object
    value: float | None
    complete: bool
    elapsed: float
    successor_evaluations: int
    evaluated_root_actions: int
    termination: str = "complete"


class DSMP:
    def __init__(self, model):
        self.model = model
        self.settings = model.settings
        self.evolution = Evolution(model)
        self.deadline = None
        self.evaluations = 0
        self.check_count = 0
        self.cache = OrderedDict()
        self.opportunity_cache = OrderedDict()
        self.immediate_cache = OrderedDict()
        self.order = {k: i for i, k in enumerate(("diagnostic", "genesis", "mutation", "fission", "fusion", "extinction"))}

    def check(self):
        if self.deadline is not None and monotonic() >= self.deadline:
            raise PlanningInterrupted("time_limit")
        self.check_count += 1
        if self.settings.planner_memory_mb is not None and self.check_count % 128 == 1:
            if sys.platform.startswith("linux"):
                with open("/proc/self/statm", encoding="ascii") as handle:
                    rss = int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            else:
                try:
                    import resource
                    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
                except ImportError:
                    rss = 0
            if rss > self.settings.planner_memory_mb * 1024 ** 2:
                raise PlanningInterrupted("memory_limit")

    def _cached(self, cache, key, function):
        self.check()
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        value = function()
        cache[key] = value
        if len(cache) > self.settings.cache_entries:
            cache.popitem(last=False)
        return value

    def immediate(self, state):
        return self._cached(self.immediate_cache, (state.t, state.belief, state.memory), lambda: self.model.immediate(state))

    def structural_child(self, state, action):
        self.check()
        self.evaluations += 1
        return self.evolution.structural_successor(state, action)

    def diagnostic_children(self, state, action):
        for _, probability, belief in diagnostic_outcomes(self.model, state, action):
            self.check()
            self.evaluations += 1
            yield probability, self.evolution.diagnostic_successor(state, action, belief)

    def commitment_children(self, state):
        for probability, belief in batch_outcomes(self.model, state, self.check):
            self.check()
            self.evaluations += 1
            yield probability, commit_successor(self.model, state, belief)

    def opportunity(self, state):
        def compute():
            result = self.immediate(state)
            for action in self.evolution.structural_actions(state, self.check):
                value = self.immediate(self.structural_child(state, action)) - self.settings.evolution_weight * float(action.cost)
                result = max(result, value)
            return result
        return self._cached(self.opportunity_cache, state, compute)

    def scored_actions(self, state):
        self.check()
        immediate = self.immediate(state)
        eta = self.settings.evolution_weight
        scores = []
        priorities = {}
        for g in state.memory:
            self.check()
            mass = self.model.genome_mass(state.belief, g)
            if mass > 0 and self.model.certificate(state.belief, g) < 1 - self.settings.delta:
                for e in g.diagnostics:
                    priorities[e] = priorities.get(e, 0.0) + mass
        for action in self.evolution.structural_actions(state, self.check):
            value = self.immediate(self.structural_child(state, action)) - eta * float(action.cost)
            scores.append(ScoredAction(action, value - immediate, 0.0))
        for action in self.evolution.diagnostic_actions(state):
            expected = fsum(probability * self.opportunity(child) for probability, child in self.diagnostic_children(state, action))
            scores.append(ScoredAction(action, expected - immediate - eta * float(action.cost), priorities.get(action.diagnostic, 0.0)))
        return tuple(sorted(scores, key=lambda v: (-v.score, -v.priority, self.order[v.action.kind], v.action.key)))

    def retained_actions(self, state):
        return (COMMIT, *(v.action for v in self.scored_actions(state)[:self.settings.width]))

    def action_value(self, state, action, h):
        self.check()
        if h <= 0 or state.t >= self.model.T:
            return 0.0
        if action.kind == "commit":
            immediate = self.immediate(state)
            if h == 1 or state.t + 1 == self.model.T:
                return immediate
            return immediate + self.settings.gamma * fsum(p * self.value(child, h - 1) for p, child in self.commitment_children(state))
        cost = self.settings.evolution_weight * float(action.cost)
        if action.kind == "diagnostic":
            return fsum(p * self.value(child, h) for p, child in self.diagnostic_children(state, action)) - cost
        return self.value(self.structural_child(state, action), h) - cost

    def value(self, state, h):
        self.check()
        if h <= 0 or state.t >= self.model.T:
            return 0.0
        h = min(h, self.model.T - state.t)
        return self._cached(self.cache, (state, h), lambda: max(self.action_value(state, a, h) for a in self.retained_actions(state)))

    def decide(self, state):
        if state.t >= self.model.T:
            raise ValueError("Cannot plan after terminal epoch")
        start = monotonic()
        self.deadline = None if self.settings.planning_seconds is None else start + self.settings.planning_seconds
        self.evaluations = 0
        self.check_count = 0
        self.cache.clear()
        self.opportunity_cache.clear()
        self.immediate_cache.clear()
        h = min(self.settings.horizon, self.model.T - state.t)
        best_action, best_value = COMMIT, None
        complete = False
        evaluated = 0
        termination = "complete"
        try:
            best_value = self.action_value(state, COMMIT, h)
            evaluated += 1
            for item in self.scored_actions(state)[:self.settings.width]:
                candidate = self.action_value(state, item.action, h)
                evaluated += 1
                if candidate > best_value:
                    best_action, best_value = item.action, candidate
            complete = True
        except PlanningInterrupted as error:
            termination = str(error)
        finally:
            self.deadline = None
        return Decision(best_action, best_value, complete, monotonic() - start, self.evaluations, evaluated, termination)
