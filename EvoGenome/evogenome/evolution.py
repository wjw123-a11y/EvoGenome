from itertools import combinations
from dataclasses import replace
from .model import Action


class Evolution:
    def __init__(self, model):
        self.model = model

    def structural_actions(self, state, check=lambda: None):
        if state.operations == 0:
            return
        m = self.model
        memory = state.memory
        capacity = m.memory_capacity(memory)

        def build(kind, removed, introduced):
            cost = m.structural_cost[kind]
            if cost > state.budget:
                return None
            if capacity - m.memory_capacity(removed) + m.memory_capacity(introduced) > m.settings.capacity:
                return None
            new = tuple(sorted((*[g for g in memory if g not in removed], *introduced)))
            if new == memory:
                return None
            key = (tuple((g.contexts, g.plans) for g in removed), tuple((g.contexts, g.plans) for g in sorted(introduced)))
            return Action(kind, key, cost, memory=new)

        for g in memory:
            check()
            feasible = m.regional_feasible(g.contexts)
            retained = set(g.plans)
            missing = sorted(set(feasible) - retained)
            if m.structural_cost["genesis"] <= state.budget and capacity < m.settings.capacity:
                for p in missing:
                    check()
                    a = build("genesis", (g,), (m.genome(g.contexts, (*g.plans, p)),))
                    if a is not None:
                        yield a
            if m.structural_cost["mutation"] <= state.budget:
                for old in g.plans:
                    for p in missing:
                        check()
                        a = build("mutation", (g,), (m.genome(g.contexts, (retained - {old}) | {p}),))
                        if a is not None:
                            yield a
            if len(g.plans) > 1 and m.structural_cost["extinction"] <= state.budget:
                for p in g.plans:
                    check()
                    a = build("extinction", (g,), (m.genome(g.contexts, retained - {p}),))
                    if a is not None:
                        yield a
            if m.structural_cost["fission"] <= state.budget and capacity + 1 + len(g.plans) <= m.settings.capacity:
                seen = set()
                for predicate in m.predicates:
                    check()
                    left = tuple(sorted(set(g.contexts).intersection(predicate)))
                    right = tuple(sorted(set(g.contexts) - set(predicate)))
                    if not left or not right:
                        continue
                    split = tuple(sorted((left, right)))
                    if split in seen:
                        continue
                    seen.add(split)
                    a = build("fission", (g,), tuple(m.genome(c, g.plans) for c in split))
                    if a is not None:
                        yield a
        if m.structural_cost["fusion"] <= state.budget:
            for first, second in combinations(memory, 2):
                check()
                region = tuple(sorted((*first.contexts, *second.contexts)))
                candidates = (set(first.plans) | set(second.plans)).intersection(m.regional_feasible(region))
                if not candidates:
                    continue
                a = build("fusion", (first, second), (m.genome(region, candidates),))
                if a is not None:
                    yield a

    def diagnostic_actions(self, state):
        if state.operations == 0:
            return
        for e in sorted({e for g in state.memory for e in g.diagnostics}):
            cost = self.model.diagnostic_cost[e]
            if cost <= state.budget and (state.diagnostic_budget is None or cost <= state.diagnostic_budget):
                yield Action("diagnostic", (e,), cost, diagnostic=e)

    def structural_successor(self, state, action):
        if action.memory is None or state.operations <= 0 or action.cost > state.budget:
            raise ValueError("Inadmissible structural transition")
        return replace(state, memory=action.memory, budget=state.budget - action.cost, operations=state.operations - 1)

    def diagnostic_successor(self, state, action, belief):
        if action.diagnostic is None or state.operations <= 0 or action.cost > state.budget or (state.diagnostic_budget is not None and action.cost > state.diagnostic_budget):
            raise ValueError("Inadmissible diagnostic transition")
        remaining = None if state.diagnostic_budget is None else state.diagnostic_budget - action.cost
        return replace(state, belief=belief, budget=state.budget - action.cost, operations=state.operations - 1, diagnostic_budget=remaining)
