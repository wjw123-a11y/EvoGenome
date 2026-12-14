from dataclasses import replace
from math import exp, lgamma, log
import numpy as np


def posterior(belief, likelihood):
    weighted = np.asarray(belief) * np.asarray(likelihood)
    probability = float(weighted.sum())
    if probability <= 0:
        raise ValueError("Observation has zero predictive probability")
    return probability, tuple((weighted / probability).tolist())


def diagnostic_outcomes(model, state, action):
    likelihood = model.diagnostic_likelihood[action.diagnostic]
    for o in range(likelihood.shape[1]):
        if float(np.asarray(state.belief) @ likelihood[:, o]) > 0:
            probability, updated = posterior(state.belief, likelihood[:, o])
            yield o, probability, updated


def task_joint(model, policy):
    return model.q[:, :, None] * model.task_likelihood[:, np.arange(model.X), list(policy), :]


def propagate(model, t, belief):
    if t + 1 >= model.T:
        return belief
    next_belief = np.asarray(belief) @ model.transition[t]
    return tuple((next_belief / next_belief.sum()).tolist())


def task_posterior(model, state, observations):
    if len(observations) != model.epoch_sizes[state.t]:
        raise ValueError("Incorrect batch size")
    joint = task_joint(model, model.policy(state.belief, state.memory))
    with np.errstate(divide="ignore"):
        log_weight = np.log(np.asarray(state.belief))
        for x, f in observations:
            if not 0 <= x < model.X or not 0 <= f < model.F:
                raise ValueError("Unknown task observation")
            log_weight = log_weight + np.log(joint[:, x, f])
    maximum = float(np.max(log_weight))
    if not np.isfinite(maximum):
        raise ValueError("Batch has zero predictive probability")
    weight = np.exp(log_weight - maximum)
    return tuple((weight / weight.sum()).tolist())


def commit_successor(model, state, belief):
    return replace(state, t=state.t + 1, belief=propagate(model, state.t, belief), operations=model.settings.operation_limit)


def count_vectors(total, size, check):
    if size == 1:
        yield (total,)
        return
    counts = [0] * size
    stack = [(0, total, 0)]
    while stack:
        check()
        i, remaining, candidate = stack.pop()
        if i == size - 1:
            counts[i] = remaining
            yield tuple(counts)
        elif candidate <= remaining:
            counts[i] = candidate
            stack.append((i, remaining, candidate + 1))
            stack.append((i + 1, remaining - candidate, 0))


def batch_outcomes(model, state, check=lambda: None):
    policy = model.policy(state.belief, state.memory)
    joint = task_joint(model, policy).reshape(model.Z, -1)
    prior = np.asarray(state.belief)
    active = (prior > 0) @ (joint > 0)
    joint = joint[:, active]
    n = model.epoch_sizes[state.t]
    with np.errstate(divide="ignore"):
        log_joint = np.log(joint)
        log_prior = np.log(prior)
    log_factorial = [lgamma(i + 1) for i in range(n + 1)]
    for counts in count_vectors(n, joint.shape[1], check):
        check()
        c = np.asarray(counts)
        used = c > 0
        log_weight = log_prior + log_joint[:, used] @ c[used]
        maximum = float(np.max(log_weight))
        if not np.isfinite(maximum):
            continue
        scaled = np.exp(log_weight - maximum)
        total = float(scaled.sum())
        coefficient = log_factorial[n] - sum(log_factorial[i] for i in counts)
        probability = exp(min(0.0, coefficient + maximum + log(total)))
        if probability > 0:
            yield probability, tuple((scaled / total).tolist())
