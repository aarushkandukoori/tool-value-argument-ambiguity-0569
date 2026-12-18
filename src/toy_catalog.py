"""Toy tool catalog, a type-level value over entity-type sets, and the
math of picking one argument binding among many.

Toy illustration on synthetic data only. Inspired by Shen et al.,
ToolGraph as a Q-Function for Test-Time Scaling of Tool-Use Agents
(arXiv:2611.20569). Every number here (12 entity types in 4 layers,
18 tools, success probabilities in [0.75, 0.98], discount 0.95, the
horizon) is a choice of this toy, not of the paper.

Model in brief:
* Entity types are integers 0..11. A tool reads one or two types and
  returns one type. A dependency edge A -> B exists when the output type
  of A is an input type of B.
* The type-level value is dynamic programming over the SET of types the
  agent holds:  Q(S, a, g) = gamma * r_a * V(S + {out(a)}, g, h - 1),
  where r_a is the tool's success probability and h the steps left.
* The value never looks at WHICH concrete instance is passed in, so all
  argument bindings of one tool get exactly the same score.
"""
import random

N_TYPES = 12
LAYERS = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
LAYER_OF = {t: i for i, layer in enumerate(LAYERS) for t in layer}
GOAL_TYPES = LAYERS[2] + LAYERS[3]
GAMMA = 0.95


class Tool:
    """A toy tool: input entity types, one output type, success probability."""

    def __init__(self, idx, inputs, output, reliability):
        self.idx = idx
        self.inputs = tuple(inputs)
        self.output = output
        self.reliability = reliability
        self.in_mask = sum(1 << t for t in self.inputs)


def make_catalog(seed, n_tools=18):
    """Random layered catalog. Every non-initial type gets at least one producer.

    Inputs are always drawn from strictly lower layers, so the dependency
    graph is acyclic. Reliabilities are not rounded, which keeps exact ties
    between different tools from happening in practice.
    """
    rng = random.Random(seed)
    producible = LAYERS[1] + LAYERS[2] + LAYERS[3]
    outputs = list(producible)
    while len(outputs) < n_tools:
        outputs.append(rng.choice(producible))
    tools = []
    for i, out in enumerate(outputs):
        lower = [t for t in range(N_TYPES) if LAYER_OF[t] < LAYER_OF[out]]
        k = 1 if rng.random() < 0.5 else 2
        inputs = sorted(rng.sample(lower, k))
        tools.append(Tool(i, inputs, out, rng.uniform(0.75, 0.98)))
    return tools


def dependency_edges(tools):
    """Directed edges (A, B) where A's output type feeds one of B's inputs."""
    return [(a.idx, b.idx) for a in tools for b in tools
            if a is not b and a.output in b.inputs]


class TypeValue:
    """Goal-conditioned value over sets of held entity types (bitmasks).

    v(mask, h): best discounted chance of holding the goal type within h
    more calls. q(mask, tool, h): value of calling `tool` now. Neither
    depends on argument bindings, which is the point of the toy.
    """

    def __init__(self, tools, goal, gamma=GAMMA):
        self.tools = tools
        self.goal = goal
        self.gamma = gamma
        self.memo = {}

    def executable(self, mask):
        """Tools whose inputs are all held and whose output is not yet held."""
        return [t for t in self.tools
                if (t.in_mask & mask) == t.in_mask and not (mask >> t.output) & 1]

    def v(self, mask, h):
        if (mask >> self.goal) & 1:
            return 1.0
        if h <= 0:
            return 0.0
        key = (mask, h)
        if key not in self.memo:
            qs = [self.q(mask, t, h) for t in self.executable(mask)]
            self.memo[key] = max(qs) if qs else 0.0
        return self.memo[key]

    def q(self, mask, tool, h):
        return self.gamma * tool.reliability * self.v(mask | (1 << tool.output), h - 1)


def greedy_plan(value, mask, horizon):
    """Sequence of tools chosen by argmax of the type-level value."""
    plan, h = [], horizon
    while not (mask >> value.goal) & 1:
        cands = value.executable(mask)
        best = max(cands, key=lambda t: (value.q(mask, t, h), -t.idx))
        plan.append(best)
        mask |= 1 << best.output
        h -= 1
    return plan


def make_tasks(tools, n_tasks, horizon, seed):
    """Sample (start types, goal type) tasks that need at least two calls."""
    rng = random.Random(seed)
    values = {g: TypeValue(tools, g) for g in GOAL_TYPES}
    plans, tasks = {}, []
    for _ in range(4000):
        if len(tasks) == n_tasks:
            break
        start = sum(1 << t for t in rng.sample(LAYERS[0], 2))
        goal = rng.choice(GOAL_TYPES)
        value = values[goal]
        if value.v(start, horizon) <= 0.0:
            continue
        if (start, goal) not in plans:
            plans[(start, goal)] = greedy_plan(value, start, horizon)
        plan = plans[(start, goal)]
        if len(plan) >= 2:
            tasks.append({"value": value, "start": start, "goal": goal, "plan": plan})
    return tasks


def _mean_inv_one_plus_binomial(n, p):
    """E[1 / (1 + B)] for B ~ Binomial(n, p). Closed form."""
    if p <= 0.0:
        return 1.0
    return (1.0 - (1.0 - p) ** (n + 1)) / ((n + 1) * p)


def p_pick_correct(n_bindings, rho):
    """Chance of choosing the one correct binding among n equally valued ones.

    Each binding gets a binary check that is right with probability rho.
    The agent takes a binding flagged as correct if any exists, breaking
    ties uniformly at random. rho = 0.5 gives exactly 1 / n.
    """
    if n_bindings <= 1:
        return 1.0
    wrong = n_bindings - 1
    flagged_right = rho * _mean_inv_one_plus_binomial(wrong, 1.0 - rho)
    flagged_wrong = (1.0 - rho) * (rho ** wrong) / n_bindings
    return flagged_right + flagged_wrong


def analytic_success(plan, m, rho):
    """Predicted task success along the type-level plan.

    Each call returns 1 + m instances of its output type, so a tool with k
    inputs has (1 + m) ** k possible bindings, exactly one of them correct.
    """
    p = 1.0
    for tool in plan:
        p *= tool.reliability * p_pick_correct((1 + m) ** len(tool.inputs), rho)
    return p
