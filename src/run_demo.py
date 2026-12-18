"""Entry point. Toy illustration on synthetic data only.

Inspired by Shen et al., ToolGraph as a Q-Function for Test-Time Scaling
of Tool-Use Agents (arXiv:2611.20569).

Question of the toy: when a value is defined over tool TYPES, how much
task success is lost because it cannot tell argument bindings apart, and
how reliable must a separate state-reading argument check be to win it
back? Two knobs: m, the number of distractor instances in every list a
tool returns, and rho, the reliability of a binary argument check used
only to break ties among equally valued bindings.

Run from the repo root:  python3 src/run_demo.py
Needs only the Python standard library (matplotlib is optional).
"""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from toy_catalog import (analytic_success, dependency_edges,  # noqa: E402
                         make_catalog, make_tasks)
from plotting import save_figure  # noqa: E402

HORIZON = 5
N_TASKS = 40
EPISODES = 400
M_VALUES = [0, 1, 2, 3, 4]
RHO_VALUES = [0.5, 0.7, 0.9, 1.0]
RESULTS_DIR = os.path.join(os.path.dirname(HERE), "results")


def build_world():
    """First catalog seed that yields enough varied multi-step tasks."""
    for cat_seed in range(100):
        tools = make_catalog(seed=cat_seed)
        tasks = make_tasks(tools, N_TASKS, HORIZON, seed=cat_seed + 1)
        distinct = {(t["start"], t["goal"]) for t in tasks}
        if len(tasks) == N_TASKS and len(distinct) >= 4:
            return cat_seed, tools, tasks
    raise RuntimeError("no usable synthetic catalog found")


def run_episode(task, m, rho, rng):
    """One greedy episode. Returns (outcome, matched_steps, steps).

    Candidates are every (tool, binding) pair. Binding 0 stands for the
    all-relevant binding, the others pass at least one distractor. Score
    is compared as (type-level Q, check flag, random), so the check only
    breaks ties between bindings the type-level value scores equally.
    A wrong binding ends the episode as a failure (no recovery in the toy).
    """
    value, mask, h = task["value"], task["start"], HORIZON
    matched = steps = 0
    while not (mask >> value.goal) & 1:
        if h <= 0:
            return "dead_end", matched, steps
        best_key, best = None, None
        for tool in value.executable(mask):
            q = value.q(mask, tool, h)
            for b in range((1 + m) ** len(tool.inputs)):
                relevant = b == 0
                flagged = relevant if rng.random() < rho else not relevant
                key = (q, flagged, rng.random())
                if best_key is None or key > best_key:
                    best_key, best = key, (tool, relevant)
        if best is None:
            return "dead_end", matched, steps
        tool, relevant = best
        matched += int(steps < len(task["plan"]) and tool is task["plan"][steps])
        steps += 1
        if not relevant:
            return "wrong_argument", matched, steps
        if rng.random() >= tool.reliability:
            return "tool_error", matched, steps
        mask |= 1 << tool.output
        h -= 1
    return "success", matched, steps


def rho_tag(rho):
    return "rho%02d" % round(rho * 10)


def main():
    t0 = time.time()
    cat_seed, tools, tasks = build_world()
    order = [tasks[e % len(tasks)] for e in range(EPISODES)]
    mean_len = sum(len(t["plan"]) for t in tasks) / len(tasks)

    sim = {r: [] for r in RHO_VALUES}
    ana = {r: [] for r in RHO_VALUES}
    argfail = {r: [] for r in RHO_VALUES}
    matched_total = steps_total = 0
    for mi, m in enumerate(M_VALUES):
        for ri, rho in enumerate(RHO_VALUES):
            rng = random.Random(1000 + 10 * mi + ri)
            counts = {"success": 0, "wrong_argument": 0, "tool_error": 0, "dead_end": 0}
            for task in order:
                outcome, matched, steps = run_episode(task, m, rho, rng)
                counts[outcome] += 1
                matched_total += matched
                steps_total += steps
            fails = EPISODES - counts["success"]
            sim[rho].append(counts["success"] / EPISODES)
            argfail[rho].append(counts["wrong_argument"] / fails if fails else 0.0)
            ana[rho].append(sum(analytic_success(t["plan"], m, rho) for t in order) / EPISODES)

    gap = max(abs(s - a) for r in RHO_VALUES for s, a in zip(sim[r], ana[r]))
    tool_match = matched_total / max(steps_total, 1)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    renderer = save_figure(os.path.join(RESULTS_DIR, "figure.png"),
                           {"m_values": M_VALUES, "rho_values": RHO_VALUES,
                            "sim": sim, "ana": ana, "argfail": argfail})

    last = len(M_VALUES) - 1
    results = {
        "n_tasks": len(tasks),
        "episodes_per_cell": EPISODES,
        "mean_plan_len": round(mean_len, 3),
        "tool_match_rate": round(tool_match, 4),
        "succ_m0_rho05": round(sim[0.5][0], 4),
    }
    for rho in RHO_VALUES:
        results["succ_m%d_%s" % (M_VALUES[last], rho_tag(rho))] = round(sim[rho][last], 4)
    results["argfail_m%d_rho05" % M_VALUES[last]] = round(argfail[0.5][last], 4)
    results["max_gap_sim_vs_analytic"] = round(gap, 4)
    results["renderer"] = "matplotlib" if renderer == "matplotlib" else "stdlib"
    with open(os.path.join(RESULTS_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("Toy illustration on synthetic data.")
    print("Inspired by Shen et al., arXiv:2611.20569. Numbers describe this toy only.")
    print("catalog seed %d: %d tools, %d dependency edges, %d tasks, mean plan length %.2f"
          % (cat_seed, len(tools), len(dependency_edges(tools)), len(tasks), mean_len))
    print("type-level value picked the planned tool in %.1f%% of decisions" % (100 * tool_match))
    print("\ntask success, simulated (analytic), by distractors m and check reliability rho")
    print(" m  | " + " | ".join("rho=%.1f       " % r for r in RHO_VALUES))
    for i, m in enumerate(M_VALUES):
        cells = ["%.3f (%.3f)" % (sim[r][i], ana[r][i]) for r in RHO_VALUES]
        print(" %d  | " % m + " | ".join(cells))
    print("\nshare of failures caused by a wrong argument (rho=0.5): "
          + ", ".join("m=%d %.2f" % (m, argfail[0.5][i]) for i, m in enumerate(M_VALUES)))
    print("max |simulated - analytic| over all cells: %.3f (sampling noise, %d episodes per cell)"
          % (gap, EPISODES))
    print("figure renderer: %s" % renderer)
    print("wrote results/results.json and results/figure.png in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
