# Argument ambiguity under a type level tool value

In a synthetic tool catalog, a value computed over tool types always picks the right tool, yet task success falls as tool outputs contain more same-type instances, and a sweep shows how reliable a state-reading argument check must be to recover it.

Inspired by Shen et al., ToolGraph as a Q-Function for Test-Time Scaling of Tool-Use Agents (arXiv:2611.20569). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/tool-value-argument-ambiguity-0569/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Number of tasks | 40 |
| Episodes simulated per setting | 400 |
| Average plan length (tool calls) | 2.025 |
| Share of decisions picking the planned tool | 1.0 |
| Success, no distractors, coin-flip check (fraction) | 0.81 |
| Success, 4 distractors, coin-flip check (fraction) | 0.0125 |
| Success, 4 distractors, check right 0.7 (fraction) | 0.1025 |
| Success, 4 distractors, check right 0.9 (fraction) | 0.365 |
| Success, 4 distractors, perfect check (fraction) | 0.77 |
| Failures from wrong argument, 4 distractors, rho 0.5 | 0.9747 |
| Largest gap, simulated vs predicted success | 0.0422 |
| Figure renderer used | stdlib |

- In this toy run, the type-level value picked the planned tool in 100.0% of decisions, so the losses came from choosing arguments, not from choosing tools.
- With a coin-flip argument check (rho 0.5), task success was 0.81 with no distractors, 0.125 with one distractor and 0.0125 with four.
- With four distractors and a coin-flip check, 0.9747 of the failures came from a wrong argument.
- With four distractors, success rose with a more reliable argument check: 0.0125 at rho 0.5, 0.1025 at rho 0.7, 0.365 at rho 0.9 and 0.77 at rho 1.0.
- Simulated success stayed close to the closed-form prediction in every cell. The largest gap was 0.0422, which fits sampling noise at 400 episodes per cell.

## Limits

- This is a toy illustration on synthetic data. It uses one random catalog (seed 0) with 18 tools and 40 tasks. It does not use the paper's data and it does not test the paper's method.
- Plans were short (mean plan length 2.025), so this run says little about how errors build up over long tool chains.
- The argument check is an abstract coin with a fixed chance of being right. It is not a real model that reads the concrete state.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
