[![make.fun · u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/TvvT0712-nb/knapsack-blitz/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/TvvT0712-nb/knapsack-blitz/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

# 0/1 Knapsack Blitz — exact solver

Built for the [make.fun bounty](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313).

`main.py` (Python 3.13, standard library only) reads a batch of 0/1 knapsack
instances from `$MAKEFUN_INPUT_DIR/<id>.in` and writes the exact optimal
value per case to `$MAKEFUN_OUTPUT_DIR/<id>.out`.

Per case it picks the cheapest exact method the case's bound allows:

- all usable items fit → their total value;
- capacity DP when `n * W <= 2,000,000` (plain loop for small `W`,
  list-comprehension form for large `W`);
- value DP when `n * total_value <= 2,000,000`;
- Pareto frontier of non-dominated (weight, value) pairs, with an abort
  that falls back to a DP or meet-in-the-middle when the frontier grows;
- meet-in-the-middle when `n <= 30` and no DP is cheap;
- same-weight reduction: for each weight, only the `W // weight`
  highest-value items can appear in an optimum.

Deterministic: same input bytes → same output bytes. No network, no
randomness, no wall-clock use.
