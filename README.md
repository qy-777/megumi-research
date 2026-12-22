# MEGUMI Research

Paired simulations for two computational working papers, version 0.5. These are model results awaiting peer review. This release covers the data and computational sources. The manuscripts remain under numerical review.

[Download the complete replication archive](https://github.com/qy-777/megumi-research/releases/download/replication-v0.5.0/megumi-replication-v0.5.0.zip) · [Results](results.json) · [Checksums](SHA256SUMS) · [中文](README.zh-CN.md) · [Framework](https://github.com/qy-777/megumi)

## Recompute on a CPU

Extract the archive, open a terminal in the directory containing reproduce.py and run Python 3.10 or newer. Tested with CPython 3.13.12 and the standard library.

```sh
python -I reproduce.py > local-results.json
```

The script checks SHA-256, shard structure, world IDs, group size and finite values. Compare the JSON numerically with results.json. Last digits can vary across Python versions. Each series contains 4,096 worlds, 16 rounds and 8 shards per round. Rows represent world-level simulation summaries. Average over rounds within a world before comparing policies. IDs are local to each series. Group sizes split the 4,096 worlds. Different series must not be joined on ID alone.

## 001 · When More Accurate Agents Make Worse Collective Decisions

For 256 agents, bandit feedback with a 3% floor raises average individual accuracy by 0.511 percentage points and collective error by 0.988 points. Full feedback with regret matching lowers collective error by 1.616 points. See a1a2 / 256 / f1 and f0. Joint shares use strict increases above 0.2 and 0.5 points respectively, evaluated using decimal differences. Normal intervals use the standard error across world means.

The pooled policy interaction is 2.622 points, computed as 100 times the sum of b2_01 and b2_10 minus b2_00 and b2_11 inside the same parentheses. In p1r, rb denotes collective error, mq individual accuracy, dg4 the gaming share. Arms 0 through 4 are baseline, accuracy penalty, collective incentives, adapted minority bonus and bonus with cheap dissent.

## 002 · Capability Visibility, Opportunity-Cost Routing, and Persistent Role Drift in Multi-Agent Organizations

In p2r, compare mean welfare nw3 with both nw1 and nw2 using exact decimal sums per world. Joint routing wins strictly in 2,827 of 4,096 worlds. Arms 1, 2 and 3 represent capability routing, no planner routing and joint routing. Multiply hs and ac by 100 for solved orders and accidents per 100 periods. In the separate c32 series, t28 and t30 measure capped recovery with and without retained peer habits, c28 and c30 give censoring fractions. The p2r turnover comparison uses tt_rep and tt_res.

## Data and run parameters

| CSV prefix | Computational source | Seed offset | Purpose |
|---|---|---:|---|
| v3/a1a2 | v3_a1a2.cu | 9000 | Feedback and learning |
| v3/b1b2 | v3_b1b2.cu | 9500 | Decision and evaluation |
| v3/c1c2 | v3_c1c2.cu | 9900 | Earlier routing specification |
| v5/a1_2x2 | v5_a1_2x2.cu | 12000 | Learning controls |
| v5/c32 | v5_c1c2_full32.cu | 13000 | Turnover interventions |
| final_riv/p1r | final_p1_rivals.cu | 14000 | Incentive comparisons |
| final_riv/p2r | final_p2_rivals.cu | 15000 | Autonomous requesters |

For filenames ending in _rR_sS.csv, R runs from 1 through 16 and S from 0 through 7. The original executables received S, 8, an output filename, 4096 and offset + R in that order. The standalone CUDA implementations follow the MEGUMI framework. They do not invoke the public SDK. Source hashes matched both compute hosts. Binary builds and GPU reruns have not been independently validated. Per-period trajectories are outside this deposit.

## Numerical review

Use results.json for data-derived values. Some draft numbers differ. For example, the 256-agent full-feedback exponential-weights effect from a1_2x2/l1 is +0.945 pp versus +0.950 in the draft. Joint routing yields 3.15184 accidents per 100 periods versus 3.16 in the draft. The c30 censoring rate is 0.4303% versus 0.44%. Display rounding and aggregation order are under review. No claim of exact reproduction of every figure or interval is made.

Cite MEGUMI Research, replication-v0.5.0, with the series name and release URL. No additional reuse license is granted in this snapshot.
