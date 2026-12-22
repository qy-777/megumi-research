# MEGUMI 24h v3 and Refinement Ceiling v1.0

[Release and checksums](https://github.com/qy-777/megumi-research/releases/tag/experiments-2026-12-22) · [实验总整理](MEGUMI_2026_MASTER_SUMMARY.md)

| Archive | CSV files | Data rows | Source |
|---|---:|---:|---|
| [24h v3](https://github.com/qy-777/megumi-research/releases/download/experiments-2026-12-22/megumi_24h_v3.zip) | 6,336 | 51,904,512 | [Worker](24h_v3/worker_v3.py) and [kernels](24h_v3/kernels) |
| [Refinement Ceiling](https://github.com/qy-777/megumi-research/releases/download/experiments-2026-12-22/megumi_refceil_v1.zip) | 96 | 262,144 | [Worker, kernel and aggregation](refceil_v1) |

Extract both archives into the same directory. Run `sha256sum -c csv-sha256.txt` there with the [CSV manifest](csv-sha256.txt). Each CSV contains world-level statistics aggregated across simulation runs. The files preserve the original precision. World ranges in filenames exclude the upper endpoint.

24h v3 covers 11 packs, 9 problems and 8 structures. Each pack uses a separate band of world IDs. Within each band, the first 2,048 worlds are development, the next 1,024 validation and the final 1,024 test. Each world has 8 policies and 2 response settings. Interpret metric columns using the corresponding kernel.

Refinement Ceiling covers P0a through P0d, each with 8 scenarios and 512 worlds per scenario. World IDs restart in each scenario. Each world has 16 configurations. The development, validation and test splits contain 256, 128 and 128 worlds respectively. To recompute the [test means](refceil_v1/refceil-test.json), extract the Refinement Ceiling ZIP into your home directory and run `python docs/refceil_v1/agg_refceil.py` from the repository. Each output array lists net_u, init_ok, final_ok, net_salvage, budget_used, aux and the observation count.

Both archives are separate from the [v0.6 paper supplements](papers_v06). Validation covered source and CSV hashes, expected file names, row counts and ordered world/configuration keys. No GPU rerun was performed.
