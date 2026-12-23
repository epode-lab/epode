# Odyssey experiments

Studies run beside the main training. Each folder keeps its code, configurations and, where small, its results.

| Folder | Question |
|---|---|
| [`architecture_search/`](architecture_search) | Which width, depth and expert shape for the flagship? Proxy grids at equal tokens and equal compute, with stability gates |
| [`throughput/`](throughput) | Where does training time go? GEMM shapes in BF16, FP8 and NVFP4, expert weight gradients, MFU accounting |
| [`format_1m/`](format_1m) | Do a 1M-token batch and a small slice of formatted data help, without leaking format into the base model? |
| [`layer_redundancy/`](layer_redundancy) | Which layers and experts can be removed? Single- and multi-layer ablations against similarity metrics |
| [`expert_transplant/`](expert_transplant) | Can experts from another model be grafted into an Epode MoE layer? Layer matching by CKA, step-0 equivalence gates |
| [`saga_expansion/`](saga_expansion) | Growing Saga 7B into a larger model with an exact step-0 equivalence check |
| [`autoopt/`](autoopt) | Automated search for inference and RL configurations, compared item by item |

Scripts here are the ones the runs used. Paths point at the training machines' work folders, so treat them as a precise record of what was done and edit the paths before running anything.
