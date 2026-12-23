# Odyssey training

| Folder | Contents |
|---|---|
| [`stack/`](stack) | the training stack: trainer, fused MoE routing and expert kernels (Triton), proxy runs and their analysis |
| [`core/`](core) | reels and mixes, chat-format slice for mid-training, near-duplicate detection, checkpoint merging, non-regression gate, NVFP4 linear layers |
| [`patches/`](patches) | the diffs that turned the earlier trainer into the current one |
| [`checks/`](checks) | pre-flight checks: chat tokens, embedding rows, tokenizer and Hugging Face export, end-of-text tokens in the reels, recipe |
| [`router_bias/`](router_bias) | the router load-balancing fix: replaying rows from the live run, A/B against the original sign rule, the production entry point |
| [`mix_switch/`](mix_switch) | data-mix changes at steps 16,000 and 30,500 (the mix files before and after) |
| [`logn_attention/`](logn_attention) | length-dependent attention scaling for the global layers, with its test |
| [`single_gpu/`](single_gpu) | evaluation export of a single-process checkpoint |

Scripts here are the ones the runs used. Paths point at the training machines' work folders, so treat them as a precise record of what was done and edit the paths before running anything.
