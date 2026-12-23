# Tools

| Folder | Contents |
|---|---|
| [`smoke/`](smoke) | `make smoke`: the whole stack on a tiny model on CPU in about a minute: train, convert and verify the checkpoint, serve it with epode-inference, evaluate two tasks with epode-eval, run one epode-agent task, check the written files against [`specs/`](../specs) |
| [`fastmoe/`](fastmoe) | serving benchmarks of Saga 7B: grouped-GEMM MoE kernels, `vllm bench serve` aggregation, per-item comparison of two runs |
| [`vllm_epode/`](vllm_epode) | Saga 7B as an out-of-tree vLLM model (vLLM 0.20), checkpoint conversion and a parity check against the Hugging Face port |
