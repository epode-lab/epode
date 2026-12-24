# Tools

The pipeline check that used to live here (`smoke/`) is now [Tiny Epode](../tiny/README.md) (`make tiny`).

| Folder | Contents |
|---|---|
| [`fastmoe/`](fastmoe) | serving benchmarks of Saga 7B: grouped-GEMM MoE kernels, `vllm bench serve` aggregation, per-item comparison of two runs |
| [`vllm_epode/`](vllm_epode) | Saga 7B as an out-of-tree vLLM model (vLLM 0.20), checkpoint conversion and a parity check against the Hugging Face port |
