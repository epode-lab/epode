# Checkpoint — `epode.checkpoint/1`

What a model checkpoint that leaves a trainer looks like, so that inference, evaluation and the converters to other engines can
read it without knowing which trainer wrote it.

## Layout

A checkpoint is a directory:

```
model.safetensors                      one file, or
model-00001-of-0000N.safetensors ...   shards, with
model.safetensors.index.json           {"metadata": {"total_size": bytes}, "weight_map": {tensor name: shard file}}
epode_checkpoint.json                  the manifest (below)
```

The tokenizer (`tokenizer.json`) travels with the checkpoint or is named by the model card; a checkpoint is only meaningful with
the tokenizer it was trained with.

## Weights

- **Format: safetensors.** Plain tensors, no code. A reader must not unpickle a checkpoint by default. A `.pt` training
  checkpoint (`{"model": state_dict, "step": ...}`) is an input of the converter, not a checkpoint in the sense of this
  specification; readers that accept one must load it weights-only and refuse anything else unless the user says the file is their own.
- **Names** are the names of the inference model (`epode_infer.modeling_epode`). The converter maps the training names
  (`emb.base.*` → `emb.*`) and drops what inference does not use: router load counters (`*.load`), multi-token-prediction heads
  (`mtp_*`) and the output head when it is tied to the embedding (`head.weight`).
- **Types.** Matrices are stored as trained (bfloat16 for Odyssey). Norm gains, scalars and the router are float32, as in
  training. Quantized copies (INT8, FP8, 4-bit experts) are built at load time and are never stored in a checkpoint of this
  specification; a quantized export for another engine (GGUF, a vLLM directory) is a different artefact with its own card.
- **Tied tensors** are written once each as independent copies, which is what safetensors requires.

## Model configuration

A JSON object with these keys (the values of Odyssey 15B are in `epode_infer/config_odyssey15b.json`):

| Key | Meaning |
|---|---|
| `vocab` | vocabulary size |
| `d` | width of the residual stream |
| `n_layer` | number of layers |
| `n_head`, `n_kv`, `head_dim` | query heads, key/value heads (each shared by `n_head / n_kv` query heads) and the width of one head |
| `n_dense`, `dense_ff` | the first `n_dense` layers have a dense feed-forward block of this width |
| `n_exp`, `top_k`, `exp_ff` | routed experts per mixture-of-experts layer, experts used per token, width of one expert |
| `shared_ff` | width of the shared expert every token passes through |
| `seq` | training context length in tokens |
| `window`, `global_every` | sliding-window size of the local attention layers; every `global_every`-th layer and the last one attend globally |
| `rope_theta`, `rope_theta_global` | rotary-position bases of the local and the global layers |
| `softcap` | soft cap applied to the output logits |
| `aux_alpha` | weight of the router balancing loss (training only; readers ignore it) |

A reader must refuse a configuration with a key it does not know only if the key changes the forward pass; training-only keys
are ignored.

## Manifest: `epode_checkpoint.json`

```json
{
 "schema": "epode.checkpoint/1",
 "created": "2026-12-24T00:00:00Z",
 "format": "safetensors",
 "weights": [{"file": "model.safetensors", "bytes": 1234, "sha256": "…64 hex characters…"}],
 "tensors": 412,
 "parameters": 15100000000,
 "dtypes": {"bfloat16": 300, "float32": 112},
 "config": { "vocab": 65536, "d": 3072, "…": "…" },
 "source": {"step": 38750},
 "writer": {"name": "epode-infer", "version": "0.2.0"}
}
```

- `weights` lists every weight file with its size and SHA-256. `tensors` and `parameters` count what the files hold.
- `config` is the model configuration above, or `null` when it is shipped separately. `source` is `null` or names the training
  step. Times are UTC. The manifest holds no paths and no machine names.
- An example is in [`examples/checkpoint-manifest-1.json`](examples/checkpoint-manifest-1.json); the schema is
  [`schemas/checkpoint-manifest-1.schema.json`](schemas/checkpoint-manifest-1.schema.json).

**Rules for readers.** A directory without a manifest is still a valid version-1 checkpoint (checkpoints released before the
manifest existed have none): a reader must load it, and may say that it could not be verified. A reader must refuse a manifest
whose major version it does not know. `python -m epode_infer.checkpoint verify DIR` reports missing or extra weight files, wrong
sizes and hashes, and tensor or parameter counts that differ.

**Rules for writers.** Write the weights first and the manifest last, so that a manifest never describes files that are still
being written. Record the step. Do not put optimizer state, data-loader state or anything that needs code to load into the
directory.

## Not in version 1

Optimizer and schedule state for resuming training (each trainer keeps its own format), quantized weights, adapter or delta
checkpoints, and a signature over the manifest.
