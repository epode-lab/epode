# Inference API — `epode.inference-api/1`

The HTTP interface between a server that runs an Epode model and its clients (`epode-eval`, `epode-agent`, or any OpenAI
client). It is a subset of the OpenAI API, with the extensions and limits written out, because "OpenAI-compatible" alone does
not say whether a request field is honoured, ignored or refused.

**Rule 1: nothing asked for is dropped silently.** A server implements a field, or refuses the request with status 400. The one
exception is the list of fields under "Ignored" below, which change nothing about the text that comes back.

## Endpoints

| | |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `GET /metrics` | counters of the server (requests, errors, batches, latency and time-to-first-token percentiles, tokens per second); its fields are not part of the frozen interface |
| `GET /v1/models` | `{"object": "list", "data": [{"id": NAME, "object": "model", "owned_by": "epode"}]}` |
| `POST /v1/completions` | text completion of `prompt` (a string or a list of strings) |
| `POST /v1/chat/completions` | chat completion of `messages` |

## Request fields

| Field | Endpoint | Behaviour |
|---|---|---|
| `model` | both | accepted; a server that holds one model answers with that model |
| `max_tokens` (`max_completion_tokens` for chat) | both | an integer (not a boolean, fraction or string) from 1 to the server's cap; default 256, or the cap if it is lower |
| `temperature`, `top_p`, `frequency_penalty`, `presence_penalty`, `seed`, `stop` (at most 4 strings) | both | as in the OpenAI API; `temperature` 0 is greedy |
| `stream` | both | server-sent events, `data: {chunk}` lines ending with `data: [DONE]`; one prompt per request |
| `top_k`, `min_p`, `repetition_penalty`, `no_repeat_ngram_size`, `dry_multiplier` | both | **extension**: sampling controls |
| `stop_token_ids` | both | **extension**: at most 16 token ids that end the text like the end token; the token is not part of the text. Chat models whose end-of-turn token differs from the tokenizer's end token need it (Odyssey chat: `[9, 0, 4]`) |
| `messages` | chat | roles `system`, `user`, `assistant`, `tool`. Content is a string or a list of text parts. An assistant message may have `tool_calls` and then `content` may be `null` |
| `tools` | chat | a list of `{"type": "function", "function": {"name", "description", "parameters"}}` |
| `tool_choice` | chat | `"auto"` (default) or `"none"` (the tools are not shown and no call is read) |
| `tool_choice: "required"` or a named function | chat | **refused (400)**: the server cannot force a call |
| `n` > 1, `logprobs`, `top_logprobs`, `response_format` other than text | both | **refused (400)** |
| **Ignored**: `user`, `stream_options`, `parallel_tool_calls`, `metadata`, and fields the server does not know | both | accepted without effect |

A client must not rely on an unknown field being honoured: it has to appear in this table first.

## Tool calling

The convention is the Hermes one the Epode chat models are trained on (the training renderer, the Jinja chat template of the
released models and the server produce the same text; a test compares the last two).

- The function signatures are written into the system block, after the system prompt if there is one:

  ```
  # Tools

  You may call one or more functions to assist with the user query.

  You are provided with function signatures within <tools></tools> XML tags:
  <tools>
  {"type": "function", "function": {...}}
  </tools>

  For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
  <tool_call>
  {"name": <function-name>, "arguments": <args-json-object>}
  </tool_call>
  ```

- An assistant message with `tool_calls` is its text followed by one `<tool_call>` block per call. Consecutive `tool`
  messages become one user turn of `<tool_response>` blocks.
- **Reply.** When the request offered tools and the reply holds `<tool_call>` blocks that are all JSON objects with a string
  `name` and an object `arguments`, the response message has `tool_calls`
  (`{"id": "call_…", "type": "function", "function": {"name", "arguments": JSON string}}`), `content` is the text outside the
  blocks or `null`, and `finish_reason` is `"tool_calls"`.
- **A call the server cannot read** (invalid JSON, arguments that are not an object, a block left open) is not repaired and
  not dropped: the reply comes back as `content`, unchanged, with no `tool_calls`. The client decides what to do with it.
- The server does not constrain decoding. Whether a model calls a tool is a property of the model.
- With tools in the request, a streamed reply is generated whole and then sent: content first, then one `tool_calls` delta
  with complete calls, then the chunk with the finish reason.

## Responses

- `choices[i].finish_reason` is `"stop"` (end token, stop token or stop string), `"length"` (the token limit) or
  `"tool_calls"`.
- `usage` has `prompt_tokens`, `completion_tokens` and `total_tokens`.
- `GET /v1/models` lists the served model. epode-inference adds `checkpoint: {"schema", "sha256": [...]}` when the weights were
  loaded from a folder whose `epode_checkpoint.json` they were checked against, so that a client can name the weights that
  answered. Nothing is listed when they were not checked.
- Errors are `{"error": {"message", "type"}}` with status 400 (`invalid_request_error`: the message names the field), 404,
  500 (`server_error`: the message is the exception type; no traceback leaves the server), 503 (the server admits no more
  requests at the moment; `Retry-After` says when to try again) or 504 (the request waited longer than the server's request
  timeout; if it had not started, it was not generated).

## What clients must do

- Treat a transport failure, a time-out and a 5xx as "no answer", never as an empty answer. `epode-eval` records them as
  `server_error` and `timeout` (see the [evaluation result](evaluation-result.md)); `epode-agent` ends the run with
  `stopped: "error"` and counts it apart from failed tasks.
- Do not retry a 400, 401, 403, 404 or 422. Retry a 503 after `Retry-After`.
- Send `stop_token_ids` (or use a server configured with them) for chat models that need them.

## Serving limits of `epode-inference` (not part of the interface)

One generation runs at a time; concurrent requests that are not streamed and carry no seed are batched, and a seeded request
always runs alone so that its result does not depend on other requests. The server listens on 127.0.0.1 unless told otherwise
and has no authentication of its own. Other servers of the same API (vLLM with the Epode plugin) may differ here.

At most `--max-pending` requests (default 64) are admitted at once, waiting or generating; one more is refused at once with 503
instead of queueing without bound. A request may wait `--request-timeout` seconds (default 600) for its result. After that it
gets 504; if it had not started, it is dropped before generation, and if it had, its batch finishes. A client that disconnects is
not detected while its request is generating. Batching is per request (a batch is formed when the model is free and runs to its
end), not continuous batching.

## Checked by

`epode-inference`: `tests/test_server.py` (shapes, streaming, validation), `tests/test_server_tools.py` (tool conversations,
parsing, refusals, stop tokens), `tests/test_server_limits.py` (default budget under the cap, integer budgets, 503 over the
admission limit, 504 and no generation after the timeout) and `tests/integration/test_tool_call_across_repos.py` (the agent harness completes one tool
call and the evaluation backend scores the same call, against one server, on CPU).
