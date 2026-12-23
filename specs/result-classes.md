# Result classes: Official, Experimental, Estimated

Every number and every curve the project publishes belongs to one of three classes. The class is shown where the number is
shown: in the column header, the caption, or a mark next to the value.

| Class | What it is | Requirements | How it is shown |
|---|---|---|---|
| **Official** | a measurement that can be repeated from the repository | a named checkpoint (step, tokens trained); a named protocol (task, sample, decoding, harness version); the full item set of that protocol; a report in which the task is `complete` ([evaluation result](evaluation-result.md)); the report or the script and raw output kept | plain |
| **Experimental** | a measurement that does not meet one of the requirements | anything measured: a subset (`--limit`), an approximate grader (no judge model where the official protocol has one), a single seed where the protocol asks for several, a task that is not complete, a checkpoint that was not kept, a run through a port or a quantized copy when the table is about the reference model | marked "experimental" or with the reason ("approximate grading", "100 items") |
| **Estimated** | a value that was not measured | the method of the estimate is written next to it | marked "estimated" in the same place as the value. **In a chart the estimated part is labelled on the chart itself**, where the curve or region is, not only in the caption; it should also look different from measured data (shading or line style) |

Rules:

1. A table or chart that mixes classes says so in its caption, and marks each value or curve that is not Official.
2. An estimate never appears in a headline comparison without its mark.
3. Comparing two models is Official only on the same items with the same protocol; the difference comes with a paired
   interval. Speed comparisons name the model, the engine, the GPU, the precision and the batch size; a comparison between two
   different models says that it is one.
4. A result moves up a class only by being measured again under the requirements, never by editing its label.

## Where the classes apply today

| Item | Class | Why |
|---|---|---|
| Base-model benchmark tables (lm-eval 0.4.13, full sets) | Official | protocol and harness named, checkpoints named |
| Chat-suite results written by `epode-eval` 0.2 and later with `result_class: official` | Official | the report says so |
| Chat-suite and frontier results published before the outcome accounting existed | Official protocol, **not re-verified** | no per-item outcome counts were kept, so a failed request would have counted as a wrong answer; re-running them with the accounting is on the roadmap |
| SimpleQA and Humanity's Last Exam exact-match grading | Experimental | approximate grading without a judge model (said in the results) |
| Odyssey 15B scores "in training" | Official for the named step; the model is not final | each row names its step and tokens |
| Canto 3.3B training loss before 108B tokens | Reconstructed (a kind of Estimated) | the pretraining log was not kept; this part is Odyssey's curve scaled to meet Canto's recorded mid-training and follows the course of the run, as the chart's note says |
| Canto 3.3B H100 hours | Estimated (upper bound) | derived from the schedule, not from logs |
| Training FLOPs of public models in compute charts | Estimated | 6 × active parameters × tokens |
| Decode speed against Qwen2.5-7B | Official measurement of a **different-model** comparison | it measures model and engine together; the same-model comparison (Odyssey in this engine against Odyssey in vLLM) is the engine result |
