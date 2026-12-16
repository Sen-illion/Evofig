# Released weights

The only trained parameters EvoFig depends on are the two Judge seats. Both seats
load the same adapter, so one checkpoint covers both.

| Path | What it is | Size |
| --- | --- | ---: |
| `judge-choice9b-sft-aesthetic-step-003174/adapter/` | LoRA adapter (rank 16, alpha 32) for `Qwen3.5-9B` | 111 MB |
| `judge-choice9b-sft-aesthetic-step-003174/processor/` | tokenizer, chat template, processor config | 19 MB |

`adapter_model.safetensors` is tracked with Git LFS. Clone with `git lfs install`
first, or run `git lfs pull` after cloning; otherwise the file is a 130-byte
pointer.

If LFS is unavailable, the same adapter is mirrored at
<https://anonymous-hf.com/a/vlcp5kd2fcr8/> (anonymous Hugging Face, blind-review
link). Both copies are checkpoint `step-003174`.

## Not included

- The `Qwen3.5-9B` base weights. They are 19 GB and are not redistributable here;
  download them separately and load the adapter on top.
- Earlier training steps (`step-001000` ... `step-003000`) and the other
  `choice9b-*` runs. Only the checkpoint named by the protocol is released.
- Generation models. The pipeline calls hosted models named in
  `code/configs/experiment_protocol.release.json`; no image or VLM weights are
  distributed with this repository.

## How the two seats are wired

`configs/experiment_protocol.release.json` points both `advisory_checkpoint` and
`acceptance_checkpoint` at this adapter. The advisory seat proposes a repair; the
acceptance seat decides accept or rollback. Blanking either path makes the driver
fall back to the rule-based seat and the row is stamped `judge_seats=heuristic`,
which is why a row measured with rules is not directly comparable to one measured
with the trained Judge.

## Provenance

Stage 1 used **6,543 figure pairs** across **13,174 training records**.
Each record asks which figure is worse and what defect it exhibits. A pair
can appear in multiple records, including with the figures in reversed order.

The initial run processed 10,000 records. Training resumed from that checkpoint
for the remaining 3,174 records. The name `step-003174` reflects the counter
for the resumed run, as recorded in `training_state.json`.

The earlier counts in this section described a separate historical dataset.
This correction changes only the documentation. The adapter weights are unchanged.
The training corpus and held-out evaluation manifest are not distributed here.
