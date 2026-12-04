> Historical evidence for the retained deployment and the original portable
> package. This draft adds source qualification and explicit build options;
> neither change has been GPU-requalified here. Current-main full-model
> integration remains blocked. See `README.md` and `UPSTREAM_REVIEW.json`.

# Validation and result interpretation

The source package is an explicit, single-engine PI0.5 Orin backend. It is
prepared for draft review against the supplied PhyAI source snapshot. That
snapshot contains no Git metadata, so a target-repository commit is not
invented. Use the migration report and the source-baseline hashes in the PR
preparation package before applying it to a different checkout.

## Frozen retained implementation: performance

2026-12-02, AGX Orin SM87, same LIBERO source checkpoint and device image,
noise and token inputs; batch 1, two cameras, chunk 10, ten denoising steps.
Text length is explicitly fixed to 16 or 48 active tokens (including an EOS
suffix), giving M528 or M560. These are performance fixtures, not new task
scores. Each case has three independent, interleaved process runs with 50
warmups and 50 synchronized wall-time samples per shape/phase. No profiler
is attached to these timings; measured GPU frequency is 1300.5 MHz.

| Implementation | ViT precision | M528 P50 | M560 P50 |
| --- | --- | ---: | ---: |
| PhyAI aligned ablation | BF16 | 105.044 ms | 106.079 ms |
| FlashRT aligned comparison | BF16 | 123.848 ms | 124.961 ms |
| PhyAI retained | attention BF16 / MLP INT8 | 98.696 ms | 100.134 ms |

Caching projected visual features removes the complete vision tower,
final vision normalization and multimodal projector. Outputs are checked
bit-for-bit against full inference within each implementation. Necessary
packing and feature copies remain.

| Cached-vision diagnostic | M528 P50 | M560 P50 |
| --- | ---: | ---: |
| PhyAI BF16-ViT source | 80.338 ms | 81.312 ms |
| FlashRT BF16-ViT source | 99.792 ms | 100.829 ms |

The diagnostic is not new-frame full-model latency. Matching checkpoint,
shape and ViT dtype does not make all model math equivalent: FlashRT retains
its original INT8 gating, encoder norm fold and final-layer pruning. No task
quality equivalence or universal speed advantage is asserted.

Three node-level Nsight Systems traces also cover full/cached × M528/M560
with five tagged replays per case. They are diagnostics, never substituted
for unprofiled P50. In M528 full traces, prefix kernel sums are 48.231 ms
(PhyAI) and 65.282 ms (FlashRT); expert sums are 29.726 and 34.548 ms. Different
kernel counts or graph-launch counts alone do not establish the cause.

## Frozen retained implementation: accuracy

2026-11-30 comprehensive validation uses LIBERO-10 task0–9 × init30–39,
100 paired formal episodes per model, two cameras, chunk10, ten denoising
steps, seed7, 20Hz simulation, synchronous whole-action chunks and a maximum
of 520 environment steps. No RTC guidance is used.

- Retained INT8 implementation: **91/100**.
- Independent full-BF16 reference: **94/100**.
- Paired outcomes: 87 joint successes, two joint failures, seven added
  failures and four recovered conditions for INT8.
- On 5,631 fresh observations, the latest fusion and its same-quantization
  predecessor produce bit-identical raw and postprocessed actions.
- Active-seven-dimension action cosine: mean **0.99820021**, minimum
  **0.36669346**. Predicted gripper-sign differences versus BF16 are
  **63/56,310** slots (executed slots: **62/55,451**).
- Fixed 150-observation Graph/eager regression, fallback M624/M712 and
  cross-bucket A/B/A checks pass.

These results establish measured fusion fidelity on covered inputs. They
are not a claim of lossless INT8 or all-task equivalence. An older 99/100
score used init10–19 and is not mixed with the new score. No new success-loss
allowance or numerical threshold is introduced.

## Portable-source migration

The PR preparation artifact includes a new compilation and migration check
against the frozen retained implementation. Its actual result is attached
separately as `MIGRATION_VALIDATION.json`. It must report PASS before this
source reorganization is described as verified. The migration reruns 150
fixed observations with both Graph and eager, M624/M712 fallback and input
A/B/A, and independently matches text/expert and visual weight-code/scale
fingerprints. No new closed-loop score is inferred from that replay.

Historical performance values above stay attributed to the frozen retained
implementation. Short migration timings are smoke evidence only. Run the
example timing command in the target checkout before claiming performance
for a different source base or toolchain.

Portable migration completed on 2026-12-02: all 11 native libraries compiled;
150 Graph and 150 eager raw/postprocessed outputs matched the retained
version bit-for-bit. M624/M712, A/B/A and all quantized weight/scale hashes
passed. Both public CLI modes ran successfully. Three standalone GPU
operator tests also passed against independent CPU references and Graph
input updates. See `MIGRATION_VALIDATION.json` for the exact scope.
