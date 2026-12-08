# Model and memory lessons

These are conditional experiment records, not ABI or model selectors. Use current canonical `model_type` and capability fields in code and checkpoints. Record the evidence date, run/checkpoint, protocol, sample count, and falsifier whenever quoting a result.

## Visual history

The reliable navigation path retains a short visual history, generation state, temporal grounding, and canonical action alignment. Changing only an und-state, pose token, temporal QKV, or current-frame path has produced local gains and regressions; such changes require matched multi-domain canaries. Training and online server inputs must contain the same committed history semantics; equal frame counts do not prove equivalent observations.

## Structured progress memory

Free-form summaries can hallucinate completed progress. Prefer structured stop readiness, remaining-distance buckets, subtask progress, and strict inference-side parsing. A memory feature is useful only when the action denoiser needs it at inference.

## Auxiliary and future-state features

A future or latent head is not evidence of policy improvement. Require the head to affect inference, then compare module-on/off and track action endpoint, turn sign, and cross-domain behavior. Common failure evidence includes a lower auxiliary loss with unchanged or worse endpoint, noisy action paths, and gains on one dataset paired with regressions on another.

## Geometry

Treat VGGT or geometry features as an auxiliary memory or teacher until a matched experiment proves otherwise. Document the weight source, token semantics, insertion point, retained visual-history path, and zero/mask/shuffle result. A geometry token that is not causally used by the action policy should not become a new family or runtime selector.

## Denoising integration

If pursuing a Motus/WAM-like direction, couple memory, future, and action tokens in the same denoising block when the hypothesis requires joint reasoning. A side head or detached latent path is insufficient evidence.
