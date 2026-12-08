# Enactive CPU smoke fixture

`episodes.jsonl` contains three synthetic state/goal navigation examples.
`checkpoint/` is a real HuggingFace-style `EnactiveBase` checkpoint for
`enactive.modeling.models.tiny.EnactiveTiny`. It is deterministic, CPU-only, and intended to
verify installation, config resolution, registry loading, and `get_action`.

These assets are fixed wheel/CI inputs owned by `enactive.evaluation.diagnostics.smoke`, not a
public dataset, navigation benchmark, or product Golden Path. CI verifies that
the complete fixture is packaged into the wheel.
