# Codex Agent High Policy

中文设计文档与配图见
`docs/architecture/codex_agent_high_policy.md`。

`codex_agent` is the Enactive adaptation of the Qwen-RobotNav high-level agent pattern. It keeps a
source-indexed evidence notebook, can recall stored keyframes through Responses API function
calls, and dispatches one bounded natural-language segment at a time to the trained Enactive low
policy.

## Enactive model contract

The remote planner does not control tensor shapes or raw frame indices. The local runtime keeps
the current checkpoint contract authoritative:

- exactly 10 front-camera temporal frames for the understander;
- current front/left/right/rear views only when the client supplies every configured view;
- checkpoint-local `video_vit`, relative pose, history-action, and h16 trajectory settings;
- only named history profiles derived from the checkpoint's trained sampling mixture.

For the current mixed checkpoint, the possible names are `checkpoint_mixed`, `route_coverage`,
`recent_context`, `sparse_replan`, `global_recall`, and `frame_curve` when their corresponding
samplers exist in metadata. `sparse_replan` is rejected unless the client supplied dense
intermediate history. Unknown names fall back to the server-owned default. Raw sampling JSON and
raw indices returned by the API are never trusted.

The high-level segment instruction is used only for the current low-policy prompt. The original
episode instruction remains the identity used by `HistoryBuffer`, so replanning cannot reset the
visual/action history.

## Function tools

Each planner turn is a bounded Responses API tool loop:

- `write_notebook`: records observations with source keyframe IDs;
- `recall_keyframes`: loads stored images when the compact notebook is insufficient;
- `navigate_enactive`: chooses a short Enactive instruction, task-mode metadata, and a named history
  profile;
- `finish_navigation`: proposes completion with confidence and current visual evidence.

`finish_navigation` is only converted to `request_stop` when confidence exceeds the configured
threshold and at least one cited keyframe is visible in the current planner turn. The existing
Enactive stop gate remains authoritative after that proposal.

## Segment lifecycle

The local online lifecycle, not Codex, decides when an active navigation segment has ended. A
planner request may carry `segment_outcome` with the following normalized fields:

```json
{
  "segment_id": 3,
  "status": "completed",
  "reason": "low_policy_stop",
  "source": "low_policy",
  "start_step": 12,
  "end_step": 19,
  "action_calls": 3,
  "metrics": {},
  "event_id": "opaque-replan-token"
}
```

The runtime terminates a segment on a low-policy local STOP, an explicit blocked/collision event,
segment-local stagnation, or the physical action-response limit. Completing one h16 chunk is not
terminal by itself. A local STOP ends only the current segment; only `finish_navigation` proposes
episode STOP through the existing stop gate.

`status`, `reason`, and `source` are authoritative runtime facts. The semantic `outcome` written
through `write_notebook` remains useful for task reasoning, but it cannot replace or contradict
those local termination fields. Both views are saved in `SegmentEvidence`: semantic assessment
under `outcome`, and lifecycle facts under the `termination_*` fields. Lifecycle objects may be
passed directly when they provide `to_dict()`; legacy payloads using `metadata` instead of
`metrics` are normalized to the same record.

After a completed segment, an API failure never revives the cached instruction from that segment.
The active segment remains pending so the local scheduler can retry planning without losing its
completion event. The older fallback behavior remains available only while the cached segment is
still active. If `finish_navigation` lacks enough current evidence or confidence, it creates a new
`verification` segment with a new `segment_id`; it is not continuation of the completed segment.
An accepted finish proposal also creates a fresh stop-attempt segment until the local stop gate
actually confirms episode STOP; fallback motion remains owned and counted by that segment.
While a completed segment is pending, the server returns a control-only replan response and does
not dispatch low-policy motion.

## Start a server

The client reads `ENACTIVE_SIM_HIGH_POLICY_API_KEY`, then `OPENAI_API_KEY`, then the API key in
`~/.codex/auth.json`. Endpoint/model defaults come from the Codex config; non-secret overrides live
in the High Policy YAML. API keys are rejected from YAML.

```bash
enactive online server output/<run>/checkpoint-XXXXX \
  --high-policy-config scripts/configs/high_policy/navigation__codex_agent.yaml \
  --port 9998 \
  --cuda 0
```

Useful settings:

| YAML field | Default | Meaning |
|---|---:|---|
| `scheduler` | `segment` for Codex Agent | `segment`, or `env_steps` / `act_calls` |
| `segment_max_action_calls` | `20` | Maximum physical action responses in one segment |
| `segment_stagnation_action_calls` | `3` | Consecutive no-progress responses before replanning; `0` disables |
| `codex_agent.model` | Codex config model | Responses API model |
| `codex_client.responses_base_url` | Codex config OpenAI base URL | Provider base URL |
| `codex_client.responses_url` | derived `/v1/responses` | Full endpoint override |
| `codex_agent.max_images` | `13` | Maximum images sent per API round |
| `codex_agent.max_tool_rounds` | `4` | Bounded tool-loop rounds |
| `codex_agent.stop_min_confidence` | `0.85` | Local completion threshold |
| `codex_agent.failure_cooldown_calls` | `2` | Planner calls skipped after failure |
| `codex_agent.fallback_ttl_calls` | `2` | Cached non-stop segment reuse limit |
| `codex_agent.persistent_notebook` | empty | Optional cross-episode JSON memory |

With `codex_agent.strict: false`, API errors fail open to the low policy. A cached segment may be reused briefly
only while it remains active; cached or failed calls are never allowed to request STOP.
Segment scheduling is intentionally rejected when DAgger collection is enabled; use
`env_steps` or `act_calls` scheduler for DAgger runs until teacher/segment transitions share one
explicit lifecycle contract. GT/oracle low-policy modes are also rejected because they ignore the
natural-language segment issued by the high policy.

## Deterministic replay

Set `codex_agent.response_path` to a file containing a JSON response object, a list of response
objects, or `{"responses": [...]}`. This bypasses the network and is the recommended integration
test path. Per-step requests, schemas, responses, keyframes, and `notebook.json` are written under
`<debug_dir>/high_policy/codex_agent/<episode>/`.
