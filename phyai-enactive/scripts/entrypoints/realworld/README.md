# Enactive Real-World / Simulator Deployment

`scripts/entrypoints/realworld` is only the low-level entrypoint layer. Prefer the unified CLI:

```bash
uv run python -m cli online server <checkpoint> --port 9998 \
  --compute-precision bf16
uv run python -m cli online client --backend go2 --server-url http://<server_ip>:9998/act
```

The implementation lives in:

| Location | Responsibility |
|---|---|
| `enactive/runtime/simulator/` | `SimulatorAdapter` server-side payload adapters and `SimulatorClient` environment drivers for Habitat, Go2, and UE |
| `enactive/runtime/client/deploy.py` | online policy-server HTTP client, live run loop, STOP handling, per-run artifacts, and client video rendering |
| `enactive/runtime/client/dashboard.py` | browser dashboard, MJPEG FPV stream, live instruction input |
| `enactive/runtime/client/fpv_overlay.py` | FPV projection of model trajectory waypoints |
| `scripts/entrypoints/realworld/deploy_client.py` | thin low-level entrypoint wired by `enactive online client` |

## Server

```bash
uv run python -m cli online server /path/to/checkpoint \
  --port 9998 \
  --cuda 0 \
  --compute-precision bf16
```

## Real Habitat + Dashboard

Run this on a host with `habitat-sim`, the Habitat benchmark checkout, and scene data:

```bash
uv run python -m cli online client --backend habitat \
  --server-url http://127.0.0.1:9998/act \
  --env-root benchmarks/Habitat-Navigation-Benchmark \
  --env-config scripts/eval/configs/vln_r2r_no_oracle.yaml \
  --output outputs/realworld/analysis/realworld_habitat_live/client_manual \
  --dashboard --dashboard-port 18080
```

The dashboard stays alive after STOP, preserves the final FPV frame, marks
`finished:true`, and starts a new run when the operator submits the next
instruction. A new instruction resets the policy-server history/summary state
but does not reset the simulator scene, so `cmd2` starts from the physical stop
pose of `cmd1`. The dashboard also has one explicit control button,
`切换场景并重置回合`: Habitat advances to a new Habitat episode/scene when possible,
UE receives an acknowledged scene-reset command through the bridge. It advances
to the next configured interactive task, or reloads the current map when only
one scene is configured, before the policy-server state is cleared.
Habitat applies two initial `look_down` actions after each episode/scene reset so
the first FPV frame starts with the camera pitched down; set
`ENACTIVE_HABITAT_INIT_LOOK_DOWN_STEPS=0` to disable or a larger integer to adjust it.
The dashboard receives the resulting `camera_pitch_deg` from the Habitat client
and uses it when projecting the model trajectory onto the FPV image. The
dashboard pitch selector offers `0/15/30` degrees and changes the Habitat camera
pitch itself, then redraws the FPV and trajectory with that same pitch.
Each run writes `client_result.json`, `client_video.mp4`, frames, updates
`summary.json`, and refreshes a run-level `client_run_video.mp4` in the output
root. Per-frame `/act` end-to-end latency is recorded as `server_e2e_ms` and
shown in the dashboard.

## Other Clients

Go2 and UE use the same runner but different simulator clients:

```bash
uv run python -m cli online client --backend go2 \
  --server-url http://<server_ip>:9998/act \
  --instruction "Walk to the kitchen and stop at the table" \
  --net-iface eth0 \
  --camera-views auto

uv run python -m cli online client --backend ue \
  --server-url http://<server_ip>:9998/act \
  --env-url http://127.0.0.1:8900 \
  --instruction "..."
```

## Shared policy tunnel and robot clients

Every backend can use the same policy tunnel. Keep it in a separate terminal:

```bash
ENACTIVE_POLICY_SSH_TARGET=<gpu-user>@<gpu-host> \
  scripts/entrypoints/realworld/start_policy_tunnel.sh
```

Then start the client. The existing AGX Cobot launcher defaults to motion after
the launcher's policy-server preflight:

```bash
scripts/entrypoints/realworld/start_agx_cobot_client.sh
```

Use its explicit opt-out for observation-only checks:

```bash
scripts/entrypoints/realworld/start_agx_cobot_client.sh --disable-motion
```

Set `ENACTIVE_POLICY_SSH_TARGET=<gpu-user>@<gpu-host>` before starting the
tunnel. It forwards local port `9998` to the remote loopback port `9998`.
Override deployment-specific values with `ENACTIVE_POLICY_LOCAL_PORT` or
`ENACTIVE_POLICY_REMOTE_PORT`.

The client defaults to `.client-env/bin/enactive`, checks the policy-server
status before starting, prints the server's actual checkpoint, uses
`action_execute_horizon=22`, and writes `outputs/deploy/agx_cobot`. Set
`ENACTIVE_EXPECTED_CHECKPOINT` to the exact checkpoint reported by the intended
server to turn checkpoint identity into a hard startup requirement.
`ENACTIVE_CLIENT_BIN`, `ENACTIVE_POLICY_SERVER_URL`,
`ENACTIVE_AGX_COBOT_OUTPUT`, `ENACTIVE_ACTION_EXECUTE_HORIZON`,
`ENACTIVE_ACTION_CHUNKING`, `ENACTIVE_RTC_STRATEGY`,
`ENACTIVE_RTC_MAX_PREFIX_STEPS`, `ENACTIVE_DASHBOARD_PORT`,
`ENACTIVE_MAX_ACT_CALLS`, and `ENACTIVE_EPISODES` override the other deployment
defaults. RTC uses the unified client switches `--action-chunking
auto|sync|rtc` and `--rtc-strategy auto|trained-prefix|training-free`; the
launcher does not restore the old `--enable-rtc` switch.

The launcher does not inject a motion flag. Both it and the underlying
`enactive online client --backend agx_cobot` command default to motion and use
`--disable-motion` as the only observation-only override.

Both scripts use non-blocking launcher locks. These prevent duplicate instances
started through the same scripts; they do not replace backend-level ownership
for callers that invoke `enactive online client` directly. The tunnel launcher
also reports an existing listener on its local port and exits without killing
or replacing that process.

ARX uses the same tunnel and public client command:

```bash
enactive online client --backend arx \
  --env-config /path/to/local_arx_robot.yaml \
  --server-url http://127.0.0.1:9998/act \
  --instruction "<task instruction>" --dashboard \
  --disable-motion --output outputs/deploy/arx_observe
```

Choose the X5 or AC One template and fill in the installed ROS overlay and topics.
Remove `--disable-motion` to publish commands. AC One uses the shared Dashboard
enable/prepare sequence; command completion does not establish physical arrival.
See [ARX X5 / AC One](../../../docs/closed_loop/arx.md) for units and execution limits.

For the interactive UE dashboard, start the local relay before Unreal Engine,
then run the same `online client` entry:

```bash
python scripts/entrypoints/realworld/ue_bridge.py --port 8900
uv run python -m cli online client --backend ue \
  --server-url http://<server_ip>:9998/act \
  --env-url http://127.0.0.1:8900 \
  --dashboard --dashboard-port 18080 \
  --output output/deploy/ue_live
```

Launch NavBench in `goal-free-exploration` mode with its eval-sim server URL
set to `http://127.0.0.1:8900`. NavBench pushes each four-view observation to
the relay and waits; the dashboard client pulls that observation, substitutes
the operator's live instruction, calls the remote policy server, and posts the
returned action chunk back to Unreal Engine. This mode has no goal position,
reference path, success rate, or SPL. While the dashboard is paused, the relay
returns a canonical zero-motion hold chunk before UE's HTTP timeout so the
first-person preview remains live without moving the agent.

Use `scripts/entrypoints/realworld/ue_live_config.json` as `-BenchConfig`.
Its task has `"interactive": true`: model STOP ends only the current dashboard
instruction. A collision stops the current motion chunk, flashes a dashboard
warning, and continues the same instruction from the last safe pose. UE and the
bridge remain available throughout. Idle bridge holds are control messages and
do not increment UE model steps or active elapsed time.

Re-render videos from an existing client output directory:

```bash
uv run python -m cli online render-videos --output output/deploy_run --fps 2.0
```
