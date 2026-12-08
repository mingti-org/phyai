# Local Closed-Loop Client Hooks

`policy_server_eval.sh` starts the simulator-independent Enactive policy server.
`ENACTIVE_CLIENT_BACKEND` selects an optional local client hook from this directory:

```text
clients/<simulator>.sh
```

Add a hook only when that simulator's eval client can be launched on the same
machine by a shell script. If no hook exists, `policy_server_eval.sh` starts the
server in the foreground and waits for a remote client to connect.

Required environment provided to hooks:

- `REPO_ROOT`: Enactive repository root.
- `OUT`: absolute eval output directory.
- `PORT`: policy server port.
- `GPU`: GPU id used by server and local client.
- `MODEL`: checkpoint path.
- `PROMPT`: prompt config path.
- `TARGET`: expected result count; `0` means run one full client pass.
- `IDS`: optional comma-separated episode ids.
- `HABITAT_ROOT`: optional Habitat benchmark root override for local Habitat hooks.
- `EVTBENCH_ROOT`: optional official TrackVLA checkout override for EVTBench.
- `EVTBENCH_PYTHON`: defaults to `$REPO_ROOT/.venv/bin/python` with the `evtbench` dependency group.
- `EVTBENCH_EPISODE_INDICES_FILE`: optional JSON list of global dataset indices for one shard.

Hook rules:

- Do not load the Enactive model in the client; the server owns model inference.
- Write client logs under `OUT`, usually `OUT/client.log`.
- Write simulator metrics/results in the simulator's normal format under `OUT`.
- Exit non-zero on client failure so the launcher can stop cleanly.
- Do not add placeholder hooks for remote-client backends.

Current hooks:

- `habitat.sh`: launches the local VLN-CE Habitat benchmark client.
- `evtbench.sh`: launches EVTBench STT/DT/AT through the shared online client.
- `hm3d.sh`: launches one finite HM3D ObjectNav v2 pass through the same client.
  Requires `HM3D_ROOT`, `HM3D_PYTHON`, and `TARGET=0`; `HM3D_NUM_EPISODES`
  defaults to 3 and `HM3D_SPLIT` to `val_mini`. `HM3D_MAX_STEPS` overrides
  the native step budget (default 1000); episode wall-clock timing is disabled.
  Views follow the loaded prompt; `HM3D_PROFILE` selects camera parameters.
  Under the dynamic pool it claims scheduler leases and writes attempt-scoped results;
  without the scheduler it runs one finite pass and owns result merging and failure exit codes.
  See [HM3D usage](../../../../docs/closed_loop/hm3d.md).

No hook is expected for UE/NavBench when the UE process runs remotely. Go2 live
control uses the realworld/deploy entrypoints instead of this eval hook loop.
