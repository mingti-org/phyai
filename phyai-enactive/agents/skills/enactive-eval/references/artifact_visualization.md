# Enactive Evaluation Artifact Visualizer

Use this skill for a complete local visualization workflow. The required user input is an artifact path. The workflow is reversible and must leave evidence of the selected root, listening endpoint, and health response.

## Workflow

1. Resolve the input with `realpath`. Report the resolved path and state that browser-incompatible MP4 files inside the selected scope will be atomically replaced with H.264 versions.
2. Resolve the repository with `git rev-parse --show-toplevel` from the checkout or an explicit repository path. Do not infer the repository from the installed skill directory or the current directory.
3. Choose an unused loopback port, starting at `18081`, and use tmux session `enactive-eval-viz-<port>`. Never bind to `0.0.0.0`.
4. Run the canonical tool from the repository:

   ```bash
   .venv/bin/enactive tool run eval/serve_debug_artifacts.py -- \
     <artifact-path> --host 127.0.0.1 --port <port>
   ```

   It detects NavBench, Habitat, or DAgger closed-loop layouts and repairs selected episode videos before serving. Do not run a separate transcoder.
5. Wait for `http://127.0.0.1:<port>/api/health`. Inspect the tmux pane on failure. Verify that `source` equals the resolved artifact path and that the episode count is nonzero.
6. Return the session, health check, tunnel, browser URL, and stop command:

   ```text
   tmux session: enactive-eval-viz-<port>
   Linux check:  curl http://127.0.0.1:<port>/api/health
   Local tunnel: ssh -N -L <port>:127.0.0.1:<port> <same-linux-host-used-for-login>
   Browser:      http://127.0.0.1:<port>
   Stop:         tmux kill-session -t enactive-eval-viz-<port>
   ```

## Scope and safety

Accept a NavBench task or run root, Habitat/DAgger closed-loop run, `enactive_server_snapshots/`, or one artifact group such as `canonical/`. Prefer the exact run root named by the user so paired reference and executed trajectories remain scoped. Do not pass `dagger_samples/` to the browser; it is replay JSONL for `enactive dagger inspect`. Do not mix experiment roots or delete user artifacts. If a session or port belongs to another process, choose another one; restart only the matching visualizer session.
