# Durable Multi-Node Launch Contract

Apply this contract whenever starting, restarting, or reattaching to a
long-running Enactive job. Read `docs/training/distributed.md` first for the
current launcher arguments, rendezvous settings, and topology requirements.

## Launch From Persistent Supervision

- Start each node's launcher or watchdog from a persistent `tmux` pane or an
  established service supervisor. Treat a temporary command-execution or SSH
  shell as a control plane, not a process supervisor.
- Keep the repository revision, resolved configs, output directory contract,
  rendezvous values, world size, and run identity consistent across nodes.
- Archive launch-time helper scripts and the transitive files referenced by
  source manifests in durable storage. A path present in the submit host's
  `/tmp` is not a cross-node dependency contract. Verify the complete dependency
  closure on the execution host before model initialization, and preserve the
  original checksums when staging an existing frozen experiment.
- If home directories or user service definitions are shared between hosts,
  bind a central controller's service to its designated host (for example with
  systemd `ConditionHost`). Verify remote login cannot start extra copies. A
  shared file lock prevents simultaneous mutations but does not prevent repeated
  service starts, restarts, or interleaved logs on other hosts. Keep per-node
  training supervisors separate from the central controller's ownership.
- For a fresh multi-node run, start rank 0 first. Confirm exactly one rank-0
  watchdog and one `accelerate launch --machine_rank 0` parent are alive and
  waiting at rendezvous, then start the remaining ranks once each from their
  own persistent supervisors.
- Treat rendezvous waiting as expected startup state while peers are being
  launched and no fatal log exists.
- Do not use a detached child of a temporary tool shell as the only owner of a
  watchdog. If an experiment launcher backgrounds `watchdog_train.sh`, invoke
  that launcher inside the persistent supervisor so the watchdog inherits a
  durable session.

## Classify Before Restarting

- Inspect the target node for watchdogs, `accelerate` parents, trainer workers,
  current metrics, completion records, and checkpoints before invoking any
  launcher. Do not create a duplicate trainer because a monitor or pane is
  missing.
- Classify a missing-node action as one of these cases:
  1. **Pre-step-0 missing-node launch**: the peer is waiting at rendezvous, the
     target node has no trainer, completed step, or checkpoint, and its launcher
     has not run. Invoke that node's launcher once; this is still a fresh start.
  2. **Watchdog reattachment**: trainer workers are healthy and progressing but
     the watchdog is absent. Start only the watchdog through persistent
     supervision and verify that it recognizes the existing trainer.
  3. **Scratch retry or checkpoint resume**: metrics, completion records, or a
     checkpoint already exist. Use the actual artifact state and the watchdog's
     distributed checkpoint consensus; do not describe this as a harmless
     missing-node launch.
- If a watchdog disappears without its exit record while trainer workers keep
  progressing, diagnose process supervision and ownership first. Inspect
  `PID`, `PPID`, `PGID`, and `SID` before blaming rendezvous, data, or the model.
- Never let nodes independently choose different resume checkpoints or restart
  generations.

## Verify Before Handoff

Exercise supervision with a failure before source admission as well as after
training starts. Early failure receipts may lack success-only fields; bind them
to the verified scheduler identity and launch manifest rather than requiring a
successful-admission receipt to recognize failure. A running service is not
proof that terminal events are classified and handled. Report persistent mirror
errors as supervision failures.

Change monitor ownership and hold state through the configuration owner under
its transaction lock. Validate the entire proposed configuration before atomic
publication, including relationships between active jobs and manual ownership.
Do not assume independently valid flags form a valid combination. After a
change, verify a fresh successful poll and the service's exit/restart status;
retain the previous configuration and any failed transition as evidence.

While jobs remain queued, recheck requested hosts, schedulable GPU/CPU/memory,
storage admission, and projected start time. Record zero allocation separately
from zero training updates. If a pinned host is unavailable and an equivalent
placement is authorized, validate the replacement before cancelling the old
pending submission; preserve both identities and the original scientific inputs.

When a paired comparison requires both arms to run together, request their
resources atomically and verify actual allocation before loading either model.
For Slurm heterogeneous jobs, bind raw component IDs and leader/offset selectors
to live scheduler records; pending accounting output can differ from running
output. Test identity handling against the actual held submission before release.
Cancellation must identify whether it affects one component or the entire group.

Do not report a run as durable until all of these are true:

1. Each node has exactly one watchdog, one `accelerate` parent, and the expected
   number of trainer workers.
2. Watchdogs belong to persistent `tmux` or service sessions rather than only
   to temporary command sessions.
3. Each watchdog survives its full `STARTUP_WAIT` and records a later healthy
   training-process check.
4. The global step advances, logs or W&B artifacts grow, and structured
   diagnostics contain the expected data sources.
5. All nodes agree on run identity, rendezvous values, world size, and resume
   checkpoint or generation.
6. The handoff states whether the run is a fresh start, scratch retry,
   checkpoint resume, or watchdog reattachment.

When the user asks to stop live monitoring, stop only monitor-side polling.
Leave watchdogs, `accelerate` parents, trainer workers, and persistent sessions
running unless the user separately authorizes stopping the training job.
