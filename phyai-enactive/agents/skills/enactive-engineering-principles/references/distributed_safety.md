# Distributed and multi-GPU safety

All ranks must resolve the same model/data/runtime/config contract and compatible checkpoint metadata. Rank-local files, ports, temporary paths, and diagnostics must be scoped by run and rank; do not hard-code hosts, GPUs, HCA devices, or absolute paths.

Use the repository launcher, preserve rendezvous settings, and make restart/resume explicit. Use the existing watchdog for requested supervision or auto-resume; do not start it for a short check. Validate gradient coverage, DDP/FSDP parameter ownership, checkpoint sidecars, and world-size-sensitive state before a long run.

Changes to distributed launch, sharding, optimizer state, collective ordering, or distributed save/resume require a dry run and a small multi-process smoke, using multiple GPUs for GPU-specific behavior. Documentation, naming, and metadata-only changes do not by themselves require a GPU run. If the required hardware or environment is unavailable, run the applicable static/configuration checks and report the distributed behavior as unverified.

Do not create a second launch script when the CLI, environment, or deployment configuration can express the variation. Record the resolved command, environment contract, output root, and recovery point with the run.
