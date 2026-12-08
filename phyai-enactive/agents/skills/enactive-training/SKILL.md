---
name: enactive-training
description: Start, resume, monitor, and diagnose Enactive training runs, or profile distributed training throughput and memory for changes to FSDP sharding, activation checkpointing, or gradient synchronization.
---

# Enactive Training

Choose the workflow for the task. Use both when a performance comparison also needs launch supervision or run-health checks.

## Run monitoring and post-training report

For durable launches and restarts, tmux or W&B supervision, checkpoint health, and loss or gradient spikes, follow the [monitoring workflow](monitoring.md).

For diagnostics JSONL, monitoring cadence, and spike triage, read [monitoring_protocol.md](references/monitoring_protocol.md).

After a formal training run finishes (`training_complete.json` validated), generate a comprehensive, beginner-friendly PDF training and open-loop evaluation report following [post_training_pdf_report.md](references/post_training_pdf_report.md).

## Distributed performance

To compare optimizer-step throughput, peak memory, and numerical results against a matched training baseline, follow the [distributed performance workflow](distributed_performance.md).
