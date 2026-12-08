# Enactive Agent Instructions

This file is the project-wide operating contract for coding agents. User instructions take precedence over this file and over any skill. When instructions conflict, follow the higher-priority instruction and continue with the authorized work.

## Work Style

- Treat an action request such as "can you", "I want to", or "help me" as authorization to do the work. Inspect the repository, implement the change, and verify it before reporting completion; do not stop at a plan or a capability acknowledgement.
- Make reasonable assumptions for routine gaps. Ask a focused question only when the answer would materially change the result or an irreversible external action needs final approval. Prepare the concrete, reviewable result before asking for that approval.
- Keep working through long tasks and incorporate user steering without losing the original objective. Do not add unsolicited warnings, approval gates, or compliance checklists.
- When independent work can run in parallel, delegate it to a subagent and keep messages legible. Use delegation when it saves time or improves review quality, not as ceremony.
- Keep `kinerecon/main` and `kinerecon/dev/dinov3` contributions and source histories out of `master`. This also applies to branches that would reintroduce their commits through shared ancestry, including `kinerecon/stage3/dinov3`; preserve unrelated contributions independently.

## Instructions and Skills

- Read applicable `AGENTS.md` files and skills before editing. Audit them for contradictory, stale, or overly broad instructions that could block the task.
- Use `agents/skills/<name>/SKILL.md` as the source of domain procedures. Apply only the skills relevant to the task; do not turn a domain rule into a global default without evidence.
- If a skill causes a pause, permission request, or change of direction, identify the exact skill and instruction in the report.

Select skills by intent. Use `enactive-cli` for CLI, configuration and runtime commands and `enactive-engineering-principles` for architecture or Python changes. Use `enactive-docs` for public-contract audits, documentation organization and MkDocs visual design. Use `enactive-training` for training health, distributed throughput and memory experiments. Use `enactive-eval` for fixed checkpoint comparisons and serving evaluation artifacts. Use `enactive-experiment-lessons` for model or experiment design. A task can use more than one skill.

For kernel implementation and numerical parity, use `enactive-kda` and `kernel-triton-writing`. For Nsight Systems (`nsys`) timelines and NCCL overlap, use `perf-nsight-systems`. For Nsight Compute (`ncu`) kernel reports, consult `ncu-report-skill`. For PyTorch profiler traces, CUDA memory snapshots or `torch.compile` graph breaks, use `profile-model`, `analyze-memory-snapshot` and `debug-graph-breaks`.

### Environment ownership

- Python packages required by Enactive code, including simulator and RL integrations, belong in the repository `.venv` and are declared in `pyproject.toml` dependency groups.
- Keep optional stacks separate by function (`rl`, `maniskill`, `train`, `eval`, and similar groups) and run them with `uv sync --group <name>` or `uv run --group <name>`; do not introduce or rely on external `Enactive-envs` directories or hard-coded external Python interpreters.
- A source checkout used for a clean upstream/control comparison may remain under `third_party/`, but it must use the repository `.venv` for Python dependencies. Downloaded simulator/model assets must use an explicit repository-owned cache path and must not become an implicit external runtime.
- When adding a runtime dependency, update the owning dependency group, `uv.lock`, the setup/doctor documentation, and the relevant dependency-group contract test.

The `enactive/` package is organized into six physical domains. Use the first matching owner when adding code:
`core/{common,config,checkpoint,geometry,prompt}`, `modeling/{models,components,ops}`,
`data/{common,trajectory,dagger}`, `training/{sft,rl}`, `runtime/{inference,client,simulator}`, and
`evaluation/{online,open_loop,diagnostics}`. These are ownership boundaries, not isolated layers; dependencies flow between
domains through the existing contracts. Do not recreate the retired ungrouped package paths or add compatibility
symlinks. Update imports, persisted target strings, wheel manifests, docs, and skills when a package path changes.

## Verification

- Before adding an operator choice, identify its existing configuration owner and dispatch interface. Keep projection layout, attention implementation, precision, and training execution as separate axes; do not let an unrelated field override an explicitly selected operator.
- Register a new implementation at the level matching its inputs and outputs. A fused block that consumes hidden states and projection weights is not interchangeable with an attention kernel that consumes projected Q/K/V.
- Verify the actual operator after complete model construction and checkpoint reload, including all numerical/configuration hooks. Configuration labels and isolated kernel equality alone do not prove the requested implementation is used.
- Keep capability fallbacks inside the selected implementation, document their conditions, and expose the requested implementation, executed implementation, and fallback reason. When changing persisted operator semantics, require versioned component metadata and reject ambiguous older artifacts at every loading entry point. Retired overloaded settings require explicit offline migration; do not preserve them as a second hidden runtime selector.

- Choose tests and checks that match the change's risk and blast radius. Do not add tests that merely mirror a reversible, low-impact edit.
- Run the required checks, then stop when they pass unless a failure, new change, or unresolved risk justifies broader testing. Report skipped checks and their reason.
- For code changes, preserve the existing owner/registry/configuration boundaries and update the relevant docs or agent guidance when the public workflow changes.
- Select reusable model implementations and numerical comparison settings through their existing model/runtime configuration owners. Do not add experiment-specific CLI switches or environment selectors such as `--stem-fsdp-call-fix`; use configuration composition and generic overrides. Keep reference implementations unchanged when aligning Enactive to them.
- For investigations, separate `observation`, `hypothesis`, `test`, and `conclusion`; label historical or single-run evidence with its date, source, and reproduction conditions.

## Communication

- Lead with the result and the next practical action. Use plain, concise paragraphs; use lists only for genuinely parallel items.
- State evidence, assumptions, and limitations directly. Avoid recurring filler, canned conclusions, and unnecessary restatement of internal rules.
