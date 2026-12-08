---
name: enactive-docs-organization
description: Organize and review Enactive project documentation using Diátaxis. Use when placing MkDocs pages, separating instructions from experiment evidence, or setting documentation standards.
---

# Organize Enactive documentation

Identify the reader, the question and the intended outcome. Use the upstream Diátaxis definitions to choose the page's purpose. The Enactive project instructions govern execution and the repository layout. [Diátaxis](https://diataxis.fr/) · [Upstream documentation writer](references/documentation-writer.md)

| Reader's task | Where it fits in this repository |
|---|---|
| Learn a workflow from a working starting point | A tutorial in `docs/quickstart.md` or the relevant domain |
| Complete an operation with an existing setup | A how-to in `docs/training/`, `docs/closed_loop/` or the owning domain |
| Look up a field, model component or supported command | Reference in `docs/configuration/`, the owning model page, or `docs/cli.md` |
| Understand why a design or measured result holds | The domain explanation for stable behavior, or an empirical supplement mounted under its owning domain (physical files under `docs/experiments/<dated-slug>/`) |

## Language, naming and paragraph rules

- **Simplified Chinese throughout**: Navigation labels, H1/H2/H3 headings, prose, and figure captions must be written in Simplified Chinese. Preserve original English only for code identifiers, YAML keys, CLI flags, model/preset names, and standard technical terms (parenthesize English on first mention or nav disambiguation with full-width parentheses, e.g. `表征 Token（Representation Tokens）`). Keep terminology consistent across the site (e.g., always `表征 Token`, not `表示 Token`).
- **Single-line Chinese paragraphs**: Never hard-wrap Chinese prose mid-sentence across lines (which renders unwanted inter-character spaces in HTML). Keep each prose paragraph on a single line while preserving fenced code blocks, tables, lists, headings and captions.
- **Nav title matches H1**: Every `mkdocs.yml` navigation label must match the semantics and terminology of the target page's H1 heading.

## Navigation hierarchy and ownership rules

- **Same level, same abstraction**: Sibling entries in `mkdocs.yml` must sit at the same conceptual granularity:
  - Under `模型架构`, the four runtime model families (`Layerwise`, `Conditioned`, `Generator`, `Understander`) and `Enactive-Tiny（CPU 自检）` are siblings. Family-specific cores and extensions (e.g., `Action Flow`, `Video Action Flow`, `扩展：表征 Token`, `扩展：生成器记忆`) nest inside their owning family.
  - Cross-family composable plugins (`VLM 后端`, `视觉记忆`, `几何记忆`, `认知地图`, `状态输入`, `动作头`, `动作分词器`) live under `通用能力与组件`.
- **No standalone top-level "实验记录" chapter & no dates in nav labels**: Empirical benchmarks and ablations are mounted directly under their owning domain section in `mkdocs.yml` (e.g., `性能基准：...`, `基准：...`, `性能分析：...`) without diary-style dates in sidebar titles. Keep exact measurement dates inside the page's protocol section and store physical files under `docs/experiments/` with site-relative links to `figures/` and `data/`.
- **Exclude one-time incident postmortems and historical migration ledgers**: Do not publish one-off Slurm job recovery audits, historical file-layout refactoring plans, or bulk old-YAML rename ledgers as documentation pages. Distill only the durable contract, active CLI override, or offline migration command directly into the owning domain page (e.g., `visual_memory.md`, `directory_layout.md`, `distributed.md`).

## Standard section skeletons by page archetype

Use a consistent section rhythm so pages read as if written by one author (always preserve explicit `{#...}` anchors when renaming headings):

| Page archetype | Standard H2 skeleton |
|---|---|
| **Model family / template** (`docs/architecture/models/*.md`) | `定位与边界` → `核心结构与数据流` → `配置与预设` → `训练、推理与校验` |
| **Composable component / plugin** (`docs/architecture/components/*.md`, `visual_memory.md`, `geometry_memory.md`, `state_input.md`) | `职责与适用范围` → `配置合同` → `代码所有权与扩展` → `验证与常见问题` |
| **Operational how-to** (`docs/training/*.md`, `docs/closed_loop/*.md`) | `前置条件与配置分工` → `可执行步骤与命令` → `验收指标与排障` |
| **Empirical supplement** (`docs/experiments/**`) | `结论与选型表` → `测量条件与口径` → `图表与明细数据` → `边界与未测项` |

## Pre-publish verification

Review the result twice. Follow a reader's path from a relevant guide or the navigation to the evidence. Verify:
1. `mkdocs build --strict` passes with zero warnings or broken links/anchors.
2. Public-surface documentation tests (`tools/ci/test_public_surface_documentation.py`) pass.
3. No unintended full-English prose sections, English H2 headings, or hard-wrapped Chinese paragraphs were introduced.
4. Representative figures, tables, anchors, and downloadable CSV/JSON links open cleanly. The maintained authoring conventions are in `docs/development/documentation.md`.

The bundled upstream skill is from GitHub's `awesome-copilot` project, MIT, pinned to `93fc8b9ee3ef56b9b5e7261e6ce92d314cb2c1cf`. [Pinned source](https://github.com/github/awesome-copilot/blob/93fc8b9ee3ef56b9b5e7261e6ce92d314cb2c1cf/skills/documentation-writer/SKILL.md)
