from __future__ import annotations

import argparse
import html
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "model_analysis" / "model_structure_diagrams"
FONT_DIR = OUT_DIR / "assets"
FONT_NAME = "Noto Sans CJK SC"


PALETTE = {
    "common_fill": "#DBEAFE",
    "common_edge": "#2563EB",
    "cosmos_fill": "#FFEDD5",
    "cosmos_edge": "#EA580C",
    "world_action_fill": "#DCFCE7",
    "world_action_edge": "#16A34A",
    "attn_fill": "#E0E7FF",
    "attn_edge": "#4F46E5",
    "cluster_fill": "#F8FAFC",
    "cluster_edge": "#CBD5E1",
    "text": "#0F172A",
}


def esc(value: str) -> str:
    return html.escape(value).replace("\n", "<BR/>")


def html_label(title: str, subtitle: str | None = None, *, small: str | None = None) -> str:
    lines = [
        '<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="2">',
        f'<TR><TD><FONT POINT-SIZE="15"><B>{esc(title)}</B></FONT></TD></TR>',
    ]
    if subtitle:
        lines.append(f'<TR><TD><FONT POINT-SIZE="12">{esc(subtitle)}</FONT></TD></TR>')
    if small:
        lines.append(f'<TR><TD><FONT POINT-SIZE="10" COLOR="#475569">{esc(small)}</FONT></TD></TR>')
    lines.append("</TABLE>")
    return "<" + "".join(lines) + ">"


def node(
    name: str,
    title: str,
    subtitle: str | None,
    kind: str,
    *,
    shape: str = "box",
    small: str | None = None,
    width: float | None = None,
) -> str:
    fill = PALETTE[f"{kind}_fill"]
    edge = PALETTE[f"{kind}_edge"]
    width_attr = f', width="{width}"' if width is not None else ""
    return (
        f'{name} [label={html_label(title, subtitle, small=small)}, '
        f'shape="{shape}", style="rounded,filled", fillcolor="{fill}", color="{edge}", '
        f'penwidth="2", fontname="{FONT_NAME}"{width_attr}];'
    )


def cluster(name: str, label: str, body: list[str]) -> str:
    return "\n".join(
        [
            f"subgraph {name} {{",
            '  graph [style="rounded,filled", penwidth="1.5", margin="26",',
            f'         color="{PALETTE["cluster_edge"]}", fillcolor="{PALETTE["cluster_fill"]}",',
            f'         label="{label}", fontname="{FONT_NAME}", fontsize="18", labelloc="t", labeljust="l"];',
            *["  " + line for line in body],
            "}",
        ]
    )


def edge(src: str, dst: str, *, kind: str = "common", label: str | None = None, constraint: bool = True) -> str:
    color = PALETTE[f"{kind}_edge"]
    label_attr = f', xlabel="{label}", fontname="{FONT_NAME}", fontsize="10"' if label else ""
    constraint_attr = "" if constraint else ', constraint="false"'
    return f'{src} -> {dst} [color="{color}", penwidth="2", arrowsize="0.8"{label_attr}{constraint_attr}];'


def legend() -> str:
    return """
legend [shape=plain, label=<
<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="8" COLOR="#CBD5E1">
  <TR>
    <TD BGCOLOR="#DBEAFE"><FONT POINT-SIZE="12">共有结构</FONT></TD>
    <TD BGCOLOR="#FFEDD5"><FONT POINT-SIZE="12">Layerwise video-action-flow 独有</FONT></TD>
    <TD BGCOLOR="#DCFCE7"><FONT POINT-SIZE="12">world-action 独有</FONT></TD>
    <TD BGCOLOR="#E0E7FF"><FONT POINT-SIZE="12">MoT 逐层注意力路径</FONT></TD>
  </TR>
</TABLE>
>];
"""


def td(text: str, kind: str, *, colspan: int = 1, point_size: int = 13, bold: bool = False) -> str:
    fill = PALETTE[f"{kind}_fill"]
    edge = PALETTE[f"{kind}_edge"]
    weight_open = "<B>" if bold else ""
    weight_close = "</B>" if bold else ""
    return (
        f'<TD BORDER="2" COLOR="{edge}" BGCOLOR="{fill}" COLSPAN="{colspan}" '
        f'CELLPADDING="8"><FONT POINT-SIZE="{point_size}">{weight_open}{esc(text)}{weight_close}</FONT></TD>'
    )


def table_node(name: str, title: str, rows: list[str], *, edge_color: str = "#CBD5E1") -> str:
    body = "\n".join(rows)
    return f"""{name} [shape=plain, label=<
<TABLE BORDER="2" COLOR="{edge_color}" CELLBORDER="0" CELLSPACING="8" CELLPADDING="10" BGCOLOR="#F8FAFC">
  <TR><TD COLSPAN="4"><FONT POINT-SIZE="19"><B>{esc(title)}</B></FONT></TD></TR>
  {body}
</TABLE>
>];"""


def strict_label(title: str, lines: list[str] | None = None) -> str:
    rows = [f'<TR><TD><FONT POINT-SIZE="15"><B>{esc(title)}</B></FONT></TD></TR>']
    for line in lines or []:
        rows.append(f'<TR><TD><FONT POINT-SIZE="11" COLOR="#334155">{esc(line)}</FONT></TD></TR>')
    return "<" + (
        '<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="2">'
        + "".join(rows)
        + "</TABLE>"
    ) + ">"


def strict_module(
    name: str,
    title: str,
    kind: str,
    *,
    lines: list[str] | None = None,
    width: float = 2.9,
    group: str | None = None,
) -> str:
    fill = PALETTE[f"{kind}_fill"]
    edge_color = PALETTE[f"{kind}_edge"]
    group_attr = f', group="{group}"' if group else ""
    return (
        f'{name} [label={strict_label(title, lines)}, shape="box", style="rounded,filled", '
        f'fillcolor="{fill}", color="{edge_color}", penwidth="2", margin="0.10,0.08", '
        f'fontname="{FONT_NAME}", width="{width}"{group_attr}];'
    )


def strict_edge(src: str, dst: str) -> str:
    return f'{src} -> {dst} [color="#64748B", penwidth="2", arrowsize="0.8"];'


def vertical_cell(text: str, kind: str, *, colspan: int = 1, point_size: int = 13) -> str:
    return (
        f'<TD BORDER="2" COLOR="{PALETTE[f"{kind}_edge"]}" BGCOLOR="{PALETTE[f"{kind}_fill"]}" '
        f'COLSPAN="{colspan}" CELLPADDING="8"><FONT POINT-SIZE="{point_size}">{esc(text)}</FONT></TD>'
    )


def vertical_stage(name: str, title: str, rows: list[list[tuple[str, str, int] | tuple[str, str]]]) -> str:
    rendered_rows = [f'<TR><TD COLSPAN="4"><FONT POINT-SIZE="16"><B>{esc(title)}</B></FONT></TD></TR>']
    for row in rows:
        cells = []
        for cell in row:
            text, kind = cell[0], cell[1]
            colspan = cell[2] if len(cell) > 2 else 1
            cells.append(vertical_cell(text, kind, colspan=colspan))
        rendered_rows.append("<TR>" + "".join(cells) + "</TR>")
    return f"""{name} [shape=plain, label=<
<TABLE BORDER="2" COLOR="#CBD5E1" CELLBORDER="0" CELLSPACING="8" CELLPADDING="8" BGCOLOR="#F8FAFC">
  {"".join(rendered_rows)}
</TABLE>
>];"""


def build_single_axis_dot(*, variant: str) -> str:
    is_world_action = variant == "world_action"
    graph_title = "Layerwise video-action-flow (world action)" if is_world_action else "Layerwise video-action-flow"

    token_layout = (
        [
            ("视觉 latent 流\nvideo latent stream", "common"),
            ("潜动作流\nlatent action stream", "world_action"),
            ("移动动作流\nmobility action stream", "world_action"),
            ("操作动作流\nmanipulation action stream", "world_action"),
        ]
        if is_world_action
        else [
            ("视觉 latent 流\nvideo latent stream", "common", 2),
            ("单路连续动作流\naction stream", "cosmos", 2),
        ]
    )
    gen_projection = (
        [
            ("视觉输入投影\nproj_in", "common"),
            ("潜动作输入投影\nlatent_action_proj_in", "world_action"),
            ("移动动作输入投影\nmobility_action_proj_in", "world_action"),
            ("操作动作输入投影\nmanipulation_action_proj_in", "world_action"),
        ]
        if is_world_action
        else [
            ("视觉输入投影\nproj_in", "common", 2),
            ("单路动作输入投影\naction_proj_in", "cosmos", 2),
        ]
    )
    attention_structure = (
        [
            ("MoT 可见性结构\nunderstander / generator cross-path", "common", 2),
            ("world_action_cascade 结构\n生成侧级联可见性", "world_action", 2),
        ]
        if is_world_action
        else [
            ("MoT 可见性结构\nunderstander / generator cross-path", "common", 4),
        ]
    )
    heads = (
        [
            ("视频 latent 去噪头\nproj_out", "common"),
            ("潜动作去噪头\nlatent_action_proj_out", "world_action"),
            ("移动动作去噪头\nmobility_action_proj_out", "world_action"),
            ("操作动作去噪头\nmanipulation_action_proj_out", "world_action"),
        ]
        if is_world_action
        else [
            ("视频 latent 去噪头\nproj_out", "common", 2),
            ("单路动作去噪头\naction_proj_out", "cosmos", 2),
        ]
    )

    stages = [
        vertical_stage(
            "encoders",
            "编码器结构",
            [[
                ("Qwen3-VL ViT\n视觉编码器", "common", 2),
                ("Layerwise video/action VAE\n视频 latent 编码器", "common", 2),
            ]],
        ),
        vertical_stage(
            "packing",
            "记忆与序列结构",
            [[
                ("视觉/几何记忆模块\nvisual_memory / geometry_memory", "common", 2),
                ("Sequence Packer / mRoPE\n生成侧序列结构", "common", 2),
            ]],
        ),
        vertical_stage(
            "embeddings",
            "双流嵌入结构",
            [[
                ("Qwen3-VL Understander\n嵌入与视觉散射", "common", 2),
                ("Generator Token Embedding\n生成 token 嵌入", "common", 2),
            ]],
        ),
        vertical_stage(
            "token_layout",
            "生成侧 token layout",
            [token_layout],
        ),
        vertical_stage(
            "layer_inputs",
            "逐层输入结构",
            [[
                ("Understander Decoder Layer i\nQwen3VLTextDecoderLayer", "common", 2),
                ("Generator 输入投影结构", "world_action" if is_world_action else "cosmos", 2),
            ], gen_projection],
        ),
        vertical_stage(
            "mot_attention",
            "MoT Attention Layer i",
            [
                attention_structure,
                [("MoT Cross-Path Attention\ngenerator query attention", "common", 4)],
            ],
        ),
        vertical_stage(
            "mot_block",
            "Layerwise video/action MoT Layer i",
            [[
                ("Generator MLP\nLayerwise video/action feed-forward layer", "common", 2),
                ("Layerwise video/action MoT 主干\nN 层同步堆叠", "common", 2),
            ]],
        ),
        vertical_stage("heads", "去噪头结构", [heads]),
    ]

    lines = [
        "digraph G {",
        'graph [rankdir="TB", bgcolor="#F8FAFC", pad="0.35", nodesep="0.35", ranksep="0.55",',
        f'       splines="line", outputorder="edgesfirst", fontname="{FONT_NAME}", fontpath="{FONT_DIR}",',
        f'       labelloc="t", fontsize="24", label=<{esc(graph_title)}>];',
        f'node [fontname="{FONT_NAME}", fontsize="12"];',
        f'edge [fontname="{FONT_NAME}", fontsize="10"];',
        *stages,
        strict_edge("encoders", "packing"),
        strict_edge("packing", "embeddings"),
        strict_edge("embeddings", "token_layout"),
        strict_edge("token_layout", "layer_inputs"),
        strict_edge("layer_inputs", "mot_attention"),
        strict_edge("mot_attention", "mot_block"),
        strict_edge("mot_block", "heads"),
        "}",
    ]
    return "\n".join(lines)


def build_strict_vertical_dot(*, variant: str) -> str:
    is_world_action = variant == "world_action"
    graph_title = "Layerwise video-action-flow (world action)" if is_world_action else "Layerwise video-action-flow"

    layout_title = (
        "world-action 生成侧布局"
        if is_world_action
        else "Layerwise video/action 标准生成侧布局"
    )
    layout_lines = (
        ["视觉 latent 流", "潜动作流", "移动动作流", "操作动作流"]
        if is_world_action
        else ["视觉 latent 流", "单路连续动作流"]
    )
    projection_title = (
        "多路动作输入投影"
        if is_world_action
        else "单路动作输入投影"
    )
    projection_lines = (
        ["latent_action_proj_in", "mobility_action_proj_in", "manipulation_action_proj_in"]
        if is_world_action
        else ["action_proj_in"]
    )
    head_nodes = [
        strict_module("head_vision", "视频 latent 去噪头", "common", lines=["proj_out"], group="head"),
    ]
    if is_world_action:
        head_nodes += [
            strict_module("head_latent", "潜动作去噪头", "world_action", lines=["latent_action_proj_out"], group="head"),
            strict_module("head_mobility", "移动动作去噪头", "world_action", lines=["mobility_action_proj_out"], group="head"),
            strict_module("head_manipulation", "操作动作去噪头", "world_action", lines=["manipulation_action_proj_out"], group="head"),
        ]
    else:
        head_nodes += [
            strict_module("head_action", "单路动作去噪头", "cosmos", lines=["action_proj_out"], group="head"),
        ]

    mask_nodes = [
        strict_module("mot_visibility", "MoT 可见性结构", "common", lines=["understander / generator cross-path"], group="mot"),
    ]
    if is_world_action:
        mask_nodes.append(
            strict_module("world_action_mask", "world_action_cascade 结构", "world_action", lines=["生成侧级联可见性"], group="mot")
        )

    lines = [
        "digraph G {",
        'graph [rankdir="TB", bgcolor="#F8FAFC", pad="0.35", nodesep="0.55", ranksep="0.72",',
        f'       splines="line", outputorder="edgesfirst", fontname="{FONT_NAME}", fontpath="{FONT_DIR}",',
        f'       labelloc="t", fontsize="24", label=<{esc(graph_title)}<BR/><FONT POINT-SIZE="13" COLOR="#475569">蓝色：共有结构；橙色：Layerwise video-action-flow 独有；绿色：world-action 独有</FONT>>];',
        f'node [fontname="{FONT_NAME}", fontsize="12"];',
        f'edge [fontname="{FONT_NAME}", fontsize="10"];',
        strict_module("vit", "Qwen3-VL ViT", "common", lines=["视觉编码器"], group="und"),
        strict_module("memory", "视觉 / 几何记忆模块", "common", lines=["可选结构"], group="und"),
        strict_module("und_embed", "Qwen3-VL Understander", "common", lines=["Embedding / Scatter"], group="und"),
        strict_module("und_layer", "Understander Decoder Layer i", "common", lines=["Qwen3-VL text decoder"], group="und"),
        strict_module("vae", "Layerwise video/action VAE", "common", lines=["视频 latent 编码器"], group="gen"),
        strict_module("packer", "Sequence Packer / mRoPE", "common", lines=["生成侧序列结构"], group="gen"),
        strict_module("gen_layout", layout_title, "world_action" if is_world_action else "cosmos", lines=layout_lines, group="gen"),
        strict_module("gen_proj", projection_title, "world_action" if is_world_action else "cosmos", lines=projection_lines, group="gen"),
        *mask_nodes,
        strict_module("mot_attn", "MoT Cross-Path Attention i", "common", lines=["generator query attention"], width=3.2, group="mot"),
        strict_module("gen_mlp", "Generator MLP i", "common", lines=["Layerwise video/action MoT layer"], width=3.2, group="mot"),
        strict_module("mot_stack", "Layerwise video/action MoT 主干", "common", lines=["N 层同步堆叠"], width=3.2, group="mot"),
        *head_nodes,
        "{ rank=same; vit; vae; }",
        "{ rank=same; memory; packer; }",
        "{ rank=same; und_embed; gen_layout; }",
        "{ rank=same; und_layer; gen_proj; }",
        "{ rank=same; mot_visibility; " + ("world_action_mask; " if is_world_action else "") + "}",
        "{ rank=same; " + ("head_vision; head_latent; head_mobility; head_manipulation;" if is_world_action else "head_vision; head_action;") + " }",
        strict_edge("vit", "und_embed"),
        strict_edge("memory", "und_embed"),
        strict_edge("und_embed", "und_layer"),
        strict_edge("vae", "packer"),
        strict_edge("packer", "gen_layout"),
        strict_edge("gen_layout", "gen_proj"),
        strict_edge("und_layer", "mot_attn"),
        strict_edge("gen_proj", "mot_attn"),
        strict_edge("mot_visibility", "mot_attn"),
    ]
    if is_world_action:
        lines.append(strict_edge("world_action_mask", "mot_attn"))
    lines += [
        strict_edge("mot_attn", "gen_mlp"),
        strict_edge("gen_mlp", "mot_stack"),
        strict_edge("mot_stack", "head_vision"),
    ]
    if is_world_action:
        lines += [
            strict_edge("mot_stack", "head_latent"),
            strict_edge("mot_stack", "head_mobility"),
            strict_edge("mot_stack", "head_manipulation"),
        ]
    else:
        lines.append(strict_edge("mot_stack", "head_action"))
    lines.append("}")
    return "\n".join(lines)


def arrow_row(left: str, right: str, left_kind: str = "common", right_kind: str = "common") -> str:
    return (
        "<TR>"
        + td(left, left_kind, colspan=1)
        + '<TD BORDER="0"><FONT POINT-SIZE="18">→</FONT></TD>'
        + td(right, right_kind, colspan=2)
        + "</TR>"
    )


def build_table_dot(*, variant: str, revision: int) -> str:
    is_world_action = variant == "world_action"
    graph_title = (
        "Layerwise video-action-flow (world action)：MoT 网络结构"
        if is_world_action
        else "Layerwise video-action-flow：MoT 网络结构"
    )
    graph_subtitle = (
        "一个 understander + 一个 generator；world-action 是同一个 generator 内的多动作流"
        if is_world_action
        else "一个 understander + 一个 generator；generator 在每层读取同层 understander KV"
    )

    und_rows = [
        arrow_row("理解流输入\n文本 / 历史动作\n图像或视频 / 状态", "Qwen3-VL ViT\n图像特征注入"),
        arrow_row("可选记忆\n视觉记忆 / 几何记忆", "understander 输入\ntoken embedding + 图像/几何散射"),
        arrow_row("understander 第 i 层\nQwen3-VL layer", "同层 und KV activation\n由 layer_i 产生", "common", "attn"),
    ]
    if is_world_action:
        gen_rows = [
            arrow_row("生成流视频输入\n当前帧 / 历史帧", "VAE\n视频编码为 latent"),
            "<TR>" + td("Layerwise video/action 序列打包器\nworld_action_cascade layout", "world_action", colspan=4) + "</TR>",
            "<TR>"
            + td("视觉 latent token\nvideo denoise", "common")
            + td("潜动作 token\nlatent_action，64 维", "world_action")
            + td("移动动作 token\nmobility，16 维", "world_action")
            + td("操作动作 token\nmanipulation，32 维", "world_action")
            + "</TR>",
            arrow_row("generator token 投影\n视觉 proj_in + 三路动作 proj_in", "同层 gen Q/K/V\n由 generator tokens 投影得到", "world_action", "attn"),
        ]
        mot_rows = [
            "<TR>" + td("MoT cross-path attention\ngen Q × [und KV + gen KV]", "attn", colspan=4, bold=True) + "</TR>",
            "<TR>" + td("world_action_cascade\n视觉 → 潜动作 → 移动/操作动作", "world_action", colspan=2) + td("可见性约束\nunderstander 不读取 generator\ngenerator 只读可见 und KV", "attn", colspan=2) + "</TR>",
            arrow_row("同一个 Layerwise video/action MoT generator layer_i\n注意力输出 + generator MLP", "按层重复 i=1...N\n仍然只有一个 generator", "common", "common"),
            "<TR>" + td("结构注释：world-action 不是两个 generator，只是同一个 generator 内的多路 token / head", "world_action", colspan=4, point_size=11) + "</TR>",
        ]
        out_rows = [
            "<TR>" + td("视频 latent 去噪头\nproj_out / vision_loss", "common", colspan=4) + "</TR>",
            "<TR>" + td("潜动作去噪头\nlatent_action_proj_out / latent_action_loss", "world_action", colspan=4) + "</TR>",
            "<TR>" + td("移动动作去噪头\nmobility_action_proj_out / mobility_action_loss", "world_action", colspan=2) + td("操作动作去噪头\nmanipulation_action_proj_out / manipulation_action_loss", "world_action", colspan=2) + "</TR>",
            "<TR>" + td("兼容动作输出\nconcat(mobility, manipulation) → action_pred / action_pred_full", "world_action", colspan=4, bold=True) + "</TR>",
        ]
    else:
        gen_rows = [
            arrow_row("生成流视频输入\n当前帧 / 历史帧", "VAE\n视频编码为 latent"),
            arrow_row("Layerwise video/action 序列打包器\n构造 gen token 与 mRoPE", "视觉 latent token\n共享视频 denoise stream"),
            "<TR>" + td("单路动作 token\n连续 action stream", "cosmos", colspan=4) + "</TR>",
            arrow_row("generator token 投影\n视觉 proj_in + action_proj_in", "同层 gen Q/K/V\n由 generator tokens 投影得到", "cosmos", "attn"),
        ]
        mot_rows = [
            "<TR>" + td("MoT cross-path attention\ngen Q × [und KV + gen KV]", "attn", colspan=4, bold=True) + "</TR>",
            "<TR>" + td("可见性约束\nunderstander 不读取 generator\ngenerator 只读可见 und KV", "attn", colspan=4) + "</TR>",
            arrow_row("同一个 Layerwise video/action MoT generator layer_i\n注意力输出 + generator MLP", "按层重复 i=1...N\n仍然只有一个 generator", "common", "common"),
            "<TR>" + td("结构注释：标准 Layerwise video/action 是单路连续 action stream", "cosmos", colspan=4, point_size=11) + "</TR>",
        ]
        out_rows = [
            "<TR>" + td("视频 latent 去噪头\nproj_out / vision_loss", "common", colspan=4) + "</TR>",
            arrow_row("单路动作去噪头\naction_proj_out / action_loss", "动作输出\naction_pred / action_pred_full", "cosmos", "cosmos"),
        ]

    table_rankdir = "TB" if revision >= 7 else "LR"
    table_nodesep = "0.45" if revision >= 7 else "0.65"
    table_ranksep = "0.45" if revision >= 7 else "0.7"
    edge_label_und = "" if revision >= 7 else ', label="每层 und KV activation"'
    edge_label_gen = "" if revision >= 7 else ', label="gen Q/K/V"'
    edge_label_heads = "" if revision >= 7 else ', label="denoise heads"'

    lines = [
        "digraph G {",
        f'graph [rankdir="{table_rankdir}", bgcolor="#F8FAFC", pad="0.3", nodesep="{table_nodesep}", ranksep="{table_ranksep}",',
        f'       splines="ortho", outputorder="edgesfirst", fontname="{FONT_NAME}", fontpath="{FONT_DIR}",',
        f'       labelloc="t", fontsize="24", label=<{esc(graph_title)}<BR/><FONT POINT-SIZE="14" COLOR="#475569">{esc(graph_subtitle)}</FONT>>];',
        f'node [fontname="{FONT_NAME}", fontsize="12"];',
        f'edge [fontname="{FONT_NAME}", fontsize="11", penwidth="2", arrowsize="0.8"];',
        table_node("understander", "1. Understander stream", und_rows, edge_color=PALETTE["common_edge"]),
        table_node("generator", "2. Generator token prep", gen_rows, edge_color="#CBD5E1"),
        table_node("mot", "3. 单层 MoT 交互（layer i）", mot_rows, edge_color=PALETTE["attn_edge"]),
        table_node("outputs", "4. 输出头", out_rows, edge_color="#CBD5E1"),
        f'understander -> mot [color="#4F46E5"{edge_label_und}];',
        f'generator -> mot [color="#4F46E5"{edge_label_gen}];',
        f'mot -> outputs [color="{PALETTE["world_action_edge"] if is_world_action else PALETTE["cosmos_edge"]}"{edge_label_heads}];',
        legend(),
        "{ rank=sink; legend; }",
        "}",
    ]
    return "\n".join(lines)


def build_dot(*, variant: str, revision: int) -> str:
    if revision >= 12:
        return build_single_axis_dot(variant=variant)
    if revision >= 11:
        return build_strict_vertical_dot(variant=variant)
    if revision >= 6:
        return build_table_dot(variant=variant, revision=revision)
    is_world_action = variant == "world_action"
    graph_title = (
        "Layerwise video-action-flow (world action)：MoT 网络结构"
        if is_world_action
        else "Layerwise video-action-flow：MoT 网络结构"
    )
    graph_subtitle = (
        "一个 understander + 一个 generator；world-action 只改变 generator token layout 和动作头"
        if is_world_action
        else "一个 understander + 一个 generator；generator 在每层读取同层 understander KV"
    )

    use_top_down = revision >= 3
    refined = revision >= 4
    rankdir = "TB" if use_top_down else "LR"
    ratio = "auto"
    ranksep = "0.65" if use_top_down else "0.78"
    nodesep = "0.45" if use_top_down else "0.65"
    compound = "true"

    understander_body = [
        node("und_input", "理解流输入", "文本 / 历史动作 / 图像或视频 / 状态", "common"),
        node("vit", "Qwen3-VL ViT", "图像特征注入", "common"),
        node("memory", "可选记忆", "视觉记忆 / 几何记忆", "common"),
        node("und_embed", "understander 输入", "token embedding + 图像/几何散射", "common", width=2.3),
    ]
    generator_body = [
        node("video_input", "生成流视频输入", "当前帧 / 历史帧", "common"),
        node("vae", "VAE", "视频编码为 latent", "common"),
        node("packer", "Layerwise video/action 序列打包器", "构造 gen token 与 mRoPE", "world_action" if is_world_action else "common"),
    ]
    if is_world_action:
        generator_body += [
            node("vision_tok", "视觉 latent token", "共享视频 denoise stream", "common"),
            node("latent_tok", "潜动作 token", "latent_action，64 维", "world_action"),
            node("mob_tok", "移动动作 token", "mobility，16 维", "world_action"),
            node("manip_tok", "操作动作 token", "manipulation，32 维", "world_action"),
        ]
    else:
        generator_body += [
            node("vision_tok", "视觉 latent token", "共享视频 denoise stream", "common"),
            node("action_tok", "单路动作 token", "连续 action stream", "cosmos"),
        ]
    generator_body += [
        node(
            "gen_proj",
            "generator token 投影",
            "视觉 proj_in；latent/mobility/manipulation 三路 proj_in" if is_world_action else "视觉 proj_in；动作 action_proj_in",
            "world_action" if is_world_action else "cosmos",
            width=2.7,
        ),
    ]

    mot_body = [
        node("und_layer", "understander 第 i 层", "Qwen3-VL layer", "common", width=2.2),
        node("und_kv", "同层 und KV activation", "由 understander layer_i 产生", "attn", width=2.2),
        node("gen_qkv", "同层 gen Q/K/V", "由 generator tokens 投影得到", "attn", width=2.1),
        node("mot_attn", "MoT cross-path attention", "gen Q × [und KV + gen KV]", "attn", width=2.8),
        node("gen_layer", "同一个 Layerwise video/action MoT generator layer_i", "注意力输出 + generator MLP", "common", width=3.0),
        node("repeat", "按层重复 i=1...N", "当前 2B omni 常用 28 层；仍是一个 generator", "common", width=2.4),
        node("visibility", "可见性约束", "understander 不读取 generator；generator 只读可见 und KV", "attn", shape="note", width=2.6),
    ]
    if is_world_action:
        mot_body.append(node("world_action_mask", "world_action_cascade", "gen 内部可见性：视觉 → 潜动作 → 动作", "world_action", width=2.4))

    outputs_body = [
        node("vision_head", "视频 latent 去噪头", "proj_out / vision_loss", "common"),
    ]
    if is_world_action:
        outputs_body += [
            node("latent_head", "潜动作去噪头", "latent_action_proj_out / latent_action_loss", "world_action", width=2.5),
            node("mob_head", "移动动作去噪头", "mobility_action_proj_out / mobility_action_loss", "world_action", width=2.5),
            node("manip_head", "操作动作去噪头", "manipulation_action_proj_out / manipulation_action_loss", "world_action", width=2.5),
            node("action_out", "兼容动作输出", "concat(mobility, manipulation) → action_pred / action_pred_full", "world_action", width=3.2),
        ]
    else:
        outputs_body += [
            node("action_head", "单路动作去噪头", "action_proj_out / action_loss", "cosmos", width=2.4),
            node("action_out", "动作输出", "action_pred / action_pred_full", "cosmos", width=2.7),
        ]

    lines = [
        "digraph G {",
        f'graph [rankdir="{rankdir}", bgcolor="#F8FAFC", pad="0.25", nodesep="{nodesep}", ranksep="{ranksep}",',
        f'       compound="{compound}", splines="ortho", outputorder="edgesfirst", fontname="{FONT_NAME}",',
        f'       fontpath="{FONT_DIR}", labelloc="t", fontsize="24", ratio="{ratio}",',
        f'       label=<{esc(graph_title)}<BR/><FONT POINT-SIZE="14" COLOR="#475569">{esc(graph_subtitle)}</FONT>>];',
        f'node [fontname="{FONT_NAME}", fontsize="12", color="#334155"];',
        f'edge [fontname="{FONT_NAME}", fontsize="10", color="#334155"];',
        cluster("cluster_understander", "1. Understander stream", understander_body),
        cluster("cluster_generator", "2. Generator token prep", generator_body) if refined else "",
        cluster("cluster_mot", "3. 单层 MoT 交互（layer i）" if refined else "2. 单层 MoT 交互（layer i）", mot_body),
        cluster("cluster_outputs", "4. 输出头" if refined else "3. 输出头", outputs_body),
        "{ rank=same; und_input; vit; memory; und_embed; }" if not use_top_down else "{ rank=same; und_input; video_input; }",
        "{ rank=same; video_input; vae; packer; }" if not use_top_down else "{ rank=same; und_embed; packer; }",
        "{ rank=same; und_layer; und_kv; }",
        "{ rank=same; gen_proj; gen_qkv; }",
        "{ rank=same; vision_head; action_out; }",
        edge("und_input", "vit"),
        edge("und_input", "memory"),
        edge("vit", "und_embed"),
        edge("memory", "und_embed"),
        edge("und_input", "und_embed"),
        edge("video_input", "vae"),
        edge("vae", "packer"),
        edge("packer", "vision_tok"),
    ]
    if is_world_action:
        lines += [
            "vision_tok -> latent_tok [style=invis, weight=10];",
            "latent_tok -> mob_tok [style=invis, weight=10];",
            "mob_tok -> manip_tok [style=invis, weight=10];",
            edge("packer", "latent_tok", kind="world_action"),
            edge("packer", "mob_tok", kind="world_action"),
            edge("packer", "manip_tok", kind="world_action"),
            edge("vision_tok", "gen_proj"),
            edge("latent_tok", "gen_proj", kind="world_action"),
            edge("mob_tok", "gen_proj", kind="world_action"),
            edge("manip_tok", "gen_proj", kind="world_action"),
        ]
    else:
        lines += [
            edge("packer", "action_tok", kind="cosmos"),
            edge("vision_tok", "gen_proj"),
            edge("action_tok", "gen_proj", kind="cosmos"),
        ]
    lines += [
        edge("und_embed", "und_layer"),
        edge("und_layer", "und_kv", kind="attn"),
        edge("gen_proj", "gen_qkv", kind="attn"),
        edge("und_kv", "mot_attn", kind="attn", label=None if use_top_down else "K,V"),
        edge("gen_qkv", "mot_attn", kind="attn", label=None if use_top_down else "Q,K,V"),
    ]
    if is_world_action:
        lines.append(edge("world_action_mask", "mot_attn", kind="world_action", label=None if use_top_down else "gen_attn_mask", constraint=False))
    lines += [
        edge("mot_attn", "gen_layer", kind="attn"),
        edge("gen_layer", "repeat"),
        edge("repeat", "vision_head"),
    ]
    if is_world_action:
        lines += [
            edge("repeat", "latent_head", kind="world_action"),
            edge("repeat", "mob_head", kind="world_action"),
            edge("repeat", "manip_head", kind="world_action"),
            edge("mob_head", "action_out", kind="world_action"),
            edge("manip_head", "action_out", kind="world_action"),
        ]
    else:
        lines += [
            edge("repeat", "action_head", kind="cosmos"),
            edge("action_head", "action_out", kind="cosmos"),
        ]
    lines += [
        edge("visibility", "mot_attn", kind="attn", constraint=False),
        legend(),
        "{ rank=sink; legend; }",
        "}",
    ]
    return "\n".join(lines)


def render(dot_path: Path, svg_path: Path, png_path: Path) -> None:
    subprocess.run(["dot", "-Tsvg", str(dot_path), "-o", str(svg_path)], check=True)
    subprocess.run(["dot", "-Tpng", str(dot_path), "-o", str(png_path)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["video_action_flow", "world_action"], required=True)
    parser.add_argument("--revision", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"layerwise_video_action_flow_{'world_action_' if args.variant == 'world_action' else ''}mot_graphviz_v{args.revision:02d}"
    dot_path = args.out_dir / f"{stem}.dot"
    svg_path = args.out_dir / f"{stem}.svg"
    png_path = args.out_dir / f"{stem}.png"
    dot_path.write_text(build_dot(variant=args.variant, revision=args.revision), encoding="utf-8")
    render(dot_path, svg_path, png_path)
    print(dot_path)
    print(svg_path)
    print(png_path)


if __name__ == "__main__":
    main()
