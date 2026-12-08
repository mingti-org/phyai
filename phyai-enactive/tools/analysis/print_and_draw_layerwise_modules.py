from __future__ import annotations

import argparse
import html
import json
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch.nn as nn
import yaml
from accelerate import init_empty_weights

from enactive.modeling.models.layerwise.video_action_flow.config import (
    VideoActionFlowConfig,
    default_qwen3vl_omni_transformer_cfg,
    sanitize_vae_config,
)
from enactive.modeling.models.layerwise.model import LayerwiseModel


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "model_analysis" / "model_structure_diagrams"
FONT_DIR = OUT_DIR / "assets"
FONT_NAME = "Noto Sans CJK SC"

VIDEO_ACTION_CONFIG = ROOT / "scripts" / "configs" / "models" / "enactive_layerwise__qwen3_vl_video_action_omni_2p2.yaml"
WORLD_ACTION_CONFIG = ROOT / "scripts" / "configs" / "models" / "enactive_layerwise__qwen3_vl_video_action_world_action_omni_2p2.yaml"


PALETTE = {
    "common_fill": "#DBEAFE",
    "common_edge": "#2563EB",
    "cosmos_fill": "#FFEDD5",
    "cosmos_edge": "#EA580C",
    "world_action_fill": "#DCFCE7",
    "world_action_edge": "#16A34A",
    "container_fill": "#F8FAFC",
    "container_edge": "#94A3B8",
    "text": "#0F172A",
    "muted": "#475569",
}


@dataclass(frozen=True)
class NodeSpec:
    node_id: str
    module_path: str
    parent_id: str | None
    zh_name: str


SPECS: tuple[NodeSpec, ...] = (
    NodeSpec("model", "", None, "模型根模块"),
    NodeSpec("understander", "understander", "model", "理解流"),
    NodeSpec("und_embed", "understander.embed_tokens", "understander", "文本 token 嵌入"),
    NodeSpec("und_layers", "understander.layers", "understander", "文本 Decoder 层组"),
    NodeSpec("und_layer", "understander.layers.0", "und_layers", "文本 Decoder 层模板"),
    NodeSpec("und_attn", "understander.layers.0.self_attn", "und_layer", "理解流自注意力"),
    NodeSpec("und_q", "understander.layers.0.self_attn.q_proj", "und_attn", "q 投影"),
    NodeSpec("und_k", "understander.layers.0.self_attn.k_proj", "und_attn", "k 投影"),
    NodeSpec("und_v", "understander.layers.0.self_attn.v_proj", "und_attn", "v 投影"),
    NodeSpec("und_o", "understander.layers.0.self_attn.o_proj", "und_attn", "o 投影"),
    NodeSpec("und_q_norm", "understander.layers.0.self_attn.q_norm", "und_attn", "q norm"),
    NodeSpec("und_k_norm", "understander.layers.0.self_attn.k_norm", "und_attn", "k norm"),
    NodeSpec("und_mlp", "understander.layers.0.mlp", "und_layer", "理解流 MLP"),
    NodeSpec("und_gate", "understander.layers.0.mlp.gate_proj", "und_mlp", "gate 投影"),
    NodeSpec("und_up", "understander.layers.0.mlp.up_proj", "und_mlp", "up 投影"),
    NodeSpec("und_down", "understander.layers.0.mlp.down_proj", "und_mlp", "down 投影"),
    NodeSpec("und_ln1", "understander.layers.0.input_layernorm", "und_layer", "输入 norm"),
    NodeSpec("und_ln2", "understander.layers.0.post_attention_layernorm", "und_layer", "注意力后 norm"),
    NodeSpec("und_norm", "understander.norm", "understander", "理解流输出 norm"),
    NodeSpec("und_rope", "understander.rotary_emb", "understander", "文本 mRoPE"),
    NodeSpec("und_lm_head", "understander.lm_head", "understander", "LM head"),
    NodeSpec("vision", "understander.vision_encoder", "understander", "Qwen3-VL ViT"),
    NodeSpec("vision_patch", "understander.vision_encoder.patch_embed", "vision", "视觉 patch 嵌入"),
    NodeSpec("vision_patch_proj", "understander.vision_encoder.patch_embed.proj", "vision_patch", "patch Conv3D"),
    NodeSpec("vision_pos", "understander.vision_encoder.pos_embed", "vision", "视觉位置嵌入"),
    NodeSpec("vision_rope", "understander.vision_encoder.rotary_pos_emb", "vision", "视觉 RoPE"),
    NodeSpec("vision_blocks", "understander.vision_encoder.blocks", "vision", "视觉 Block 组"),
    NodeSpec("vision_block", "understander.vision_encoder.blocks.0", "vision_blocks", "视觉 Block 模板"),
    NodeSpec("vision_attn", "understander.vision_encoder.blocks.0.attn", "vision_block", "视觉自注意力"),
    NodeSpec("vision_qkv", "understander.vision_encoder.blocks.0.attn.qkv", "vision_attn", "视觉 qkv 投影"),
    NodeSpec("vision_attn_proj", "understander.vision_encoder.blocks.0.attn.proj", "vision_attn", "视觉输出投影"),
    NodeSpec("vision_mlp", "understander.vision_encoder.blocks.0.mlp", "vision_block", "视觉 MLP"),
    NodeSpec("vision_fc1", "understander.vision_encoder.blocks.0.mlp.linear_fc1", "vision_mlp", "视觉 fc1"),
    NodeSpec("vision_fc2", "understander.vision_encoder.blocks.0.mlp.linear_fc2", "vision_mlp", "视觉 fc2"),
    NodeSpec("vision_norm1", "understander.vision_encoder.blocks.0.norm1", "vision_block", "视觉 norm1"),
    NodeSpec("vision_norm2", "understander.vision_encoder.blocks.0.norm2", "vision_block", "视觉 norm2"),
    NodeSpec("vision_merger", "understander.vision_encoder.merger", "vision", "视觉 merger"),
    NodeSpec("vision_deepstack", "understander.vision_encoder.deepstack_merger_list", "vision", "deepstack merger 组"),
    NodeSpec("geom_memory", "understander.geometry_memory", "understander", "几何记忆编码器"),
    NodeSpec("geom_projector", "understander.geometry_projector", "understander", "几何 token 投影器"),
    NodeSpec("generator", "generator", "model", "生成流"),
    NodeSpec("gen_layers", "generator.layers", "generator", "MoT Generator 层组"),
    NodeSpec("gen_layer", "generator.layers.0", "gen_layers", "MoT Generator 层模板"),
    NodeSpec("gen_attn", "generator.layers.0.self_attn", "gen_layer", "MoT 生成流注意力"),
    NodeSpec("gen_q", "generator.layers.0.self_attn.add_q_proj", "gen_attn", "生成流 q 投影"),
    NodeSpec("gen_k", "generator.layers.0.self_attn.add_k_proj", "gen_attn", "生成流 k 投影"),
    NodeSpec("gen_v", "generator.layers.0.self_attn.add_v_proj", "gen_attn", "生成流 v 投影"),
    NodeSpec("gen_o", "generator.layers.0.self_attn.to_add_out", "gen_attn", "生成流输出投影"),
    NodeSpec("gen_q_norm", "generator.layers.0.self_attn.norm_added_q", "gen_attn", "生成流 q norm"),
    NodeSpec("gen_k_norm", "generator.layers.0.self_attn.norm_added_k", "gen_attn", "生成流 k norm"),
    NodeSpec("gen_mlp", "generator.layers.0.mlp_moe_gen", "gen_layer", "生成流 MLP"),
    NodeSpec("gen_gate", "generator.layers.0.mlp_moe_gen.gate_proj", "gen_mlp", "gate 投影"),
    NodeSpec("gen_up", "generator.layers.0.mlp_moe_gen.up_proj", "gen_mlp", "up 投影"),
    NodeSpec("gen_down", "generator.layers.0.mlp_moe_gen.down_proj", "gen_mlp", "down 投影"),
    NodeSpec("gen_ln1", "generator.layers.0.input_layernorm_moe_gen", "gen_layer", "生成流输入 norm"),
    NodeSpec("gen_ln2", "generator.layers.0.post_attention_layernorm_moe_gen", "gen_layer", "生成流注意力后 norm"),
    NodeSpec("gen_norm", "generator.norm_moe_gen", "generator", "生成流输出 norm"),
    NodeSpec("gen_vision_in", "generator.proj_in", "generator", "视频 latent 输入投影"),
    NodeSpec("gen_vision_out", "generator.proj_out", "generator", "视频 latent 去噪头"),
    NodeSpec("gen_time_proj", "generator.time_proj", "generator", "时间步投影"),
    NodeSpec("gen_time_embed", "generator.time_embedder", "generator", "时间步嵌入"),
    NodeSpec("gen_time_l1", "generator.time_embedder.linear_1", "gen_time_embed", "时间步 linear_1"),
    NodeSpec("gen_time_l2", "generator.time_embedder.linear_2", "gen_time_embed", "时间步 linear_2"),
    NodeSpec("gen_action_in", "generator.action_proj_in", "generator", "动作输入投影"),
    NodeSpec("gen_action_out", "generator.action_proj_out", "generator", "动作去噪头"),
    NodeSpec("gen_latent_in", "generator.latent_action_proj_in", "generator", "潜动作输入投影"),
    NodeSpec("gen_latent_out", "generator.latent_action_proj_out", "generator", "潜动作去噪头"),
    NodeSpec("gen_mobility_in", "generator.mobility_action_proj_in", "generator", "移动动作输入投影"),
    NodeSpec("gen_mobility_out", "generator.mobility_action_proj_out", "generator", "移动动作去噪头"),
    NodeSpec("gen_manip_in", "generator.manipulation_action_proj_in", "generator", "操作动作输入投影"),
    NodeSpec("gen_manip_out", "generator.manipulation_action_proj_out", "generator", "操作动作去噪头"),
    NodeSpec("vae", "vae", "model", "视频 VAE"),
    NodeSpec("vae_encoder", "vae.encoder", "vae", "VAE encoder"),
    NodeSpec("vae_enc_conv", "vae.encoder.conv_in", "vae_encoder", "encoder conv_in"),
    NodeSpec("vae_down", "vae.encoder.down_blocks", "vae_encoder", "encoder down blocks"),
    NodeSpec("vae_mid", "vae.encoder.mid_block", "vae_encoder", "encoder mid block"),
    NodeSpec("vae_enc_out", "vae.encoder.conv_out", "vae_encoder", "encoder conv_out"),
    NodeSpec("vae_quant", "vae.quant_conv", "vae", "quant conv"),
    NodeSpec("vae_post_quant", "vae.post_quant_conv", "vae", "post-quant conv"),
    NodeSpec("vae_decoder", "vae.decoder", "vae", "VAE decoder"),
    NodeSpec("vae_dec_conv", "vae.decoder.conv_in", "vae_decoder", "decoder conv_in"),
    NodeSpec("vae_dec_mid", "vae.decoder.mid_block", "vae_decoder", "decoder mid block"),
    NodeSpec("vae_up", "vae.decoder.up_blocks", "vae_decoder", "decoder up blocks"),
    NodeSpec("vae_dec_out", "vae.decoder.conv_out", "vae_decoder", "decoder conv_out"),
)


COMPACT_IDS: tuple[str, ...] = (
    "model",
    "understander",
    "und_embed",
    "vision",
    "vision_patch",
    "vision_blocks",
    "vision_block",
    "vision_merger",
    "vision_deepstack",
    "und_layers",
    "und_layer",
    "und_attn",
    "und_mlp",
    "und_ln1",
    "und_ln2",
    "und_norm",
    "und_rope",
    "und_lm_head",
    "geom_memory",
    "geom_projector",
    "generator",
    "gen_layers",
    "gen_layer",
    "gen_attn",
    "gen_mlp",
    "gen_ln1",
    "gen_ln2",
    "gen_norm",
    "gen_vision_in",
    "gen_vision_out",
    "gen_time_proj",
    "gen_time_embed",
    "gen_action_in",
    "gen_action_out",
    "gen_latent_in",
    "gen_latent_out",
    "gen_mobility_in",
    "gen_mobility_out",
    "gen_manip_in",
    "gen_manip_out",
    "vae",
    "vae_encoder",
    "vae_down",
    "vae_mid",
    "vae_quant",
    "vae_post_quant",
    "vae_decoder",
    "vae_up",
)


SPEC_BY_ID = {spec.node_id: spec for spec in SPECS}


def esc(value: str) -> str:
    return html.escape(value, quote=True).replace("\n", "<BR/>")


def load_model_yaml(path: Path) -> dict[str, Any]:
    from enactive.core.config.composition import model_section

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return dict(model_section(data))


def load_vae_config(model_yaml: dict[str, Any]) -> dict[str, Any]:
    vae_dir = Path(str(model_yaml["vae_path"])).expanduser()
    config_path = vae_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"VAE config.json not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return sanitize_vae_config(json.load(f))


def build_config(model_yaml: dict[str, Any], *, vae_config: dict[str, Any]) -> VideoActionFlowConfig:
    return VideoActionFlowConfig(
        transformer_cfg=default_qwen3vl_omni_transformer_cfg(),
        vae_config=vae_config,
        vae_pretrained_path=None,
        text_tokenizer_path=".",
        action_dim=int(model_yaml.get("action_dim", 16)),
        action_horizon=int(model_yaml.get("action_horizon", 8)),
        compute_dtype=str(model_yaml.get("compute_dtype", "bfloat16")),
        vae_scale_factor_temporal=int(vae_config.get("scale_factor_temporal", 4)),
        generator_visibility_mode=str(model_yaml.get("generator_visibility_mode", "all_visible")),
        generator_vision_frames_per_block=int(model_yaml.get("generator_vision_frames_per_block", 1)),
        generator_action_tokens_per_block=model_yaml.get("generator_action_tokens_per_block"),
        world_action=model_yaml.get("world_action"),
        understander_vit_enabled=bool(model_yaml.get("understander_vit_enabled", True)),
        image_pad_token_id=151655,
        visual_memory={"type": str(model_yaml.get("visual_memory_type", "native"))},
        geometry_memory=model_yaml.get("geometry_memory"),
    )


def build_empty_model(config_path: Path) -> LayerwiseModel:
    model_yaml = load_model_yaml(config_path)
    config = build_config(model_yaml, vae_config=load_vae_config(model_yaml))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with init_empty_weights():
            return LayerwiseModel(config, _skip_component_loading=True)


def has_submodule(model: nn.Module, path: str) -> bool:
    if not path:
        return True
    try:
        model.get_submodule(path)
    except AttributeError:
        return False
    return True


def get_submodule(model: nn.Module, path: str) -> nn.Module:
    return model if not path else model.get_submodule(path)


def module_signature(module: nn.Module) -> str:
    cls = module.__class__.__name__
    if isinstance(module, nn.Linear):
        return f"{cls}({module.in_features}->{module.out_features}, bias={module.bias is not None})"
    if isinstance(module, nn.Embedding):
        return f"{cls}({module.num_embeddings}, {module.embedding_dim})"
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        kernel = "x".join(str(v) for v in module.kernel_size)
        stride = "x".join(str(v) for v in module.stride)
        return f"{cls}({module.in_channels}->{module.out_channels}, k={kernel}, s={stride})"
    if isinstance(module, nn.ModuleList):
        n = len(module)
        if n:
            first = module[0].__class__.__name__
            same = all(child.__class__ is module[0].__class__ for child in module)
            return f"{cls}({n} x {first})" if same else f"{cls}({n})"
        return f"{cls}(0)"
    if cls == "DomainAwareLinear":
        input_size = getattr(module, "input_size", "?")
        output_size = getattr(module, "output_size", "?")
        domains = getattr(module, "num_domains", "?")
        return f"{cls}({input_size}->{output_size}, domains={domains})"
    if all(key in module.__dict__ for key in ("in_channels", "out_channels", "kernel_size")):
        kernel = getattr(module, "kernel_size")
        stride = getattr(module, "stride", "?")
        return f"{cls}({module.in_channels}->{module.out_channels}, k={kernel}, s={stride})"
    return cls


def collect_nodes(model: nn.Module) -> dict[str, tuple[NodeSpec, str]]:
    nodes: dict[str, tuple[NodeSpec, str]] = {}
    for spec in SPECS:
        if has_submodule(model, spec.module_path):
            nodes[spec.node_id] = (spec, module_signature(get_submodule(model, spec.module_path)))
    return nodes


def node_kind(
    node_id: str,
    variant_nodes: dict[str, tuple[NodeSpec, str]],
    other_nodes: dict[str, tuple[NodeSpec, str]],
    *,
    variant: str,
) -> str:
    variant_kind = "world_action" if variant == "world_action" else "cosmos"
    if node_id not in other_nodes:
        return variant_kind
    if variant_nodes[node_id][1] == other_nodes[node_id][1]:
        return "common"
    return variant_kind


def node_label(spec: NodeSpec, signature: str) -> str:
    path = spec.module_path or "<root>"
    return f"""<
<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="2">
  <TR><TD><FONT POINT-SIZE="14"><B>{esc(spec.zh_name)}</B></FONT></TD></TR>
  <TR><TD><FONT POINT-SIZE="11">{esc(signature)}</FONT></TD></TR>
  <TR><TD><FONT POINT-SIZE="9" COLOR="{PALETTE["muted"]}">{esc(path)}</FONT></TD></TR>
</TABLE>
>"""


def write_dot(
    *,
    variant: str,
    title: str,
    nodes: dict[str, tuple[NodeSpec, str]],
    other_nodes: dict[str, tuple[NodeSpec, str]],
    dot_path: Path,
) -> None:
    lines = [
        "digraph G {",
        'graph [rankdir="LR", bgcolor="#F8FAFC", pad="0.35", nodesep="0.28", ranksep="0.75",',
        f'       splines="line", outputorder="edgesfirst", fontname="{FONT_NAME}", fontpath="{FONT_DIR}",',
        f'       labelloc="t", fontsize="24", label=<{esc(title)}>];',
        f'node [shape="box", style="rounded,filled", fontname="{FONT_NAME}", margin="0.06,0.04"];',
        'edge [color="#64748B", penwidth="1.5", arrowsize="0.65"];',
    ]
    for node_id, (spec, signature) in nodes.items():
        kind = node_kind(node_id, nodes, other_nodes, variant=variant)
        lines.append(
            f'{node_id} [label={node_label(spec, signature)}, '
            f'fillcolor="{PALETTE[f"{kind}_fill"]}", color="{PALETTE[f"{kind}_edge"]}", penwidth="2"];'
        )
    for node_id, (spec, _) in nodes.items():
        parent_id = spec.parent_id
        if parent_id and parent_id in nodes:
            lines.append(f"{parent_id} -> {node_id};")
    lines.append("}")
    dot_path.write_text("\n".join(lines), encoding="utf-8")


def path_depth(path: str) -> int:
    if not path:
        return 0
    parts = [part for part in path.split(".") if not part.isdigit()]
    return max(0, len(parts) - 1)


def compact_kind(
    node_id: str,
    nodes: dict[str, tuple[NodeSpec, str]],
    other_nodes: dict[str, tuple[NodeSpec, str]],
    *,
    variant: str,
) -> str:
    return node_kind(node_id, nodes, other_nodes, variant=variant)


def compact_indent(path: str) -> str:
    depth = path_depth(path)
    return "&nbsp;" * (depth * 5)


def compact_tree_dot(
    *,
    variant: str,
    title: str,
    nodes: dict[str, tuple[NodeSpec, str]],
    other_nodes: dict[str, tuple[NodeSpec, str]],
) -> str:
    rows = [
        '<TR><TD COLSPAN="4" BORDER="0" CELLPADDING="12">'
        f'<FONT POINT-SIZE="22"><B>{esc(title)}</B></FONT></TD></TR>',
        '<TR>'
        '<TD BGCOLOR="#E2E8F0"><FONT POINT-SIZE="12">模块 / 层</FONT></TD>'
        '<TD BGCOLOR="#E2E8F0"><FONT POINT-SIZE="12">nn.Module 签名</FONT></TD>'
        '<TD BGCOLOR="#E2E8F0" COLSPAN="2"><FONT POINT-SIZE="12">module path</FONT></TD>'
        "</TR>",
    ]
    for node_id in COMPACT_IDS:
        if node_id not in nodes:
            continue
        spec, signature = nodes[node_id]
        kind = compact_kind(node_id, nodes, other_nodes, variant=variant)
        fill = PALETTE[f"{kind}_fill"]
        edge = PALETTE[f"{kind}_edge"]
        rows.append(
            "<TR>"
            f'<TD ALIGN="LEFT" BGCOLOR="{fill}" COLOR="{edge}" BORDER="2" CELLPADDING="7">'
            f'<FONT POINT-SIZE="13">{compact_indent(spec.module_path)}<B>{esc(spec.zh_name)}</B></FONT>'
            "</TD>"
            f'<TD ALIGN="LEFT" BGCOLOR="{fill}" COLOR="{edge}" BORDER="2" CELLPADDING="7">'
            f'<FONT POINT-SIZE="12">{esc(signature)}</FONT>'
            "</TD>"
            f'<TD ALIGN="LEFT" BGCOLOR="{fill}" COLOR="{edge}" BORDER="2" CELLPADDING="7" COLSPAN="2">'
            f'<FONT POINT-SIZE="10" COLOR="{PALETTE["muted"]}">{esc(spec.module_path or "<root>")}</FONT>'
            "</TD>"
            "</TR>"
        )
    return "\n".join(
        [
            "digraph G {",
            'graph [bgcolor="#F8FAFC", pad="0.25", fontname="' + FONT_NAME + '", fontpath="' + str(FONT_DIR) + '"];',
            'node [shape="plain", fontname="' + FONT_NAME + '"];',
            'module_table [label=<',
            '<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="5" CELLPADDING="5" BGCOLOR="#F8FAFC">',
            *rows,
            "</TABLE>",
            ">];",
            "}",
        ]
    )


def render(dot_path: Path, svg_path: Path, png_path: Path) -> None:
    subprocess.run(["dot", "-Tsvg", str(dot_path), "-o", str(svg_path)], check=True)
    subprocess.run(["dot", "-Tpng", str(dot_path), "-o", str(png_path)], check=True)


def write_outputs(*, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    models = {
        "video_action_flow": build_empty_model(VIDEO_ACTION_CONFIG),
        "world_action": build_empty_model(WORLD_ACTION_CONFIG),
    }
    full_names = {
        "video_action_flow": "Layerwise video-action-flow",
        "world_action": "Layerwise video-action-flow (world action)",
    }
    stems = {
        "video_action_flow": "layerwise_video_action_flow",
        "world_action": "layerwise_video_action_flow_world_action",
    }
    node_maps = {name: collect_nodes(model) for name, model in models.items()}

    for name, model in models.items():
        print_path = out_dir / f"{stems[name]}_nn_module_print.txt"
        print_path.write_text(repr(model) + "\n", encoding="utf-8")

        other = "world_action" if name == "video_action_flow" else "video_action_flow"
        dot_path = out_dir / f"{stems[name]}_module_tree_from_print.dot"
        svg_path = out_dir / f"{stems[name]}_module_tree_from_print.svg"
        png_path = out_dir / f"{stems[name]}_module_tree_from_print.png"
        write_dot(
            variant=name,
            title=f"{full_names[name]} nn.Module 结构树",
            nodes=node_maps[name],
            other_nodes=node_maps[other],
            dot_path=dot_path,
        )
        render(dot_path, svg_path, png_path)

        table_dot_path = out_dir / f"{stems[name]}_module_table_from_print.dot"
        table_svg_path = out_dir / f"{stems[name]}_module_table_from_print.svg"
        table_png_path = out_dir / f"{stems[name]}_module_table_from_print.png"
        table_dot_path.write_text(
            compact_tree_dot(
                variant=name,
                title=f"{full_names[name]} print(model) 摘要",
                nodes=node_maps[name],
                other_nodes=node_maps[other],
            ),
            encoding="utf-8",
        )
        render(table_dot_path, table_svg_path, table_png_path)
        print(print_path)
        print(dot_path)
        print(svg_path)
        print(png_path)
        print(table_dot_path)
        print(table_svg_path)
        print(table_png_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    write_outputs(out_dir=args.out_dir)


if __name__ == "__main__":
    main()
