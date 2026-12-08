from __future__ import annotations

import argparse

from .deploy import add_client_args, deploy_client, render_videos


def register(parser: argparse.ArgumentParser) -> None:
    from .eval import (
        add_closed_loop_args,
        add_evtbench_pool_args,
        add_habitat_pool_args,
        add_hm3d_pool_args,
        add_insight_pool_args,
        add_ovon_pool_args,
        eval_closed_loop,
        eval_evtbench,
        eval_habitat,
        eval_hm3d,
        eval_insight,
        eval_ovon,
    )
    from .launch import add_server_args, add_server_runtime_args, launch_server

    sub = parser.add_subparsers(dest="online_command", required=True)
    p_server = sub.add_parser("server", help="启动 policy server，给 Habitat/Go2/UE client 连接。")
    add_server_args(p_server)
    p_server.set_defaults(func=launch_server)

    p_client = sub.add_parser("client", help="启动真实世界/仿真 client（Go2/Habitat/UE），连接 online server。")
    add_client_args(p_client)
    p_client.set_defaults(func=deploy_client)

    p_closed = sub.add_parser(
        "closed-loop",
        help="托管 closed-loop：启动 server，并在有本机 hook 时启动 client。",
    )
    add_closed_loop_args(p_closed, include_simulator=True)
    p_closed.set_defaults(func=eval_closed_loop)

    p_habitat = sub.add_parser("habitat", help="多 GPU Habitat closed-loop worker pool。")
    add_habitat_pool_args(p_habitat)
    p_habitat.set_defaults(func=eval_habitat)

    p_evtbench = sub.add_parser("evtbench", help="多 GPU EVTBench worker pool。")
    add_evtbench_pool_args(p_evtbench)
    p_evtbench.set_defaults(func=eval_evtbench)

    p_insight = sub.add_parser("insight", help="INSIGHT 原生导航评测 worker pool。")
    add_insight_pool_args(p_insight)
    p_insight.set_defaults(func=eval_insight)
    p_hm3d = sub.add_parser("hm3d", help="多 GPU HM3D ObjectNav v2 worker pool。")
    add_hm3d_pool_args(p_hm3d)
    p_hm3d.set_defaults(func=eval_hm3d)

    p_ovon = sub.add_parser("ovon", help="多 GPU HM3D-OVON worker pool。")
    add_ovon_pool_args(p_ovon)
    p_ovon.set_defaults(func=eval_ovon)

    for managed in (p_closed, p_habitat, p_evtbench, p_insight, p_hm3d, p_ovon):
        add_server_runtime_args(managed)

    p_render = sub.add_parser("render-videos", help="重渲染 online client 输出视频。")
    p_render.add_argument("--output", required=True, help="online client 输出目录。")
    p_render.add_argument("--fps", type=float, default=2.0, help="重渲染视频 fps。")
    p_render.set_defaults(func=render_videos)
