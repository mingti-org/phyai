from __future__ import annotations

import argparse

from . import launch


def main() -> None:
    parser = argparse.ArgumentParser(description="统一轨迹数据工作台")
    parser.add_argument("sources", nargs="*", help="LeRobot 数据目录或 Enactive data YAML")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--format-spec")
    parser.add_argument("--include-demo", action="store_true")
    parser.add_argument("--workspace", help="标注工作区目录；默认 outputs/data/studio_annotations")
    parser.add_argument("--materialize-root", help="剪辑后 LeRobot v3 输出目录；默认 outputs/data/curated")
    parser.add_argument("--read-only", action="store_true", help="关闭全部写入和标注编辑 API")
    args = parser.parse_args()
    launch(
        args.sources,
        host=args.host,
        port=args.port,
        format_spec=args.format_spec,
        include_demo=args.include_demo,
        workspace=args.workspace,
        read_only=args.read_only,
        materialize_root=args.materialize_root,
    )


if __name__ == "__main__":
    main()
