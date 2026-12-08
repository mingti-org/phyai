# 安装 EVTBench 仿真环境

在 Linux x86_64 上使用仓库的 CPython 3.10 `.venv`。EVTBench 使用 TrackVLA 定制的 Habitat-Lab 0.3.1、带 Bullet 的 Habitat-Sim 0.3.1 和 `simple-pid==2.0.1`。`--env-root` 指向 TrackVLA 源码、配置与场景资产。单 client、批量评测、DAgger 和 shell hook 都使用这套 Python 依赖。

在 Enactive 仓库根执行。准备 Git、C++ 编译器、Python 3.10 开发头文件、EGL 和 OpenGL 开发库。在 Ubuntu 上对应 `build-essential python3.10-dev libegl1-mesa-dev libgl1-mesa-dev`。

```bash
git submodule update --init benchmarks/EVTBench
SDK=outputs/cache/evtbench/habitat-sim
git clone --branch v0.3.1 --depth 1 https://github.com/facebookresearch/habitat-sim.git "$SDK"
git -C "$SDK" submodule update --init --recursive --jobs 4 -- src/deps
uv sync --locked --group evtbench
.venv/bin/enactive doctor --evtbench
```

已有源码时可跳过 `git clone`。构建读取的 Habitat-Sim commit 为 `3d6d67d6deae4ab2472cc84df7a3cef1503f606d`。`uv` 用同一次 headless EGL/Bullet 构建打包 Habitat-Sim、Magnum 和 Corrade，并用 pybind11 2.13.6 对接 NumPy 2。可通过 `CMAKE_BUILD_PARALLEL_LEVEL` 设置编译并行度。若同一仓库还运行 policy server，给 `uv sync` 同时传入所用依赖组。

`doctor --evtbench` 载入 TrackVLA 的配置注册代码、检查已安装的 SDK 版本和 Bullet，并用 Magnum 向 Habitat-Sim 的相机参数写入向量。这个检查可在准备场景前运行。完整评测另需 TrackVLA 对应 split 的 episode、场景和人物资产。运行命令见 [CLI 参考](../cli.md)，动作和坐标合同见 [仿真接入](simulator.md#evtbench)。
