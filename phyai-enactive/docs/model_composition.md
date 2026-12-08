# 安装自检

本页只说明无需 GPU、网络或私有数据的安装诊断，不承担训练配置、模型组合或真实 checkpoint 验证。

## 一条命令

```bash
enactive doctor smoke
```

该命令使用 wheel 内固定 tiny fixture，验证：

1. console script 和 Python package 可导入；
2. tiny model/data/runtime preset 可以解析和严格校验；
3. tiny checkpoint 能通过公共 `load_enactive_model()` 加载；
4. `EnactiveBase.get_action()` 能在 CPU 上完成一次推理；
5. 结果能写入独立 workspace。

它只验证软件合同，不代表真实 checkpoint、GPU kernel 或任务性能。

## CI 分步定位

CI 将一条命令展开为三步，便于定位失败层：

```bash
enactive doctor smoke setup --workspace outputs/tmp/enactive-smoke
enactive config validate \
  --model smoke-tiny --data smoke-tiny --runtime smoke-tiny \
  --strict-paths
enactive doctor smoke run --workspace outputs/tmp/enactive-smoke
```

| 步骤 | 失败通常说明 |
|---|---|
| `setup` | wheel 缺少固定 fixture 或 workspace 无法写入 |
| `config validate` | preset、YAML、路径或组件合同不一致 |
| `run` | checkpoint load、processor、model forward 或 `get_action()` 合同失败 |

`enactive/evaluation/diagnostics/fixtures/smoke/` 是随 wheel 发布的固定小输入，不是公开 benchmark。

## 诊断边界

| 问题 | 去哪里 |
|---|---|
| model/data/runtime 配置或组件组合失败 | [配置体系](configuration/index.md)、[CLI 参考](cli.md)与[通用能力与组件](architecture/components/index.md) |
| 下载、转换和验证真实第三方权重 | [公开模型](golden_path.md) |
| 安装正常，准备启动训练 | [快速开始](quickstart.md) |
