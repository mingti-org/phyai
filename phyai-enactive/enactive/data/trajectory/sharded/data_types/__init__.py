"""自动扫描并注册目录内所有数据集类型定义。

每个 .py 文件（排除 __init__）在 import 时会执行模块级的
``register_dataset_type()`` 调用，完成自动注册。

新增数据集类型只需在本目录内新建文件即可，无需修改其他代码。
"""

import importlib
import pkgutil

# 遍历本目录下所有子模块并 import → 触发注册
for _info in pkgutil.iter_modules(__path__):
    if not _info.name.startswith("_"):
        importlib.import_module(f".{_info.name}", __package__)
