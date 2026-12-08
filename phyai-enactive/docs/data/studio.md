# 轨迹数据工作台

轨迹数据工作台是导航、机械臂操作和全身控制共用的数据检查、剪辑与语义标注入口。它直接读取原始 LeRobot v2.x/v3.x episode，自动把相机、空间位置、姿态和高维状态映射到统一页面合同；原始数据源始终只读，编辑结果以 JSON sidecar 写入独立工作区，只有显式物化时才生成新的 LeRobot v3 数据集。工作台不会构建训练 DataLoader、执行训练 transform 或加载模型。v2.x 的逐 episode parquet/video 和 v3.x 的共享 parquet/video shard 由同一个 source adapter 读取；只下载部分 v3 shard 时只枚举本地资产完整的 episode。

## 启动

不传数据源时打开内置多形态演示，其中包含四镜头导航、双臂操作，以及“左右臂末端轨迹 + 当前五指骨架”的全身控制：

```bash
enactive data studio
```

打开一个 LeRobot 数据目录：

```bash
enactive data studio datasets/openpi/libero
```

打开包含多个 LeRobot v3 子目录的数据集合：

```bash
enactive data studio datasets/vla_lerobot
```

默认标注保存在 `outputs/data/studio_annotations`，物化数据集写入 `outputs/data/curated`。也可以显式指定路径，或关闭全部写 API：

```bash
enactive data studio datasets/vla_lerobot \
  --workspace outputs/data/studio_annotations \
  --materialize-root outputs/data/curated
enactive data studio datasets/vla_lerobot --read-only
```

同时比较导航与操作数据，并保留内置演示：

```bash
enactive data studio \
  datasets/upload/125cm_30deg/VLN-CE-r2r \
  datasets/openpi/libero \
  --include-demo \
  --read-only \
  --host 0.0.0.0 \
  --port 8050
```

也可以传 data preset 或 YAML。YAML 中每个 trajectory adapter 条目会成为独立数据源；`vqa_jsonl` 没有连续机器人状态，因此不会进入工作台：

```bash
enactive data studio openpi__libero__h10
enactive data studio scripts/configs/data/openpi__libero__h10.yaml
```

默认地址为 `http://127.0.0.1:8050`。写模式只允许绑定 loopback 地址；需要从其他机器访问时必须使用 `--read-only --host 0.0.0.0`，并按部署环境配置防火墙或反向代理。

## 页面组成

页面中的所有视图共享同一个回合和当前帧。切换数据源时，工作台优先选择本地可播放回合中状态运动跨度最大的一个；LeRobot 元数据没有逐回合统计时退回到帧数最多的回合。下拉框以“推荐”标识该回合，用户仍可切换到任意其他回合。推荐逻辑只读取 episode 元数据，不按机器人或数据集名称写分支，也不会为了选回合扫描大型样本文件。

| 区域 | 内容 |
|---|---|
| 三维轨迹 | 状态实线与动作目标虚线；支持末端、左右臂、夹爪中心、机体中心和物体等类别筛选；已注册的整机、双臂、单臂、夹爪、三指或五指手显示当前帧关节骨架，但骨架节点不生成历史轨迹；相机同样只显示当前帧位置、朝向或完整方锥，不绘制相机历史轨迹 |
| 同步画面 | episode 内全部 image/video 字段，可独立显示或隐藏；video 连续播放使用浏览器原生媒体管线与 HTTP Range，暂停、拖动和逐帧分析使用精确 JPEG；每路相机都报告分辨率，并分别报告位置与 FOV 的数值、来源或“不可辨识” |
| 时间轴 | 单帧步进、连续播放和 0.25 到 4 倍速；同步推进三维标记、相机、二维平面和信号指针 |
| 二维轨迹平面 | 每个语义位置拥有一个紧凑的 XY、XZ 或 YZ 平面；对应状态实线和动作目标虚线共享坐标轴；LIBERO 的末端与夹爪中心是同一个空间通道，不重复绘图 |
| 状态与动作通道 | 按语义维度拆图；LIBERO OSC 状态响应实线与动作命令虚线使用相同控制单位和纵轴，同时报告相关性、单步增益和响应延迟 |
| 格式映射 | 原始字段、形状、自动识别结果和轴标签；可导出标准化 episode JSON |
| 剪辑与语义标注 | 设置保留区间，维护可排序的多轨子任务片段、顺序/可交换执行合同、任务/尝试结果、RoboFAC 失败类型、结果谓词、纠正经验、逐帧备注和各相机框选；支持撤销、重做、自动保存、标注 JSON 导出和 LeRobot v3 物化 |

## 分钟上手

下面的无声演示使用仓库中的真实 `datasets/vla_lerobot` 数据，完整走过选择回合、裁剪、拆分子任务、划分片段、标记失败与重试、添加备注和框选、保存、物化、查看格式映射及分析图。可暂停视频，对照后面的逐步教程操作。

[![Trajectory Studio 完整操作演示](../assets/images/trajectory-studio/studio-overview.png)](../assets/videos/trajectory-studio-walkthrough.mp4)

*点击封面播放真实数据操作录屏，时长 43 秒，无音频。视频中的临时输出目录只用于制作文档；正常启动时默认物化到 `outputs/data/curated`。*

### 第 1 步：以可编辑模式启动

在仓库根目录执行：

```bash
enactive data studio datasets/vla_lerobot \
  --workspace outputs/data/studio_annotations \
  --materialize-root outputs/data/curated \
  --port 8050
```

打开终端打印的 `http://127.0.0.1:8050`。顶部连接状态显示“就绪”，标注区显示“未修改”或“已保存 · rN”，即表示可编辑。首次打开某个回合时不创建文件；发生第一次有效修改并自动保存后才生成 sidecar。

只想审阅数据和已有标注时使用：

```bash
enactive data studio datasets/vla_lerobot \
  --workspace outputs/data/studio_annotations \
  --read-only --host 0.0.0.0 --port 8050
```

只读模式仍会从 `--workspace` 读取已有 sidecar，但所有编辑和物化控件都会禁用。服务本身不提供身份认证；远程开放端口时应只用只读模式，并由防火墙或反向代理限制访问。

### 第 2 步：选择数据源和回合

1. 用顶部左侧第一个下拉框选择数据集。直接传 `datasets/vla_lerobot` 时，它的每个直接子目录会成为一个来源。
2. 用第二个下拉框选择 episode。标有“推荐”的 episode 是基于元数据选择的高运动跨度或长回合，适合作为首轮检查起点。
3. 核对左侧的任务指令、帧数、FPS 和机器人类型。任务错误时先在下方“总任务”中修正，原始元数据不会被改写。
4. 用“状态/动作”和位置类别开关过滤三维轨迹；用相机开关隐藏暂时不看的视频。所有可见画面、轨迹标记和信号指针始终共享当前帧。

![Trajectory Studio 加载 vla_lerobot 后的来源、回合、三维轨迹和三路相机总览](../assets/images/trajectory-studio/studio-overview.png)

*加载完成后的总览。先核对来源、推荐回合、任务、帧数、FPS、机器人类型和相机，再开始剪辑。*

三维场景可用鼠标左键旋转、滚轮缩放、右键平移；右上角靶心按钮让全部可见轨迹重新适配视野。“支撑坐标”用于保留机器人与物体的真实空间关系，“逐轨归零”只比较每条轨迹形状，“源坐标”用于检查数据集原坐标。二维轨迹可在 `XY / XZ / YZ` 间切换。右上角 `≡` 打开原始字段到相机、轨迹和信号的映射，顶部第一个 `⇩` 导出当前标准化 `EpisodeView` JSON，`◐` 切换亮色、暗色或跟随系统主题。

### 第 3 步：播放并找到有效区间

使用 `‹ / ▶ / ›` 逐帧、播放或前进，拖动主时间轴快速 seek，速度下拉框支持 `0.25× / 0.5× / 1× / 2× / 4×`。键盘 `Space` 播放/暂停，`← / →` 单帧移动；光标在输入框中时这些快捷键不会触发。

找到动作真正开始的帧后点击 `[ IN` 或按 `I`，找到动作结束的帧后点击 `OUT ]` 或按 `O`。`↺` 恢复完整回合。页面显示的 `F1` 从 1 开始，sidecar JSON 中的 `start_frame / end_frame / frame` 是从 0 开始的 source frame index；两者均表示包含端点的闭区间。缩小 crop 会自动裁掉区间外片段，并截短跨越边界的片段。

![将回合裁剪到 F81 至 F170 并创建四个语义子任务](../assets/images/trajectory-studio/studio-crop-subtasks.png)

*示例将原始回合保留为 F81-F170，并创建“接近物体、对准并抓取、移动到目标、释放并撤离”四个子任务。*

### 第 4 步：创建和整理子任务

1. 在“新增 semantic subtask”输入语义动作，例如“对准并抓取”，按 `Enter` 或点 `+`。
2. 单击子任务将它设为当前轨道。双击名称可编辑，`↑ / ↓` 调整顺序，`×` 删除子任务及其片段和结果记录。
3. 选择“顺序”表示必须按列表顺序完成；选择“可交换”表示允许换序。
4. 单击一个子任务但不选片段时，可标记子任务级结果：成功、执行失败、跳过或本回合不适用。可交换任务中的“跳过”还可以勾选“目标由其他步骤完成”，列表会显示“换序完成”。
5. 用“回合结果”的成功、失败或复核标记整个 episode；再次点击当前状态可清除它。

### 第 5 步：划分动作片段和多次尝试

选中子任务，把播放头移到片段起点，然后点击“+ 片段”、按 `N`，或双击对应轨道。新片段默认约为 1 秒，并自动限制在 crop 的未占用区间内。拖动片段中部可整体移动，拖动左右手柄可改起止帧；所有轨道共用同一条时间合同，因此片段不能互相重叠。单击片段后可用“删除片段”或 `Delete / Backspace` 删除。

同一子任务可以有多个不重叠片段，用于表达失败后重试。选中某个片段再标“成功”或“执行失败”，结果会记在这一次尝试上；直接选子任务而不选片段，结果则记在整个子任务上。当同一子任务同时含失败和成功片段时，列表自动汇总为“失败后成功”。

![三个连续子任务片段、失败原因、结果谓词和纠正经验](../assets/images/trajectory-studio/studio-segments-outcomes.png)

*片段覆盖裁剪区间；选中的尝试标记了位置偏差与抓取错误，并记录可机器检查的结果谓词和纠正经验。*

“执行失败”支持多选六类原因：位置偏差、姿态偏差、抓取错误、目标错误、时机错误和步骤遗漏。“结果谓词”用于记录目标条件，例如 `holding(cube)` 或 `in(cube, tray)`；“纠正经验”填写下次应如何修正。它们既可用于人工复核，也能成为后续筛选、失败建模或经验学习的结构化依据。

### 第 6 步：添加逐帧备注和相机框选

把播放头停在问题帧，在右侧“帧备注”输入文本并点“添加”。点击备注的 `Fxx` 可跳回该帧，双击文本编辑，`×` 删除。

框选时先输入对象标签，点击“框选”，再在目标相机画面上按住左键拖出矩形。再次点击“取消框选”可退出等待状态，列表中的 `×` 删除框。框选绑定相机字段和 source frame，坐标以相对图像宽高的 `0..1` 归一化值保存，所以不依赖浏览器窗口尺寸。

![在前视相机当前帧上框选绿色方块](../assets/images/trajectory-studio/studio-camera-box.png)

*先输入“绿色方块”，再在前视相机上拖拽；橙色矩形和标签表示当前帧已保存的框选。*

### 第 7 步：保存、撤销和导出

每次编辑后页面等待约 650 ms 自动保存，状态从“未保存”变为“已保存 · rN”。每次成功写入 revision 加一；顶部 `●` 或 `Ctrl/Cmd+S` 可立即保存。`↶ / Ctrl/Cmd+Z` 撤销，`↷ / Ctrl/Cmd+Y` 或 `Ctrl/Cmd+Shift+Z` 重做；当前页面最多保留 80 个本地历史状态。
通过 API 重置标注时，工作区保存一份新的默认标注并递增 revision。多个 Studio 实例共用工作区时，文件锁会串行处理版本检查和发布。保存与物化请求的 JSON `revision` 必须是非负整数，保存的 `schema_version` 也必须是整数。格式错误返回 `400`，持有旧 revision 的请求返回 `409`。

两个 `⇩` 不能混用：页面顶部的按钮导出标准化 episode 数据，标注区右上角的按钮只导出 annotation sidecar JSON。sidecar 包含源身份和 provenance，可单独审阅或进入数据治理流程；它不会复制原视频和 parquet。切换来源或回合前页面会先保存；若其他页面已写入更高 revision，会提示冲突并阻止切换，刷新页面加载最新版本后再继续。

![帧备注、框选列表、保存 revision 和 LeRobot v3 物化状态](../assets/images/trajectory-studio/studio-notes-materialize.png)

*右侧保留逐帧证据；标注区顶部显示 revision 和物化结果，源数据始终不被覆盖。*

### 第 8 步：物化为可训练的 LeRobot v3

物化前检查以下条件：来源必须是 LeRobot v3；“总任务”不能为空；crop 合法；没有子任务时整段使用总任务；存在子任务时，所有片段必须无重叠、无空洞地覆盖整个 crop。结果标签不改变帧是否保留，只作为 annotation provenance 一起落盘。

点击“物化 LeRobot v3”，等待状态显示“已物化 · rN”。输出目录默认是：

```text
outputs/data/curated/<dataset>__episode-<episode-id>__r<revision>
```

新目录包含重建后的 `meta/info.json`、`meta/tasks.parquet`、`meta/episodes/`、`meta/stats.json`、帧 parquet 和裁剪后视频，并保存 `meta/studio_annotation.json` 与 `meta/materialization.json`。工作台重读时显示标注的总任务，每帧 `task_index` 对应所在子任务片段。同一 revision 的输出已存在时会拒绝覆盖，继续修改并保存得到新 revision 后再物化，或更换 `--materialize-root`。

先用另一个端口只读复查新数据：

```bash
enactive data studio \
  outputs/data/curated/<dataset>__episode-<episode-id>__r<revision> \
  --read-only --port 8052
```

确认相机、帧数和任务无误后，可在训练 data YAML 中直接指向它：

```yaml
datasets:
  - adapter: joint_position
    path: outputs/data/curated/<dataset>__episode-<episode-id>__r<revision>
    image_views:
      base: observation.images.front
      left_wrist: observation.images.left
      right_wrist: observation.images.right
    require_all_episodes: true
```

相机键必须以物化数据集 `meta/info.json` 中的真实 feature 为准；数据集没有某路相机时删除对应映射。

### 第 9 步：检查格式和运动响应

点击顶部 `≡` 查看每个原始字段的 shape、识别结果和轴标签。预期的相机被识别为信号、位置被忽略或轴名不对时，不要直接物化；先补数据元数据或用后文的 `--format-spec` 显式声明。

![Trajectory Studio 格式映射对话框中的字段、形状、识别结果和轴标签](../assets/images/trajectory-studio/studio-format-mapping.png)

*格式表保留原始字段身份，同时说明工作台将其识别为相机、轨迹、信号还是注释。*

页面底部的二维轨迹和状态/动作通道跟随播放头同步移动。用二维平面检查轨迹形状、目标和响应的偏移；用信号图检查波形、单位、相关性、单步增益和延迟。这些图用于定位可疑数据，不会对 parquet 做归一化或修改训练合同。

![二维轨迹平面以及状态与动作响应分析图](../assets/images/trajectory-studio/studio-analysis.png)

*同一语义位置的状态实线与动作虚线共享坐标轴；信号指针与当前相机帧、三维场景完全同步。*

### 快捷键

| 快捷键 | 功能 |
|---|---|
| `Space` | 播放或暂停 |
| `← / →` | 上一帧 / 下一帧 |
| `I / O` | 当前帧设为 crop 起点 / 终点 |
| `N` | 在当前子任务和当前帧新增约 1 秒片段 |
| `Delete / Backspace` | 删除选中片段 |
| `Ctrl/Cmd+S` | 立即保存标注 |
| `Ctrl/Cmd+Z` | 撤销 |
| `Ctrl/Cmd+Y`、`Ctrl/Cmd+Shift+Z` | 重做 |

### 常见问题

| 现象 | 原因与处理 |
|---|---|
| 提示目录中没有 LeRobot 数据集 | 传入目录本身或其直接子目录必须含 `meta/info.json`；检查路径和软链接目标是否完整 |
| 编辑 API 返回 `403` 或控件显示只读 | 当前使用了 `--read-only`；本机编辑需去掉该参数并绑定 `127.0.0.1` |
| 保存提示 `409` 或“保存冲突” | 另一个页面已保存更高 revision；刷新加载最新 sidecar，再重做本页尚未保存的修改 |
| 物化按钮禁用 | 只读模式、内置演示、LeRobot v2.x 或当前正在保存；只有可编辑的 LeRobot v3 source 可物化 |
| 物化提示片段有空洞或重叠 | 调整片段左右边界，使它们从 crop 起点到终点逐帧且只覆盖一次 |
| 物化提示目录已存在 | 同一 dataset、episode 和 revision 不覆盖；保存新修改得到新 revision，或换输出根目录 |
| 相机或 episode 缺失 | v3 只枚举本地 parquet/video shard 完整的回合；补齐数据文件，并核对 `meta/info.json` 声明 |
| 三维区域显示 WebGL 错误 | 启用浏览器硬件加速并使用支持 WebGL 2 的浏览器；相机、标注和时间轴仍可独立使用 |

完成一次标注后，至少应确认：总任务准确，crop 只保留有效动作，子任务与片段语义一致，片段完整覆盖 crop，失败原因和纠正经验可理解，关键帧证据已备注或框选，状态显示最新 revision，物化结果已在另一端口只读复查。

## 标注与物化合同

工作台不修改 parquet、视频或源元数据。每个 source/episode 的编辑结果写入工作区中的独立 JSON，包含 source identity、任务、闭区间 crop、子任务、片段、标签、逐帧备注、二维框选、revision 和 provenance。子任务结果区分 `success / execution_failure / skipped / not_applicable`，单次尝试只接受成功或执行失败；执行失败可多选位置偏差、姿态偏差、抓取错误、目标错误、时机错误和步骤遗漏，并记录 outcome predicate 与 corrective lesson。`ordering=sequential` 时跳过即失败，`permutable` 时可用 `goal_met_elsewhere` 表示换序完成。保存使用原子替换和 revision 冲突检查；浏览器自动保存，也可用顶部保存按钮或 `Ctrl/Cmd+S` 手动提交。

crop 和片段的起止帧都是包含端点的 source frame index。片段可移动、缩放并放在多条轨道上；所有轨道上的片段都不能互相重叠。只有 LeRobot v3 source 支持物化。没有子任务时，物化后的全部帧使用 episode 总任务；存在子任务时，片段必须无重叠、无空洞地覆盖整个 crop，并为每帧写入对应 `task_index`。物化过程裁剪 parquet 和全部视频、重建 episode/task/stats 元数据，并在新目录保存 `studio_annotation.json` 与 `materialization.json`，因此现有 `joint_position` 等 adapter 可直接读取结果且能追溯源数据。原始 source 不会被覆盖。

默认使用 episode 级“首帧机器人支撑坐标系”。`EpisodeView.support_frame` 是三维与二维视图唯一的坐标合同：`+X` 朝首帧机器人前方、`+Y` 朝左、`+Z` 朝上，单位为米。后端对所有状态、动作、物体、方向向量、夹爪开合轴和灵巧手关节点应用同一个刚体变换，前端不再按构型猜零点或朝向，因此左右手、双脚、末端高度和物体之间的相对位置不会丢失。

原点按可用观测分级确定。人形或足式机器人使用首帧根部的 XY 与足端支撑面 Z；轮式底盘、移动操作平台和固定机械臂使用首帧 base/root 在支撑面上的投影。首帧根部方向优先定义前向，其次使用根部运动方向；双足或双末端的左右几何用于补充横向与前向。

全身数据优先读取显式 root/base/pelvis 位置与姿态，并把全部 FK 点变换到该实测根轨迹。只有完整关节角和已注册足端运动学、但没有 floating-base pose 时，后端以支撑足接触不动假设恢复 episode 固定的平面根轨迹；骨盆、双手、双脚和动作目标共享该轨迹，但 UI 必须标记为“运动学估计”，不能冒充动捕、里程计或仿真器实测值。固定双臂平台使用已注册的真实基座安装几何，基座轨迹保持不动；左右末端保留相对于同一基座的物理间距。缺少 root/base/feet 的数据仍转换为相同 FLU 数学形式，但标记为“局部估计”，不能用于跨机器人绝对位置比较。

支撑坐标只统一空间可视化，不改变训练动作合同。G1 的 canonical 训练输出仍是 35 维混合 WBC 命令：左右臂是相对当前关节状态的增量，手、腰、基座高度和导航命令是绝对控制量。只有先按 checkpoint/profile 合同反归一化、把手臂增量还原为物理关节目标，才能通过同一 G1 FK 显示腕部动作目标；`navigate_command` 是速度与转向命令，没有 root pose 或环境 rollout 时不能积分并冒充骨盆实测轨迹。

页面分别报告原点、根轨迹、朝向和尺度质量。没有 floating-base pose 的 G1 显示“原点运动学估计、根轨迹运动学估计、朝向运动学估计、尺度模型确定”；显式 root pose 与模型足端组合时显示“根位姿实测 / 足端模型”。只有末端且没有坐标元数据的数据显示“原点局部估计”，显式 format spec 则显示朝向和尺度“显式声明”。四个判断不能合并为一个笼统的“已标定”，避免把部分可信的坐标系冒充完整外部标定。

“支撑坐标”是默认分析视图；“逐轨归零”只比较单条轨迹形状，会有意抹去通道间的空间关系；“源坐标”通过 `support_frame` 中保存的逆刚体变换还原数据集原坐标，用于检查外部标定。三种视图共享同一份规范轨迹，不保存或维护第二份空间数据。

LIBERO 的 8 维 state 最后两维是 Panda 左右 finger joint 的 qpos，它们共同描述一个夹爪；7 维 action 的最后一维是这个夹爪统一的开合命令。数据不提供独立的夹爪中心世界位姿，夹爪中心就是 EEF，因此工作台只绘制“末端 / 夹爪中心”的状态与动作目标两条真实空间轨迹，不生成重复轨迹或虚构工具偏移。当前帧横杆沿真实闭合轴连接两指端点，间距等于实际或目标开度，闭合时收缩到中心；不会再把两指端点沿 episode 的运动画成额外轨迹。状态使用小实心点，动作目标使用小空心点，实时数值和信号图继续给出精确开度。OSC 动作前三维乘以 `0.05 m`、旋转向量乘以 `0.5 rad` 得到每帧末端动作目标；状态侧用 `state[t+1] - state[t]` 计算实际响应并除以同一尺度后再画图。夹爪命令 `-1/+1` 分别表示张开/闭合。原始 parquet 和训练合同不做任何变换。

其他机械臂复用同一夹爪语义解析器。后端按“米制开度、显式 normalized/scale、open/width 语义、左右对称 7 轴结构推断”的质量顺序选择状态与动作开度，并按左右侧附着到同源的 EEF 轨迹。无量纲开度在 UI 中显示百分比，三维横杆只按场景尺度绘制示意开合；米制开度才按真实长度绘制。结构推断只在每侧连续 7 轴、末轴小范围非负且其余关节具有明显角度运动时成立，并标为“推断”。没有 EEF 位姿或可追溯 FK 时仍保留并标注夹爪信号，但不会虚构三维夹爪位置。

状态响应与动作命令不应被强制归一到相同振幅：命令表示每个控制周期提交给 OSC 的相对目标，响应表示该周期后实际实现的位姿变化。相关性反映方向和波形是否一致，单步增益反映实际响应与命令的幅度比例，响应延迟报告 `0-5` 帧内相关性最高的偏移。夹爪是离散开合命令，不计算这组三项连续跟踪指标。低增益本身不能证明 PID 参数错误；只有结合持续偏差、明显振荡、过冲、饱和和任务失败，才能判断需要调整控制器。

同步画面只是共享时间轴的独立视频，不做拼接或视觉融合。正常播放时，video 字段直接使用浏览器原生 `<video>` 与 `/api/video` 的 HTTP Range；`0.25×–1×` 使用浏览器实际呈现帧的媒体时间驱动轨迹，`2×/4×` 使用媒体时钟并允许浏览器标准丢帧。任一路可见原生视频尚未就绪、正在 seek、等待数据或停滞时，全部视频和轨迹冻结在同一帧；所有视频恢复后再从该帧继续。多相机使用相同 episode 起始时间和播放速率，超过三帧的偏差会触发统一冻结和对齐；v3 共享视频 shard 直接使用 `from_timestamp` 偏移，不复制或切分大文件。时间轴到达 episode 末帧时必须暂停全部原生视频并切回精确末帧，不能继续播放共享 shard 中的后续内容。暂停、时间轴拖动和单帧步进时使用 `/api/frame` 的 JPEG 精确取帧，因此连续播放可保持源 FPS，分析仍能落到确切帧。image 字段和浏览器不支持的视频编码自动保留 JPEG 路径。单相机数据占满整个相机面板，并使用 `object-fit: contain` 保留原始帧全部像素，因此画幅与面板比例不同时会出现正常留黑，但不会裁切。页面只能展示 `info.json` 实际声明且已下载到本地的相机和 episode；部分下载不会虚构缺失视角或回合。

`CameraCalibration` 是相机空间信息的唯一合同，并与其他空间通道共用 `support_frame`；位置、朝向与 FOV 是三个独立质量项。外参使用 OpenCV 光学坐标：相机 `+X` 向图像右、`+Y` 向图像下、`+Z` 沿光轴向前；`source_from_camera` 是从相机光学坐标到数据源坐标的 `3x4` 或 `4x4` 刚体变换。静态外参只产生一个相机中心，逐帧外参提供逐帧相机位姿供时间轴采样；两者的位置、前向和上向都由后端转换到当前 episode 的 FLU 支撑坐标。内参 `K` 使用图像宽高精确换算水平/垂直 FOV；也可显式声明一项或两项 FOV。

三维相机按证据完整度逐级渲染：只有位置时显示当前帧点；同时有光学朝向时增加相机机身与光轴；再有 FOV 时才显示当前帧方锥。相机和骨架都是随时间轴更新的当前构型附着件，不生成历史线、额外 `TrajectoryChannel` 或二维轨迹。相机通过显式 `attachment_role` 绑定物理附着点；若该角色属于一具已注册骨架，优先继承承载整具骨架的状态轨迹颜色和类别可见性，否则继承同角色状态轨迹。这样固定双臂平台的左右腕相机与同一双臂骨架保持一色、一起显示或隐藏，而历史末端轨迹仍保留自己的类别颜色。没有可追溯归属的固定/环境相机使用中性色。没有位置时不在三维场景创建对象，但对应视频仍正常播放。后端和前端均不得根据字段名、画幅、首帧轨迹包围盒或机器人类别猜位置、朝向、归属和默认 FOV。

所有相机都从 feature shape 或视频元数据报告分辨率；图像维序由 `height/width/channels` 轴名和视频宽高统一解析，同时兼容 HWC 与 CHW。没有显式外参时，只有精确匹配 `robot_type`、完整关节合同和注册相机安装链，才可从同一次 FK 得到逐帧相机光学位姿。Cobot Magic 的 `left/right` 字段通过官方 PiPER link6 到 D435 color optical frame 的固定安装链识别为左右手眼相机，并随左右机械臂逐帧运动；其 `front` 字段没有可追溯外参，因此只显示视频，不进入三维。通用 `wrist/left/right/head/front` 名称本身不构成安装证据。单目视频在没有已知物体尺寸、标定板、相机运动尺度或相机型号时，焦距/FOV 和绝对外参不能唯一恢复，不能填入假值。

源数据本身已知标定时应优先写入 feature 的 `calibration` 或顶层 `camera_calibrations`；不能修改数据集元数据时使用下面的 `cameras` format spec。后续若接入相机型号数据库、机器人 URDF 安装链或离线视觉标定器，也必须产出同一个分级质量合同，而不是在前端新增数据集分支。

## 自动格式识别

工作台按元数据和字段语义识别通道，不按目录名或数据集品牌分流：

1. `info.json` 中 `dtype: image|video` 的字段全部成为相机；feature 的嵌套单组轴名会先扁平化，图像 HWC/CHW 维序统一还原为宽高。
2. 带 `x/y/z` 轴名，或名字包含 pose、position、state、eef、hand、finger、base 等空间语义的连续字段成为轨迹。
3. `[T, N, 3+]` 的 keypoint/hand/finger 字段按点拆成多条三维轨迹，最多 32 个点。
4. `qx/qy/qz/qw`、yaw 和机械臂 state 中的 rotation vector 会成为当前姿态方向。
5. 其余连续 state/action 字段成为高维信号。任务索引和数值注释只保留在格式表中，不冒充控制信号。
6. 完全相同的位置通道自动去重，但原始字段仍保留在格式表和信号区。
7. 同一语义位置同时存在内嵌 state 位置和显式 `world/sim/global pose` 时，空间场景只采用后者，避免把不同坐标系叠在一起；原始数值通道均保留。
8. 左右 `gripper_open/width/scale` 通道按语义与质量统一附着到同侧末端；缺少显式名称时仅允许严格的双侧 7 轴结构推断，并在格式表和实时状态中标记为推断。

信号图的显示名由同一个组合式语义器生成：先解析左右侧、臂/手/腿/夹爪等身体部位，再组合关节编号、位置/姿态/速度/力矩和 XYZ/四元数分量。它不读取数据集名或机器人品牌；无法可靠翻译的 token 保留原始身份，不用某个数据集的特殊分支覆盖。`dimension_labels` 始终保存原始轴键，页面只使用 `dimension_display_labels` 显示中文，因此状态/动作配对、导出和问题追踪不会丢失源语义。

这层映射只影响工作台展示，不改变训练 dataset adapter 合同。

## 显式字段映射

元数据不足时，通过 `--format-spec` 指定位置与姿态列。配置是展示边界，不应写进 model 或训练 runtime YAML：

```yaml
fields:
  observation.torso_pose:
    kind: trajectory
    label: 身体中心
    role: root
    position_indices: [0, 1, 2]
    orientation_format: quat_xyzw
    orientation_indices: [3, 4, 5, 6]
  observation.hand_joints:
    kind: signal
    dimension_labels: [thumb_1, thumb_2, index_1, index_2]
  diagnostics.phase_id:
    kind: ignore
coordinate_frame:
  forward: [1, 0, 0]
  left: [0, 1, 0]
  up: [0, 0, 1]
  meters_per_unit: 1.0
cameras:
  observation.images.head:
    source_from_camera_field: observation.camera_source_from_camera
    intrinsics:
      - [615.0, 0.0, 320.0]
      - [0.0, 615.0, 240.0]
      - [0.0, 0.0, 1.0]
    image_size: [640, 480]
  observation.images.fixed:
    source_from_camera:
      - [0.0, 0.0, 1.0, 0.4]
      - [-1.0, 0.0, 0.0, -0.2]
      - [0.0, -1.0, 0.0, 1.2]
      - [0.0, 0.0, 0.0, 1.0]
    horizontal_fov_deg: 70.0
```

```bash
enactive data studio datasets/whole_body/session-01 \
  --format-spec <format-spec.yaml>
```

支持的 `kind` 为 `auto/trajectory/signal/ignore`；位置轨迹可显式声明 `source_type: state|action` 和 `category: eef|left_eef|right_eef|left_foot|right_foot|gripper|center|planned|object|other`。需要在二维图中对比的状态与动作字段使用相同 `comparison_group`；姿态格式为 `auto/none/quat_xyzw/quat_wxyz/rotvec/yaw/yaw_deg`。位置索引必须正好三个，姿态索引必须落在字段宽度内，`dimension_labels` 数量必须与字段宽度一致。

`coordinate_frame` 用三个在源坐标中表达的单位向量声明机器人前、左、上方向，它们必须组成右手正交基；`meters_per_unit` 把源长度换算为米，例如厘米数据写 `0.01`。未声明时工作台假定源数据已经是米制 Z-up，并在页面标记“轴向假设”；只有元数据或 format spec 明确约定后，才把方向标定视为可信。格式文件只包含可移植字段语义，不写本机绝对路径。

`cameras.<image-key>` 可声明 `source_from_camera` 或 `source_from_camera_field`，二者最多一个；动态字段接受每帧扁平 `12/16` 维矩阵或 `[3,4]/[4,4]` 矩阵。需要声明相机所属构型时，`attachment_role` 必须与同一 episode 的状态轨迹 `role` 精确一致，例如 `left_eef`、`right_eef`、`base` 或 `root`。视场可由 `intrinsics + image_size` 计算，也可声明 `horizontal_fov_deg` / `vertical_fov_deg`；只有一项时使用图像宽高比推导另一项。外参与内参可独立提供，刚体旋转、焦距、图像尺寸和 FOV 均做严格类型与数值校验。

LeRobot feature 提供完整 `names` 时，工作台保留最多 256 个原始状态/动作维度，不人为截断高维人形或灵巧手通道。同一矩阵中的 `left_eef_pos_x/y/z`、`right_eef_pos_x/y/z` 等具名位置组会自动拆成独立的状态与动作轨迹；只有关节名称而没有位置语义的向量默认只进入时序通道，不会被误画成末端世界坐标。

暂停、拖动和逐帧分析使用全局最多三个单线程 PyAV reader 精确 seek；三路相机各复用一个 container，切换到其他视频时按 LRU 淘汰并关闭旧 reader，不能在各 episode cache 中继续累积。HTTP host 使用固定 worker 池复用请求线程，避免拖动时间轴时为每帧创建新线程并积累 allocator arena。纯关节空间数据只有在 `robot_type`、轴名和锚点合同完整匹配已注册、可追溯的机器人运动学模型时才执行 FK；派生轨迹在名称中标注 `FK`。同一次 FK 同时产生末端/机体历史轨迹和当前帧骨架，避免重复求解。骨架节点复用 `articulation_points/edges` 合同：整机或双臂骨架优先附着在 base/root/pelvis/center 状态轨迹，单臂骨架附着在对应 EEF 状态轨迹；与三指/五指手共享锚点时自动去重并合并成一棵连续骨架。骨架只显示当前帧，不生成额外 `TrajectoryChannel`、二维图或轨迹分类，动作目标也不额外叠一具整机骨架。

当前注册 Unitree G1 29-DoF 全身模型、AgileX Cobot Magic 双 PiPER 模型、G1edu-u3 单臂模型、Dex3-1 三指手和 BrainCo Revo2 五指手：G1 由 29 维关节 state 派生骨盆、左右手末端、左右足端和当前全身骨架，14 维双臂 action 结合当帧腿/腰状态派生左右手动作目标；Cobot Magic 要求每侧完整 7 轴合同，前 6 轴按官方双臂基座和 PiPER 连杆执行 FK，第 7 轴只作为夹爪开度，不能冒充旋转关节。其末端工具前向使用 link6 `+Z`，夹爪开合使用 link6 `+X`，腕部 D435 光轴使用该 Cobot URDF 的 mesh-aligned camera frame 并保留 `0.35 rad` 安装俯仰；不能把这三条物理轴统一写成通用 link `+X`。其 `puppetLeft/Right` state 表示执行臂状态，`masterLeft/Right` action 表示提交给相同执行臂几何的目标，不能把后侧遥操作 master 本体画成动作轨迹。G1edu-u3 使用已注册的 G1 臂几何和实测 EEF 位姿恢复左右当前臂骨架，再与同侧 Dex3-1 手骨架合并；Dex3-1 右手使用官方控制器独立定义的食指/中指电机顺序。Kuavo4 样本中每手 6 维 Revo2 数据按官方 `Thumb / ThumbAux / Index / Middle / Ring / Pinky` 顺序与 mimic 关节还原当前五指骨架。RoboCOIN 的 `{dir}_eef_rot_{x,y,z}` 按其官方字段合同解释为 XYZ Euler 弧度，不能当作旋转向量。缺少 floating-base pose 时使用足端接触里程计估计 episode 固定根轨迹并明确标为“运动学估计”，不能冒充房间中的实测位姿。缺少完整机器人身份、关节轴或末端锚点时不猜测三维位置，全部原始信号仍照常展示。

内置精确模型并不是由数据文件自动发现：`meta/info.json` 中的 `robot_type` 与 feature `names` 只负责选择并绑定 `kinematics.py` 中经数值测试的模型；几何来自仓库随附的官方 URDF/MJCF 派生数据，来源与许可证在同目录 notice 文件中。新本体无需修改 Python：在数据集增加 `meta/studio_robot.yaml`（也可由 `info.json.studio_robot_description` 指向另一个数据集内相对路径），让它引用数据集内 URDF，声明 `robot_types`、`joint_fields`、末端 `points`、相机固定安装和动作关节。加载器支持固定、旋转、连续、移动与 mimic joint，严格拒绝未知字段、数据集外路径、缺失关节和不连通 URDF；没有显式描述时才回退内置注册表。示例：

```yaml
schema_version: 1
name: my_robot
robot_types: [my_robot_v1]
urdf: my_robot.urdf
root_link: base_link
root_motion: fixed
joint_fields: {shoulder_joint: left_arm_joint_1_rad}
state_joints: [shoulder_joint]
action_joints: [shoulder_joint]
points:
  - {name: left_tool, link: tool_link, offset: [0, 0, 0.12], label: 左末端, role: left_eef, category: left_eef, direction: [0, 0, 1], gripper_axis: [1, 0, 0]}
cameras:
  - {name: wrist, aliases: [left_wrist], link: tool_link, position: [0.02, 0, 0.04], quaternion_wxyz: [1, 0, 0, 0], label: 左手眼相机, attachment_role: left_eef}
```

## 扩展边界

新数据能由 LeRobot `info.json + episodes.jsonl + parquet + image/video` 表达时，不新增可视化后端。优先补齐数据元数据；只有字段名确实不可判定时才写 format spec。

需要接入新的落盘格式时，实现 `StudioSource` 的 `summary/episodes/episode/frame` 四个只读方法；若有可直接播放的视频，再实现返回受信本地路径的 `video`，统一交给 Range 服务。标注写入由来源中立的 workspace 拥有，不能反向写 source adapter。所有来源输出同一个 `EpisodeView`。三维场景、二维平面、相机播放、标注和导出协议不感知数据来源，也不能复制到新的网页应用中。某种格式需要物化时，在独立 materializer 中从规范标注生成新数据集，不改变 source 的读取合同。

## 实现位置

| 路径 | 所有权 |
|---|---|
| `enactive/data/trajectory/studio/contract.py` | 页面使用的统一 episode、相机、轨迹与信号合同 |
| `enactive/data/trajectory/studio/camera.py` | 静态/动态相机标定解析、注册安装链匹配和支撑坐标转换 |
| `enactive/data/common/lerobot_metadata.py` | LeRobot 嵌套轴名、HWC/CHW 图像尺寸等共享元数据归一化 |
| `enactive/data/trajectory/studio/formatting.py` | 来源无关的字段识别、显式映射和轨迹去重 |
| `enactive/core/geometry/robot_kinematics.py` | Studio 与 live client 共用的可追溯机器人模型基础合同、FK，以及 Cobot Magic 双 PiPER 几何 |
| `enactive/data/trajectory/studio/kinematics.py` | 经字段合同精确匹配后才启用的 Studio 注册表、轨迹派生和当前骨架适配 |
| `enactive/core/geometry/robot_description.py` | 数据集内严格 YAML + URDF 的声明式新本体入口 |
| `enactive/data/trajectory/studio/semantics.py` | 来源无关的中文通道显示语义组合器；原始轴键不变 |
| `enactive/data/trajectory/studio/source.py` | LeRobot 与内置演示 source adapter |
| `enactive/data/trajectory/studio/annotation.py` | 来源中立的剪辑、子任务、标签、备注、框选和 provenance 标注合同 |
| `enactive/data/trajectory/studio/workspace.py` | revision 校验、原子保存和标注 sidecar 路径所有权 |
| `enactive/data/trajectory/studio/materialize.py` | 从标注生成新的 LeRobot v3 parquet、视频和元数据 |
| `enactive/data/trajectory/studio/server.py` | 只读媒体/episode API、标注写 API、物化入口与静态资源服务 |
| `enactive/data/trajectory/studio/static/` | Three.js 三维场景、同步相机、二维轨迹与控制界面 |

工作台使用 vendored Three.js ES modules，浏览器运行时不依赖 CDN；第三方许可证与模块放在 `static/vendor/`。

## 配置工作台（Config Studio） {#config-studio}

启动 `enactive data studio`，从数据工作台右上角点击「Config Studio」即可打开 `/config-studio.html`。配置库通过 `/api/config/catalog` 读取 `scripts/configs/{models,data,runtime,runtime/accelerate,rl}` 中的 YAML 和 `outputs/config_studio/<kind>/` 下的草稿，点击条目通过 `/api/config/load` 载入。服务从仓库根目录启动。原配置和同名草稿按 `source=presets|exports` 区分。

**查看 RLT Stage 1。** 在「模型」打开 `pi05-rlt`（或 eager 版 `pi05-rlt-eager`）看底座与 `model.rlt` 表征分支（Stage 1 预设不含 `model.rlt_head`），在「数据」核对示范的动作表示与 horizon，在「运行时」打开 `vla__representation_action.yaml` 看动作与表征重建权重。可选的「分布式」页只管进程拓扑。各页分别编辑文件，不会因打开 ARX、Cobot 或仿真示范而连接设备或联动作业。

**在 Stage 2 完整 Model 查看 Actor-Critic 头。** 切换到 `pi05-rlt-actor-critic`（或 `pi05-rlt-actor-critic-eager`）。完整 Stage 2 Model 沿用对应 Stage 1 的底座与 `model.rlt`，并增加同级 `model.rlt_head` 声明 Actor 与 Critic：可在「全部参数」查看两者的隐藏层、Actor 的归一化标准差与输出激活、Critic 的 Q 头数与输入投影。离线拟合与在线 episode 共用这份 Stage 2 Model，不从缓存推断结构。[完整 Model 字段示例](../configuration/yaml-models.md#rlt-head)

**编辑离线 Runtime。** 「离线 Actor–Critic」是训练 Runtime 的过滤视图，不是新的配置目录。打开 `rlt__offline_actor_critic.yaml` 查看 `runtime.recipe: offline_actor_critic`。`runtime.objectives.behavior_cloning` 设置 BC 权重、参考动作 dropout 与调度；`runtime.objectives.monte_carlo_return` 设置 Q 回归权重与回报折扣。特征提取设置直属 `runtime`，拟合预算仍在 `training`。物理坐标属于 Data 或冻结 checkpoint；若 Data 声明了 `joint_action_coordinates`，在「数据」页查看。

离线图分开显示准备与拟合。`train prepare --runtime RUNTIME` 从冻结的 Stage 1 checkpoint、匹配 Data 和审核区间生成缓存，不传 Model；`train --model pi05-rlt-actor-critic --runtime RUNTIME` 核对完整 Stage 2 Model 与冻结 checkpoint，只拟合 `rlt_head`，产出 `RUN/model` 组件目录，不再读原示范。两步都不连接执行器，「检查当前配置」也不验证示范、缓存或设备。完整 Model 草稿在 `outputs/config_studio/models/`，新 Runtime 草稿在 `outputs/config_studio/runtime/<name>.yaml`。旧 `outputs/config_studio/bc_mc/` 草稿与引用 `rl_config` 的旧作业仍可读取，不会自动迁移。[离线训练命令](../training/rlt.md#offline-stage2-actor-critic)

**编辑在线作业。** 在「在线 RL」搜索 `arx_paper_warmup` 或 `arx_mock`：`model.config: pi05-rlt-actor-critic` 选择完整 Stage 2 Model，其中 `rlt_head` 定义 Actor 和 Critic 结构，后端物理转换来自 `env.arx.action_encoding`。可用 `training.component_init_dir` 指向离线拟合的 `RUN/model` 热启动 Actor 与 Critic（与 `training.actor_init_dir` 互斥）。即使 Stage 1 已保存动作坐标，作业也要显式给出一致的后端转换。旧草稿中的算法结构字段会报告迁移错误。这份 ARX 配方用进程内 mock，不是任务物理仿真。Cobot 网关示例选用 `pi05-rlt-actor-critic-eager` 且默认只观测，仍需现场标定；MuJoCo/LIBERO 采用原生控制指令；ManiSkill 的原生批量作业沿用匹配的原生协议。[在线字段与后端能力](../training/rlt.md#episode-action-config)

`model.model_path` 可填服务可读的 Stage 1 checkpoint，或保留 `${ENACTIVE_RLT_FEATURE_CHECKPOINT}` 并在启动 Studio 前设置变量。保存的草稿保留该表达式。「检查当前配置」与 `enactive train validate JOB` 共用加载器和校验器。作业中的相对 Model 与 Runtime 路径按原作业目录解析；跨目录另存时固定已解析的路径，避免保存到 `outputs/config_studio/rl/` 后指向另一份配置。跨目录保存所需的路径变量无法解析时，会报告对应字段错误。保存后先用 `enactive train plan JOB` 预览，再用 `enactive train --config JOB` 启动。

**ARX 在线操作界面与 Config Studio 分开。** 运行作业后，在 `env.arx.dashboard_port` 指定的训练 Dashboard 查看插入区间、回放数、Critic 更新和策略同步状态。启用独立录制且运行端开放接管时，才可在区间内接管并录制纠偏；真机复位在执行器操作站完成。见 [Stage 2 ARX 操作员回合](../training/rlt.md#stage-2-arx-operator-episodes)。

在「配置库 → 模型」搜索 `pi05`，可以按 CLI 别名找到对应的 YAML。列表、结构模板下拉框和右侧配置标题区都显示真实文件名。有 CLI 别名的预设会同时列出所有别名，例如 `default` 和 `qwen3-vl-video-vit` 指向同一份 YAML。另存的草稿按自己的文件名显示。别名来自 CLI 注册表，完整对照见[常用 Model 别名](../configuration/index.md#model-preset-aliases)。

模型架构选项使用当前短名 `layerwise`、`conditioned`、`generator`、`understander`，另有诊断模型 `tiny`；`layerwise` 通过 `generator_core` 区分 `action_flow` 与 `video_action_flow`。`understander` 展示 VLM → 动作 Token → 解码路径，提供 native 视觉、und state 与动作 Token 上限编辑。

“新建配置”从空配置开始：先选择架构，再选择它支持的核心、VLM 后端等组件，结构图根据当前
config 即时更新。这个过程不读取 checkpoint，也不需要先填写权重路径；未完成组件选择时仍保留可编辑表单。模型层数、宽度等细节只显示当前配置已声明的信息，不能从不存在的 checkpoint 猜测。保存或下载 Model YAML 草稿可以在准备权重前完成。初始化权重来源属于 `enactive ckpt export-init`。
“检查配置结构”只检查当前组件组合，不要求 checkpoint；“检查训练入口”继续使用共享训练校验器，会报告尚未填写的初始化来源等准备字段。两种检查都不加载模型权重或证明训练效果。单一选项表示该架构目前的实际实现限制（例如 Understander 的 native 视觉与 und 状态），不是被某个 checkpoint 锁定。组件候选通过服务端共享组合合同检查，不兼容选项会显示原因并禁用。已有错误草稿仍允许逐字段修复；切换架构或核心后，当前结构未展示的已配置字段会列出并提供清除按钮，不会因为控件隐藏就假定配置已删除。
VLM 与模板独立：两种 layerwise core、conditioned、understander 都可选择五种已实现的 VLM 后端。两种 layerwise core 都可编辑 Generator hidden／FFN 宽度；Conditioned 可编辑条件宽度、DiT／Joint 层数与 heads、
Bridge 层数及条件 Token 数，这些字段直接生成实际初始化使用的 `dit_config`、`bridge_config`、`num_latent_tokens`。
Conditioned 可按这些结构参数随机初始化 Generator。导入现有组件时，准备入口会检查权重和结构是否匹配。
Model 列表和架构表单用于带 `model_type` 的完整模型；`component_type` 标识内部组件，不是 Model 的另一种身份。独立 Generator 的初始化和预训练仍由 Generator 的组件入口处理。

存在的模型流始终用明确的外框标识：`layerwise` 与 `conditioned` 同时显示 Understander 和 Generator；`understander` 只显示 Understander，`generator` 只显示 Generator。框内保留对应模块，Conditioned 的条件投影桥位于两框之外；框不是新增的计算节点。

模型画布采用论文式结构图：以模型外框、内部子模块、重复 Transformer 层和张量连接为主体。`generator` 的 UMT5、CLIP、VAE、状态编码、Wan Transformer 与输出头都在 Generator 外框内；
Identity 透传占位不画成理解器。Flow 模型主图展示一次前向的速度预测，采样积分与迭代循环在图注说明，不把运行步骤画成模型模块。自回归 VLM 的词表输出与动作解码保持实际归属。小窗口支持横向滚动或“适配视图”。页面与结构图共用主题：默认跟随系统，右上角主题按钮依次切换“跟随系统 / 浅色 / 深色”，选择保存在浏览器中，与数据工作台共用主题偏好。框、节点、连线、文字和侧栏一起换色，结构图的模块与连接不随主题改变。全 UI 创建流程：点击“新建配置”，在“组件与参数”中选择架构与组件；可选一个同架构的“结构模板”
并点击“填入模板”，也可以保持空白自定义。模板只复制 YAML 配置，不读取其引用的 checkpoint。
“全部参数”以树状表单编辑对象、数组、字符串、数字、布尔值和空值，并可添加或删除参数，无需手写 JSON。点击“生成 YAML”预览当前配置，再点击“下载 YAML”或填写保存名称后“保存配置”。

右侧 Inspector 同时保留原始 JSON 编辑作为可选入口；保存会调用`/api/config/save` 原子写入 `outputs/config_studio/<kind>/<name>.yaml`，同名草稿会覆盖。保存失败保留未保存状态；也可以下载 YAML，在离线时保留草稿。浏览器生成可读的缩进 YAML，对象数组、字符串、布尔值和空值保持原类型。切换配置、创建空白配置或关闭页面前会提示未保存修改。

打开已有配置时，「组件与参数」默认显示已设置的字段和必填项。勾选「显示未设置字段」可以编辑其余组件参数。「说明与默认值」按需展开。新建空白配置时，组件选择也直接显示。校验按钮和结果在检查器上方。四种模型模板的「算子与执行」都紧跟在「模型架构」下方，默认折叠。展开后可以编辑当前组件支持的设置，包括 Layerwise 的分段执行、
Conditioned Cross-attention DiT 的 Q/KV 输入和 Generator 的 Wan 注意力归一化。当前组合由组件决定算子实现时，板块会显示说明。

检查通过 `/api/config/validate` 选择结构或训练入口合同。页面只检查当前文件，修改后校验状态失效，允许保存尚未通过校验的草稿。SFT 训练前用 `enactive config validate --model ... --data ... --runtime ... --accelerate ...` 校验完整组合；离线拟合用 `enactive config validate --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic`。只传离线 `--runtime` 可静态校验配方，但不检查 Model 或冻结 checkpoint。

`--read-only` 服务允许浏览、本地编辑与下载，关闭服务端保存和校验。校验可能加载配置指定的 Python
prompt 或扩展模块，因此和写 API 一样只在绑定 loopback 的编辑模式开放；远程只读查看时使用本地 CLI 校验。

配置设计器根据左侧当前 scope 选择画布和 Inspector：Model 展示模型计算路径，Data 展示
source/adapter/canonical pipeline，Runtime 展示 objective/precision/optimizer pipeline，Accelerate展示 topology/sharding/workers pipeline。切换 scope 会自动打开该 scope 的第一个已有 YAML。
Conditioned 结构图按配置显示完整 Understander、条件投影与 Generator。GR00T / DepthAnything 仅作为权重来源说明，不替代网络图，也不表示已经接入完整官方 GR00T。

### 扩展配置图与 Inspector

各 scope 共用 `enactive/data/trajectory/studio/static/config-architecture.json` 的声明式描述：`recipes` 选择可组合的 `fragments`，由 `nodes`、`edges`、`groups` 表达计算节点、连线和归属，由 `fields` 声明 Inspector 控件及配置路径，文本中的 `{{path|默认值}}` 绑定当前配置值；多个候选路径可用 `??` 连接。新增结构图时补充或组合这些描述，实际计算模块之间的连接必须由 edge 明确给出；接口占位不应冒充计算模块。通用图元包括模块、叠层块（`stack`）、Token 条带和输入/输出张量；分组可提供后端副标题。描述可通过行列自动布局，也可给出结构图位置与连接端口，布局和图元绘制不按模型身份分流。

Model 表单的公开字段来自训练 YAML 解析器。选择架构、核心后，服务从对应配置类读取新模型的默认值，并把该模型适用的字段与展示描述合并。组件拥有的嵌套字段从组件构造器和模型初始化共用的配置结构读取。例如 Conditioned 的 Cross-attention DiT 公开 `dit_config.dinov2_encoder_name`，其条件桥公开从 VLM 推导的 `bridge_config.vlm_hidden_dim`。没有自定义标签的字段以 YAML 路径显示。状态提示宽度在训练接入 Data 后自动解析，随后由 checkpoint 保存。界面提示的 `0` 和 `false` 都是有效值。无固定值的字段可留空，具体值由所选组件、初始化输入或
checkpoint 决定。只有显式填写的值才进入草稿。

由注册表驱动的字段声明 `options_source`，而不是复制一份 `options` 数组。例如，`{"kind": "generator", "model_type": "layerwise"}` 从现有目录中选择组件，而 `{"kind": "data_adapter"}` 读取 data adapter 注册表。Studio 服务端在响应现有的 `config-architecture.json` URL 时动态解析这些可选项，浏览器仅按普通字段渲染；固定的本地选项与布局仍保留在描述文件中。`/api/config/catalog` 继续作为 YAML preset 目录，与前者职责分离。

`/api/config/options` 使用共享的生产组合合同评估当前模型草稿及候选字段值，在不加载 checkpoint 的前提下返回可用选项及禁用原因。浏览器直接渲染服务端结果，不重复维护模型或后端的兼容性规则。切换模型族属于可编辑的草稿操作；残留的不兼容设置会明确展示，且仍会在结构校验中报错。

`static/config-graph.js` 是唯一的描述解释器和 SVG 渲染器，统一处理图与表单；`static/config-studio.js` 只负责配置读写、选择与刷新。旧的按模型分别拼装 SVG 的 renderer 已移除，不能为一个 family、backend 或 scope 再加专属 renderer、条件分支或服务入口。

这些描述只拥有展示和编辑。图的 recipe、fragment 和节点 ID 不进入训练 YAML，也不引入新的模型 selector。字段绑定始终写回原 scope 的配置路径；RLT 的头声明同样属于完整 Model 的结构检查。前端图和 Inspector 不代替 CLI 的组合校验。
