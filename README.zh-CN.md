# FYP · UBFC-Phys 特征提取

[English](README.md) · **简体中文**

本仓库包含 UBFC-Phys 的数据清单、视觉及生理信号特征提取、时间对齐检查，以及按参与者分组的评估划分。开发进度和实测记录见 [开发日志](CHANGELOG.md)。

在本地解压获准使用的数据后，将以下 PowerShell 变量改为直接包含 `s51` 等参与者目录的路径。生成的清单和特征表写入 Git 忽略的 `output/`。

```powershell
$fypDataset = 'C:\path\to\s51_to_s56'
```

## 先跑合成示例

在包含 `visual_features.py` 的项目根目录中使用 PowerShell 运行以下命令。需要 Python 3.12，示例模式只使用标准库。

```powershell
py -3.12 visual_features.py demo --output output/demo_features.csv
```

预期有两个窗口。第一个的检测覆盖率为 `1.0`，状态为 `ok`。第二个的覆盖率为 `0.8`，状态为 `low_face_coverage`，特征列为空。生成的示例标为 `source=synthetic`。再次运行时使用新的 CSV 文件名。

## 处理已许可使用的一段本地视频

如果还没安装依赖和下载模型，在项目根目录运行以下命令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -OutFile 'models/face_landmarker.task'
```

以下命令以 UBFC-Phys 的一段 T1 视频为例。仅在确认研究使用条件后运行。

```powershell
.\.venv\Scripts\python.exe visual_features.py video --input "$fypDataset/s51/vid_s51_T1.avi" --model 'models/face_landmarker.task' --participant s51 --task T1 --output output/s51_T1_visual.csv
```

CSV 包含视频第一个解码帧起算的窗口时间、帧数、检测到人脸的帧比例、有效几何帧数、运动帧对数、质量状态、两类开合度和运动量。`window_end_s` 是计划的右边界，`observed_end_s` 是按解码帧时长估计的实际覆盖终点。视频与 BVP、EDA 的时间原点仍须单独核对。

眼睛和嘴部开合度以相应器官宽度归一化。运动量用两外眼角校正平面内的平移、旋转和缩放，以眼间距每秒为单位。运动计算跳过缺失关键点和超过 200 毫秒的帧间隔。90% 人脸覆盖率来自报告中的暂定规则。尾部不足一个完整窗口时标记 `partial_window`，无法计算运动时标记 `insufficient_geometry`。覆盖率的分母是解码帧数。结果记录 MediaPipe 版本和模型 SHA-256，输出只包含汇总特征。

[Google MediaPipe Face Landmarker 文档](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python)

## 把视觉、BVP 和 EDA 合到同一窗口

安装 `requirements.txt` 中的依赖后，在项目根目录运行合成示例。它包含已知的 BVP 时间偏移和覆盖率不足的 EDA 窗口。

```powershell
.\.venv\Scripts\python.exe align_features.py demo --output output/demo_aligned_run.csv
```

使用已经提取的 `s51/T1` 视觉 CSV 复现本次实测：

```powershell
.\.venv\Scripts\python.exe align_features.py ubfc --folder "$fypDataset/s51" --visual output/s51_T1_visual.csv --participant s51 --task T1 --bvp-offset-s 0 --eda-offset-s 0 --alignment provisional --note 'Task files each cover about 180 s. Zero offsets assumed for this integration check. No exported timing marker identified.' --output output/s51_T1_aligned_run.csv
```

偏移是该信号的第一条样本在视频时钟上的位置。`0.5` 表示信号第一条样本比视频开始晚 0.5 秒。窗口采用左闭右开的规则，BVP 和 EDA 分别按 64 Hz 和 4 Hz 计算应有样本数。空值及非有限值会保留其位置并计入缺失。单列文件没有逐样本时间戳，因此无法凭文件判断某一整行是否在导出前被删除。

每路保留独立的质量标记。BVP 原型要求 95% 的窗口样本是有限值，并使用占窗口至少 80% 的最长连续片段，不跨缺口插值。BVP 使用 0.5–5 Hz 离线滤波，从峰间距估算脉率、中位脉搏间隔和 RMSSD。EDA 计算原始文件单位下的中位数和四分位距。峰值参数仍待用真实信号校验，EDA 的相位反应特征留待后续实现。[SciPy 峰值检测文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html)

`fusion_status=candidate` 表示三路均通过当前质量规则，时间对齐仍为暂定或数据属于合成示例。只有使用能记录来源的同步证据确认偏移后，才应传入 `--alignment verified`。`eligible` 仅指这一步的窗口资格，后续还要按参与者划分训练和测试数据。当前 `s51/T1` 的三路文件长度均约为 180 秒，但在这批文件中未找到可独立核对起点的同步标记，零偏移实测结果仅用于联调。

## 核对时间元数据与 BVP 峰值

```powershell
.\.venv\Scripts\python.exe check_task_quality.py --folder "$fypDataset/s51" --participant s51 --task T1 --output-dir output/s51_T1_quality_run
```

`timing.json` 记录 AVI 视频时基、时长和信号样本数。`bvp_peak_checks.csv` 比较默认峰突出度系数 0.20 与 0.15、0.25 两档，另用整段滤波和检测对照逐窗结果。两种滤波范围和突出度计算范围均有变化。`bvp_peaks.png` 展示波形与峰值，选段优先覆盖灵敏度变化时出现分歧的峰。对于 `s51/T1`，前两窗对这三档突出度的结果一致，第三窗在较低门槛下多一峰。整段对照也在第二、第三窗各多检出一峰。缺少人工标注或独立心搏参考，检查只能描述算法敏感性。

发布论文第 2.2、2.3 节说明原始采集用 E4 按键辅助同步，T1 发布片段截取于静息任务中段。本项目将视频容器的零起点、同名任务文件及相近总时长作为数据组织的依据。确认跨模态偏移还需要采集方说明、可匹配的事件标记，或带时戳的裁剪日志。[UBFC-Phys 原论文](https://lead.ube.fr/wp-content/uploads/2025/04/Meziati_Sabour_et_al._2023.pdf)

## 建立批次数据清单

```powershell
.\.venv\Scripts\python.exe build_dataset_manifest.py --root $fypDataset --output-dir output/ubfc_manifest
```

每个 `--root` 指向直接包含 `s51` 等参与者文件夹的目录。多个解压批次可重复传入 `--root`。要导入上一节的对齐结果，可追加 `--aligned output/s51_T1_aligned_run.csv`。

- `task_manifest.csv` 按参与者和任务记录视频头、各信号的样本数与 SHA-256，以及问卷文件名状态。视频检查只读元数据。
- `window_manifest.csv` 按 60 秒窗口记录基础覆盖率和已导入的质量结果。基础筛查使用三分钟任务和信号文件内的名义采样索引。请同时查看 `feature_source_file`、`alignment_status` 和 `fusion_status`。`structural_pass=True` 只表示视频头声明时长和名义样本数达到基础筛查条件。导入的 `candidate` 表示本轮仍用暂定同步假设。
- `data_issues.csv` 记录缺失、读取失败和重复文件等问题。`s56` 的问卷问题单独标记，视频和生理信号按各自的结果记录。

## 批量提取单模态特征并生成参与者划分

以下命令用上一节生成的清单处理 `s51–s56`。如已提取 `s51/T1`，可向 `batch_visual.py` 追加 `--reuse output/s51_T1_visual.csv`。再次导出特征表和划分文件时，使用新的输出目录。

```powershell
$fypManifest = 'output/ubfc_manifest/task_manifest.csv'
$fypBatch = 'output/batch_s51_s56'
.\.venv\Scripts\python.exe batch_visual.py --manifest $fypManifest --root $fypDataset --model models/face_landmarker.task --output-dir "$fypBatch/visual_tasks" --workers 3
foreach ($fypModality in 'visual', 'bvp', 'eda') {
    .\.venv\Scripts\python.exe extract_single_modality.py --manifest $fypManifest --root $fypDataset --modality $fypModality --visual-dir "$fypBatch/visual_tasks" --output "$fypBatch/${fypModality}_features.csv"
}
.\.venv\Scripts\python.exe build_grouped_splits.py --features-dir $fypBatch --output "$fypBatch/grouped_splits.json"
```

三张表各记录每项任务的三个 60 秒窗口。标签由实验条件生成，`T1` 静息为 `0`，`T2` 演讲和 `T3` 心算为 `1`。每张表按该模态自己的时间起点切窗。跨模态时间偏移仍待验证，不能按窗口序号直接融合这些表。

`grouped_splits.json` 列出每种模态的特征列、各参与者的窗口统计及外层留一参与者划分。划分仅纳入每种模态的两类标签都有通过质量检查的窗口、且无待核查身份问题的参与者。`s56` 的问卷存在重复情况，三个模态的特征仍保存在 CSV，暂缓将其用于训练或测试。内层要求五折参与者分组，所以外层每折的训练部分至少需要五位参与者。原 `s51–s56` 批次有五位符合纳入条件的参与者，当时的外层划分仅用于探索性工作。

## 评估随机森林基线

补入其他批次的参与者时，向 `build_dataset_manifest.py`、`batch_visual.py` 和 `extract_single_modality.py` 各传入所有已解压批次的 `--root`。用扩充后的数据重新生成三张特征表和划分文件。

```powershell
.\.venv\Scripts\python.exe train_random_forest.py --features-dir $fypBatch --split-plan "$fypBatch/grouped_splits.json" --output "$fypBatch/random_forest_baselines.json"
```

脚本要求至少六位可纳入的参与者。它分别评估仅视觉、仅 BVP、仅 EDA 的随机森林及多数类对照。每个外层测试集留出一位参与者。内层采用五折参与者分组验证，从报告规定的八组配置中选取参与者平均 macro-F1 最高的一组。JSON 保存逐窗口预测、参与者指标、混淆矩阵、窗口覆盖率、输入文件指纹和软件版本。

### 核查 BVP 和 EDA 的时间起点

```powershell
.\.venv\Scripts\python.exe audit_physiology_alignment.py --root $fypDataset --task-manifest $fypManifest --split-plan "$fypBatch/grouped_splits.json" --output "$fypBatch/physiology_alignment_audit.csv"
```

有多个解压批次时，重复传入 `--root`。核查会验证原始文件指纹和名义时长，查找时间元数据，并逐项记录核验状态。两路时长相同的情况下，仍需证据确认相对起点。

独立核实各任务的偏移后，用 `--verified-offsets` 提供已审查的 CSV，其中包括 `participant`、`task`、`eda_minus_bvp_start_s` 和 `evidence_reference`。正偏移表示 EDA 晚于 BVP 开始。追加 `--features-output`，可导出以 BVP 为时间基准、两路信号均完整覆盖的 60 秒窗口。用 `--verified-aligned` 将导出的配对特征传入训练脚本。联合基线要求每位参与者在两类条件下都有通过质量检查的窗口。训练脚本也支持 `align_features.py` 导出的已核实视频时间轴窗口，每次评估使用同一种时间基准。

## 用 SHAP 解释留出参与者的基线预测

```powershell
.\.venv\Scripts\python.exe explain_random_forest.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --output "$fypBatch/shap_attributions.json"
```

脚本按每个外层折保存的参数重新拟合随机森林，并核对留出预测与基线一致。通过枚举特征子集、用该折训练窗口替换未选特征并取平均，精确计算任务类别模型分数的 Shapley 值。输出包含逐窗口的带符号贡献、对参与者等权汇总的平均绝对贡献，以及同一模态内的描述性排名稳定性。特征存在相关性时，这种替换可能产生原始记录中未出现的特征组合。[SHAP 精确解释器文档](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/explainers/Exact.html)

## 逐个移除特征并重新训练

```powershell
.\.venv\Scripts\python.exe run_feature_ablations.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --output "$fypBatch/feature_ablations.json"
```

每次移除一列特征，在原来的参与者划分内重新搜索相同的八组参数。每项对比与保留全部特征的模型使用相同的留出窗口。输出包含逐参与者 Macro-F1 差值和描述性的 95% 参与者重抽样区间。差值为负表示移除特征后 Macro-F1 下降。这项实验衡量同一模态内逐个移除特征对模型表现的影响。

## 打开电脑端回放原型

```powershell
.\.venv\Scripts\python.exe build_replay.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --shap "$fypBatch/shap_attributions.json" --output "$fypBatch/ubfc_replay.html"
```

用浏览器打开生成的 HTML 文件即可离线使用。选择参与者和一路输入，然后播放、步进或跳转到指定窗口。页面按各输入自己的时间轴显示已保存的留出预测、质量状态和离线 SHAP 贡献。勾选 **Simulate missing input** 可检查输入缺失时的处理。**Export session JSON** 会导出当前会话并记录模拟状态。该文件包含参与者级的衍生实验输出，供项目组内部使用。

### 使用本地模型推理回放

```powershell
$fypReplay = 'output/replay'
.\.venv\Scripts\python.exe export_replay_models.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --output "$fypReplay/ubfc_forest_package.json"
.\.venv\Scripts\python.exe build_replay.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --shap "$fypBatch/shap_attributions.json" --model-package "$fypReplay/ubfc_forest_package.json" --output "$fypReplay/ubfc_model_replay.html"
```

打开新生成的 HTML，查看 **Local inference**。浏览器将对应留出折的模型应用于已记录的特征向量，并与已保存的 Python 分类标签及任务类别分数比较。分数的绝对误差容限为 1e-9。SHAP 贡献使用已保存的离线解释。模型包记录输入特征顺序和单位、类别顺序以及训练和评估分组。生成的 HTML 含参与者级特征向量，应和模型包一并保存在项目内部。模型包包含 18 个评估模型，每个模型对应一位留出参与者和一路输入。

### 在设备上测量浏览器性能

```powershell
.\.venv\Scripts\python.exe build_replay.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --shap "$fypBatch/shap_attributions.json" --model-package "$fypReplay/ubfc_forest_package.json" --output "$fypReplay/ubfc_device_benchmark.html"
```

在测试设备的浏览器中将独立 HTML 作为网页打开。滚动到 **Device benchmark**，填写手机型号和系统版本，点击 **Run benchmark** 并让页面保持在前台。完成后点击 **Export benchmark JSON**。如需比较启动耗时的波动，每次新开页面并分别导出。对比时使用相同的打开方式，并记录浏览器和电源模式。

启动指标记录浏览器开始导航到首次回放界面由 JavaScript 初始化完成的耗时，以及 JSON 解析耗时。推理测速先预热一轮，再对各模态通过质量检查的窗口测量三轮。每个样本是同一窗口重复推理的单次平均耗时。中位数和 P95 汇总这些样本均值。达到重复上限后仍短于 8 毫秒的批次会保留在记录中，其数值不计入百分位。推理计时仅覆盖对已保存特征向量运行随机森林，不含特征提取、传感器传输、SHAP 计算和屏幕渲染。导出的测速报告包含耗时、浏览器信息、实验输入指纹和一致性汇总。

### 将手机测速结果保存到测试电脑

在可信的私有网络上，将 `$fypHost` 设为测试电脑的局域网 IPv4 地址，然后启动服务器。用连接到同一网络的手机打开终端显示的地址。测速结束后，点击 **Save to test computer** 即可将结果保存到指定目录。服务器关闭时链接失效。离线打开独立 HTML 时仍可下载 JSON。

```powershell
$fypHost = '192.168.1.2' # Replace with this computer's LAN IPv4 address.
.\.venv\Scripts\python.exe serve_device_benchmark.py --host $fypHost --replay "$fypReplay/ubfc_device_benchmark.html" --output-dir "$fypReplay/device_runs"
$fypRuns = (Get-ChildItem "$fypReplay/device_runs" -Filter 'ubfc-device-benchmark-*.json' -File).FullName
.\.venv\Scripts\python.exe summarize_device_benchmark.py --replay "$fypReplay/ubfc_device_benchmark.html" --output "$fypReplay/device_benchmark_summary.md" $fypRuns
```

关闭服务器后执行最后两条命令，也可在服务器运行时用另一个终端执行。汇总程序会核对实验输入指纹和窗口覆盖情况，并从每轮的计时样本重新计算统计值。

### 从原始采样测量 BVP 和 EDA 处理耗时

```powershell
.\.venv\Scripts\python.exe build_physiology_replay.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --shap "$fypBatch/shap_attributions.json" --model-package "$fypReplay/ubfc_forest_package.json" --output "$fypReplay/ubfc_physiology_benchmark.html"
```

打开生成的页面，点击 **Run processing benchmark** 即可使用合成信号测速。使用真实记录时，通过 **Local signal files** 选择测试设备上的 UBFC-Phys CSV，例如 `bvp_s51_T1.csv` 和 `eda_s51_T1.csv`。网页按文件名选取对应的留出折模型，并比较已保存的窗口参考结果。**Export results JSON** 可保存处理耗时、输入标记和质量检查结果。原始记录由设备上的浏览器读取。

计时覆盖已载入内存的 60 秒数据窗口的质量检查、特征提取和预测。百分位统计基于重复处理批次的平均耗时。合成信号和真实记录的结果分别记录。页面也运行五种合成质量异常，并验证每种情况下都拒绝输出预测。在可信私有网络上用手机打开时，可使用 `serve_device_benchmark.py` 的 `--view-only`、`--host` 与 `--replay` 参数提供新版 HTML。

### 测量记录视频的视觉处理耗时

从获准使用的 UBFC-Phys 视频准备一个 60 秒窗口。准备程序保留源帧节奏，将各帧编码成 JPEG，再用同一批 JPEG 运行 Python 检测器。生成的 `.ubfcframes` 文件包含人脸图像，保存在项目获准的存储位置，并通过项目允许的方式传到测试手机。

```powershell
$fypVisionRuntime = 'output/vision_runtime'
$fypVisionSite = "$fypReplay/visual_benchmark_site"
New-Item -ItemType Directory -Force -Path $fypVisionRuntime | Out-Null
npm pack '@mediapipe/tasks-vision@1.2.3' --pack-destination $fypVisionRuntime
.\.venv\Scripts\python.exe prepare_visual_window.py --video "$fypDataset/s51/vid_s51_T1.avi" --model models/face_landmarker.task --output "$fypReplay/visual_inputs/s51_T1_000.ubfcframes"
.\.venv\Scripts\python.exe build_visual_replay.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --shap "$fypBatch/shap_attributions.json" --model-package "$fypReplay/ubfc_forest_package.json" --landmarker models/face_landmarker.task --runtime "$fypVisionRuntime/mediapipe-tasks-vision-1.2.3.tgz" --output-dir $fypVisionSite
.\.venv\Scripts\python.exe serve_device_benchmark.py --host 127.0.0.1 --port 8771 --view-only --replay "$fypVisionSite/index.html" --asset-dir "$fypVisionSite/assets"
```

打开终端显示的地址，在测试设备上选择准备好的帧包。如果手机与电脑连接同一可信私有网络，可将 `--host` 设为电脑的局域网 IPv4 地址。网页在设备本地读取帧包，导出整窗处理耗时、逐帧解码和关键点处理耗时，以及与同帧 Python 的对照结果。离线 AVI 转换和检测器加载单独计量。导出结果还包含与原始 AVI 基线特征的对照。[MediaPipe Face Landmarker 网页版](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Web)
