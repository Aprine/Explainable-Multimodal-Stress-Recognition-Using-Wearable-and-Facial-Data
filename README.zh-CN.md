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

`grouped_splits.json` 列出每种模态的特征列、各参与者的窗口统计及外层留一参与者划分。划分仅纳入每种模态的两类标签都有通过质量检查的窗口、且无待核查身份问题的参与者。`s56` 的问卷存在重复情况，三个模态的特征仍保存在 CSV，暂缓将其用于训练或测试。内层要求五折参与者分组，所以外层每折的训练部分至少需要五位参与者。当前可用人数最多五位，生成的外层划分仅用于探索性工作。
