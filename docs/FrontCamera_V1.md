# FrontCamera V1.0　前置成片评测

用于同场景自拍的工程复核。输入为设备子目录下的成片。报告回答这组中哪个人物、哪个区域有差异，哪些现象会影响解释，下一次 A/B 应保护什么。默认走 CPU，不依赖 GPU、VLM、联网服务或人工评分。

## 专家评审材料

如需盲评，请先使用匿名工作台和[独立看图记录单](review/FrontCamera_V1_Blind_Guide.pdf)，保存全部判断后再阅读技术说明。

- [技术评审说明 PDF](review/FrontCamera_V1_Expert_Review.pdf)
- [可编辑说明与评审回执](review/FrontCamera_V1_Expert_Review.md)

## 直接使用

在仓库根目录使用 Python 3.12。新建虚拟环境可以避免旧版同名 IQA 包遮蔽当前源代码。

```bash
git clone --branch feat/frontcamera-v1 https://github.com/baolinv0/FroneCamera.git
cd FroneCamera
python -m venv .venv
```

Windows PowerShell 执行 `.venv\Scripts\Activate.ps1`，Linux 执行 `source .venv/bin/activate`。然后安装两个本地包。

```bash
python -m pip install ./packages/iqa .
frontcamera --help
```

**已有评测目录**。双击其中的 `report.html` 可离线查看和打印。打开工作台可切换设备、逐人看原像素、匿名评审并保存修正。若移动过原片，给 serve 和 verify 追加 `--root "设备目录根路径"`。只读报告、查看已生成的裁片和保存评审无需原片，改框重算和原片校验需要原片。

```bash
frontcamera serve --run ./workspace/0717
```

在本机打开 [工作台](http://127.0.0.1:8151/) 或将 [独立盲评入口](http://127.0.0.1:8151/?blind=1) 交给尚未看过结果的评审人。Windows 也可直接使用 `.venv\Scripts\frontcamera.exe`。每个目录仅启动一个服务进程，默认限本机。跨机器传阅可复制只读报告，它含实拍预览，按项目权限保管。

**只有设备文件夹**。例如 `captures/A/01.jpg` 与 `captures/B/01.jpg`。以文件主名对齐，共用主名时按并集保留缺图。不同命名或重名时按自然序暂配。建议使用统一场景名。目录至少两个，输出使用新目录，避免覆盖既有评审。

```bash
frontcamera evaluate --root ./captures --out ./workspace/new
frontcamera verify --run ./workspace/new
frontcamera serve --run ./workspace/new
```

不提供记录时同样生成全图亮度、饱和度、亮度分布、候选脸及其原尺寸裁片。候选 U 编号只在单张图内有效，不能用 U1 推断另一台设备上的 U1 是同一人。人物对照为空时保留全图观察。使用「修正场景配对」交换同一设备的两个位置，「校正」可增删、拖动重画、改名。核对同组跨设备人物后使用一致的 P1、P2 等编号。交换场景后移入的脸退回 U 编号，改框后不沿用失效的五官坐标。旧版复核记录进入历史，不再参与报告或一致率。原片哈希改变则拒绝重算。

**复现 Camera0717**。将原始照片解压到一个目录，其直接子目录为各设备名。保留原始命名，使用含 `records/scene_asset_lookup.json` 的历史记录 ZIP。只复用对应关系、文件校验值和有效矩形，历史模型结论与评分不导入。场景族为本批拍摄环境的人工分组。先检查三组，通过后才在新目录运行全量。

```bash
frontcamera evaluate --root ./Camera0717 --records ./records.zip --scenes S01,S08,S23 --out ./workspace/pilot
frontcamera verify --run ./workspace/pilot
frontcamera serve --run ./workspace/pilot
```

完成检查后用 Ctrl+C 退出服务，再执行全量命令。

```bash
frontcamera evaluate --root ./Camera0717 --records ./records.zip --out ./workspace/0717
frontcamera verify --run ./workspace/0717
frontcamera serve --run ./workspace/0717
```

默认主对照 iP16 → S25，所有 Δ 为后者减前者。可在 evaluate 添加 `--pair S25 S26` 更改主对照。任意两台可在界面切换查看实测，十维结论与盲评固定到本次主对照。大图内存受限时用 `--workers 1`。支持 8 位 JPEG、PNG 和受支持的 HEIF。DNG 只查内嵌彩色 JPEG，既不渲染 RAW，也不与直接成片合并。

## 三层独立验收

| 层次 | 输入和共用关系 | 独立通过条件 |
|---|---|---|
| 独立 IQA | `qwen_tmqa.portrait.measure_photo` 复用 12 月色彩归一、亮度与方向处理。独立 CLI 及设备评测都直接调用它。 | 同一图与同一 ROI 在两个入口结果一致，基准与自身比较 Δ 为零。独立训练筛选、相同输入的算法版本比较维持原有验收。 |
| FrontCamera | 同场景实拍按人物关联共享量测，适配 10 月原尺寸裁片、标注修订、场景族反例及可回溯报告。 | 缺图不补位，未确认人脸不配对，十维逐项给出状态。可从证据回到样张、区域和工程建议。无复核也能出报告。 |
| 评价器验证 | `qwen_tmqa.portrait_validation.validate_direction` 读取冻结的同一对照及匹配人物的独立回答，不重复解码，不把复核反灌到自动结论。 | 无样本时返回 `not_measured` 和空一致率。匿名顺序还原正确，弃权、偏好、失效修订及重复记录不能充当亮度方向证据。 |

可只安装 `./packages/iqa`。独立测量与同输入版本差值命令如下。可选的 `--faces faces.json` 接收如 `[{"id":"P1","bbox":[12,30,80,100]}]`，单位为校正方向后的原图像素，依次是左、上、宽、高。候选图必须与基准具有相同输入、尺寸和空间配准，工具只检查尺寸。跨设备实拍切勿当成同输入算法 A/B。

```bash
python -m qwen_tmqa.portrait_cli --image baseline.jpg --candidate candidate.jpg --out ./workspace/ab
iqa-compare compare-versions --help
```

训练样本筛选、独立版本批处理及完整校准研究沿用[集成版说明](integration/QUICKSTART.md)。本工作台不自动准入训练样本，未修改专家确认和数据集隔离条件。

## 如何复核结果

1. 先检查照片配对、自拍镜像与取景差异，再看 P 编号。缩略图检查画面关系，1:1 局部可拖动看眼睛和皮肤。分区测量保留脸框、周边、背景及可用局部框的证据。
2. 盲评页面只请求不含设备名、自动结论和文件名的 A/B 投影。应让未看过该组结果的人从独立入口开始，填稳定评审代号。完成各人物和维度后再揭晓。显式揭晓或终裁会关闭该代号在该组的追加盲评，跨重启和改框保留。代号为本机自报，无法证明此前未查看过原片或普通工作台。
3. 需要时选择采纳、修正、驳回或证据不足。修正和驳回需写明理由。最新结论在报告汇总和逐组记录中显示，独立盲评、终裁和自动测量分列。无人工时不生成任何替代投票。
4. 验证页只检验 d01「哪一侧这张脸更亮」。线性 Y 差值绝对值不超过 0.01 预设为相近，用作工程检查带，尚未校准到人眼可见阈值。跨场景统计保留未经分档的数值正负。其余维度只保留观察和偏好，不能据此声称专家一致性、机型总排名或硬件因果。
5. 结果以 `run.json` 为准。原片映射与匿名种子保存在本地 `sources.json`，`media/` 保存无 EXIF 的预览及原尺寸无损裁片。`verify` 重新检查原片 SHA-256、裁片及框尺寸、决策重放、人工记录版本和报告内容，不代替人工核实人物身份。

线性 Y 由 sRGB 逆传递后按 0.2126、0.7152、0.0722 加权。编码亮度 Y′ 的近白与近黑界限为 0.98 和 0.02。两种均值和比例使用全部像素。分位数、饱和度与 Lab 用记录步长的均匀采样。脸周为框向外各扩 35% 后剔除所有人脸，背景取所有扩展框外。细节用灰度拉普拉斯方差，噪声代理用灰度高通标准差，两者都对纹理与锐化有响应。脸框可能含头发和背景，颊框也可能受镜像、遮挡或越界影响。矩形均值不能代替肤色精度或主观保真度。

## 回归测试

安装 `python -m pip install -e "./packages/iqa[dev]" -e ".[dev]"` 后，分别在仓库根目录和 `packages/iqa` 目录执行 `python -m pytest -q`。快速检查可在根目录仅运行以下目标。

```bash
python -m pytest -q tests/test_front_v1.py tests/test_v1_input.py tests/test_v1_decision.py tests/test_v1_report.py
python -m pytest -q packages/iqa/tests/test_portrait.py packages/iqa/tests/test_portrait_cli.py packages/iqa/tests/test_portrait_validation.py
```
