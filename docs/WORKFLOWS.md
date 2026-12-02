# 独立 IQA：版本比较与训练数据筛选

IQA 可单独安装，不需要 FrontCamera API、数据库或网页：

```bash
# 独立分支：在仓库根目录安装
python -m pip install .
# 集成分支：从 FrontCamera 仓库根目录安装
python -m pip install ./packages/iqa
iqa-compare --help
```

## 比较算法版本

按完全相同的相对路径比较，支持多版本和子目录。输出 JSON 包含逐图证据、缺失记录、每版本汇总；CSV 同时保留缺失候选，不因缺图改变配对位置。

```bash
iqa-compare compare-versions \
  --baseline-root /data/baseline \
  --candidate-root /data/version1 \
  --candidate-root /data/version2 \
  --source-root /data/source \
  --output /results/versions.json
```

没有共同输入目录时可省略 `--source-root`。输出仍能报告渲染结果差异，但共同源身份保持缺失。不同图像扩展名、不同分辨率、场景对应关系需要显式 manifest；程序不猜测配对或自动缩放。目录相对路径只表示用户声明的对应关系，不能证明源身份。

批次 `status` 的含义：

| 状态 | 含义 |
| --- | --- |
| `COMPLETE` | 所有基准图均有候选，无缺失、额外候选或拒绝记录；这只表示比较覆盖完整 |
| `PARTIAL` | 有比较记录，但存在缺图、额外候选、缺失已声明的源图或无效证据 |
| `NO_COMPARISONS` | 没有任何基准—候选对应对；缺失记录仍保留 |

默认成功写出完整诊断后退出 0。自动化中增加 `--require-complete`：覆盖不完整时写出诊断并退出 3；配置或读写错误退出 2。每版本的 `measured_metrics` 记录有效比较中的均值、最小值、最大值和参与数量；拒绝或缺失记录不补零，不进入均值。`compared_count` 是已生成比较记录数，包括明确拒绝的记录。完整性只覆盖配对、可解码资产及未被拒绝的比较；例如小图缺少足够对齐纹理、缺少人脸区域或没有真实 Judge，仍可能覆盖完整且需要 REVIEW。任何亮度/色彩/纹理差值均不自动解释为质量提升。

对单个场景、不同编码或多人 ROI，使用已有 manifest 接口：

```bash
iqa-compare evaluate --manifest /data/comparison.json --output /results/scene.json
```

`algorithm` 用于同一输入的算法输出；`device` 用于不同手机拍摄。后者包含采集条件混杂，不能直接转成同输入训练标签。

## 筛选训练数据

已有九档候选流程用真实独立 Judge 生成建议，保存评测绑定和排除理由：

```bash
qwen-tmqa evaluate --root /data/levels --source-root /data/source \
  --config selection.yaml --output /results/evaluation
qwen-tmqa select-candidates \
  --results /results/evaluation/evaluations.json \
  --root /data/levels --source-root /data/source --config selection.yaml \
  --run-manifest /results/evaluation/evaluation_run_manifest.json \
  --splits /data/splits.csv --output /results/candidates
qwen-tmqa export-training \
  --candidates /results/candidates/candidate_suggestions.jsonl \
  --confirmations /data/human_confirmations.jsonl \
  --splits /data/splits.csv --output /results/training
```

`run-manifest` 必须使用当前 evaluate 配套生成的 `evaluation_run_manifest.json`，不能混用历史结果。`selection.yaml` 是操作者准备的真实 Judge 配置，候选选择使用 Prompt 3.4。训练准入要求：完整 canonical/group split 信息、仅 train、同源算法证据、至少两个独立 Judge、无 fatal、真实人工确认、源和候选摘要一致以及明确标签作用域。模型建议的训练权重为 0；真实人工确认通过后才导出训练标签。任意非九档候选可调用已有 Python `TrainingCandidate` 和 `export_training_data`，沿用相同准入要求。

版本比较的测量汇总服务于定位回退和安排人工检查，不生成正式训练标签。mock/合成实验只检验软件行为；真实模型准确率和训练收益需要手机实拍、盲审及训练验证。
