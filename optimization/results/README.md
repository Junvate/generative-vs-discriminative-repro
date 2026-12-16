# Rotten Tomatoes 三种子优化实验

[实验解读](精简交付版/优化实验%202结果解读.md) · [六方案对照表](精简交付版/优化实验%202.xlsx) · [一页摘要](精简交付版/01%20三种子结果摘要.pdf) · [下载精简交付包](https://github.com/Junvate/generative-vs-discriminative-repro/raw/refs/heads/main/optimization/results/三种子优化实验精简交付版.zip)

6 层和 12 层 ENC 各比较六种方案。每种方案使用 256、1,024、4,096 条影评，种子 100、101、102 同时控制抽样和训练。共 108 组分类结果，另有 18 条自预训练轨迹。

与 CLS 早停基线相比，平均池化并固定训练 30 轮的 D 组在 18 次配对中全部领先。三档等权平均，6 层提升 2.79 个百分点，12 层提升 7.47 个百分点。12 层基线在 1,024 条时有一次仅得 33.54%，拉低了均值。

[6 层曲线](精简交付版/03%206层学习曲线.png) · [12 层曲线](精简交付版/04%2012层学习曲线.png) · [测试均值](analysis/test/means.csv) · [逐种子分数](analysis/test/per_seed.csv) · [配对差值](analysis/test/contrasts.csv) · [验证集分析](analysis/validation/) · [过拟合检查](analysis/overfit/)

## 复核结果

在仓库根目录运行以下命令，使用已保存的逐条预测复算测试分数。将 test 换成 validation 可复算验证分数。

```bash
python3 optimization/analyze.py optimization/results/a800-main optimization/results/rt6-s101-102 optimization/results/rt12-s100-102 --split test --expect-seeds 100 101 102 --out runs/recheck --reference reports/复现结果总表.csv
```

a800-main 为已核验的 6 层种子 100，另外两个目录保存 6 层补跑和 12 层全量实验。records/resume1 保存两次中断的历史记录，最终成绩采用重新完成的训练结果。仓库仅归档实验数据和报告，重新训练请参阅[运行说明](../README.md)。
