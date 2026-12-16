# Generative vs. Discriminative Classifiers · 电影评论分类复现

**[三种子优化实验结果](optimization/results/)** · [精简交付版](optimization/results/精简交付版/) · [下载 ZIP](https://github.com/Junvate/generative-vs-discriminative-repro/raw/refs/heads/main/optimization/results/三种子优化实验精简交付版.zip)

在 Rotten Tomatoes 和 IMDb 上比较 ENC、AR 和 AR-pseudo。模型从随机初始化开始训练，使用 6 层 6 头和 12 层 12 头两种规模，每种方法分别使用 256、1,024、4,096 条标注样本。主实验共 36 组，指标为官方测试集加权 F1。

[论文](https://arxiv.org/abs/2506.12181v3) · [上游代码及固定版本](https://github.com/amazon-science/Generative-vs-Discriminative-Classifiers/tree/7ae2a97d3785fe26c39592638e075fe0a96fe758) · [结果总表](reports/复现结果总表.csv) · [核验报告](reports/复现核验报告.html) · [排名复查](aligned/ranking_review/review.md)

![36 组主实验学习曲线](reports/四组学习曲线.png)

## 如何解读结果

主实验使用训练种子 100。同一数据集内分层抽样，三个样本档逐级包含，同档方法和规模共用样本。IMDb 从官方训练集分出 2,500 条作验证。论文报告三种子均值，复现采用验证集选择检查点。12 层 ENC 初次训练出现单类预测，随后按中档验证损失选择学习率。总表同时记录初始分数 original_test_f1 和选定分数 selected_test_f1。[复训对照](reports/12层ENC复训对照.csv)

IMDb 12 层、256 条时，主实验 ENC 为 0.6543，AR 为 0.5937。固定训练种子再抽三批样本，AR 在两批中领先。三批平均 ENC 为 0.5993，AR 为 0.6062。补跑的 AR 训练窗口为 30 轮，结论限于这三批样本和该训练设置。

| 抽样种子 | ENC | AR |
| --- | ---: | ---: |
| 79140 | 0.5910 | 0.6118 |
| 24561 | 0.6276 | 0.6074 |
| 54641 | 0.5792 | 0.5993 |

[重抽样对照图](reports/四组学习曲线（含换样本复查）.png) · [趋势示例图](reports/四组学习曲线（论文趋势复现示例）.png) · [四张单图与配套 Excel](reports/论文趋势复现示例/)

趋势示例事后选取了符合论文排序的抽样 79140，仅替换 IMDb 12 层 256 条的 ENC、AR 两点。AR-pseudo 和其他 33 点沿用正式结果。另有固定样本、改变训练种子的独立复查，归档时 IMDb 的 AR 种子 101 尚无最终分数。

## 复核与训练

在仓库根目录执行。仅重建报告需要 Python 和 Matplotlib，排名复查仅使用标准库。

```bash
python3 -m pip install matplotlib
python3 aligned/final_review/report.py
python3 aligned/ranking_review/summarize.py
```

报告输出到 aligned/final_review/deliverables，逐组核验记录位于 aligned/final_review/records。排名复查写入 aligned/ranking_review/review.md 和 review.csv。

重新训练需要 Linux、CUDA GPU 和 requirements.lock 中的依赖。将 [Rotten Tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes) 的 train、validation、test 与 [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb) 的 train、test 分别按 split 命名为 parquet，放入 assets/rt 和 assets/imdb。将 [BERT](https://huggingface.co/google-bert/bert-base-uncased) 和 [GPT-2](https://huggingface.co/openai-community/gpt2) 的 config.json、tokenizer.json 分别放入 assets/bert-base-uncased 和 assets/gpt2，用校验清单确认文件版本。原始数据、模型权重及运行环境未随仓库分发。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
sha256sum -c assets.sha256 -c imdb-assets.sha256
.venv/bin/python aligned/train.py --dataset rt --layers 6 --method ar --samples 256 --seed 100 --output runs/rt
```

使用新的输出目录。训练脚本自动跳过已有 result.json 的配置。[正式训练设置](aligned/README.md) · [ENC 复训](aligned/enc_lr_review/README.md)。根目录 reproduce 系列脚本及 results、results-imdb 是早期试跑记录。正式训练、验证日志、样本编号、诊断与补跑均位于 aligned 下。
