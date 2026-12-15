# 在 A800 上跑 Mean Pooling 与 SPT

本目录在 Rotten Tomatoes（RT）上比较 6 层 ENC 的池化方式、训练策略和任务内自预训练（SPT）。从随机权重开始。全部命令在 **generative-vs-discriminative-repro 仓库根目录** 执行。实验设计、六组对照与差值含义见 [实验设计](DESIGN.md)。

首次使用建议依次运行 `check`、`smoke`、`train`。训练只访问训练集和验证集。待主实验方案确定后，单独执行 `test`。

## 1. 确认环境和数据

优先沿用原 A800 复现环境。Linux 下在仓库根目录执行以下命令。若已激活其他等价环境，将 `PY` 改为对应解释器，例如 `PY=python`。GPU 编号仅为示例，使用你已获分配的卡。在集群已设置可见卡时保留原有的 `CUDA_VISIBLE_DEVICES`。

```bash
PY=.venv/bin/python
export CUDA_VISIBLE_DEVICES=0
"$PY" optimization/run.py check
"$PY" optimization/run.py plan --suite main
```

- `check` 校验本地文件的 SHA256、固定样本 ID、类别平衡、分词器和模型配置，打印实际 GPU、CUDA、PyTorch、Transformers 版本。预期为 8,530 条训练数据、1,066 条验证数据。默认不读取测试集。
- `plan` 仅需 Python 标准库，不加载 GPU、数据或模型。缺少环境时，可先预览计划。
- 新机器缺少原环境时，按仓库根目录的 [requirements.lock](../requirements.lock) 建立独立环境。原 A800 环境使用 PyTorch 2.7.0 和 Transformers 4.49.0。建议复用原有环境，避免改变基线。

```bash
# 仅在需要新建环境时执行
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
```

### 文件布局

```text
generative-vs-discriminative-repro/
├── optimization/                      本目录的所有脚本
├── assets.sha256                      仓库原有校验清单
├── aligned/enc6_review/lr1e-5/rt/
│   ├── enc-6-256/train_ids.json
│   ├── enc-6-1024/train_ids.json
│   └── enc-6-4096/train_ids.json
└── assets/
    ├── bert-base-uncased/
    │   ├── config.json
    │   └── tokenizer.json
    └── rt/
        ├── train.parquet
        ├── validation.parquet
        └── test.parquet               仅最终 test 命令使用
```

已有正式复现仓库时，只需放入 `optimization/`。不需要 maclab 的历史目录、`spt_*` 脚本、旧权重、GPT-2 或 IMDb 文件。脚本从本地读取配置、分词器和数据，禁用在线模型下载。原始数据不随代码分发。

数据另存时，设置环境变量 `OPT_ASSETS` 或在 `check/smoke/train/test` 后追加 `--assets /实际路径/assets`，两者均指向同时含有 `rt/` 和 `bert-base-uncased/` 的目录。命令行参数优先。校验清单与 ID 文件仍从仓库读取。

## 2. 先跑小规模检查

```bash
"$PY" optimization/test_optimization.py -v
"$PY" optimization/run.py smoke --out runs/optimization/smoke-a800
```

前一条用微型随机模型和合成数据检查池化、梯度、MLM、权重迁移、指标与评测流程。后一条用真实 RT 的 32 条训练数据和 32 条验证数据，保持正式模型尺寸，执行 6 个缩短的分类任务、1 轮 SPT、权重重载和预测复算。检查输出中的 `Verified 6 validation results` 和 `TRAIN_DONE`。这些分数仅用于检查程序。

无 GPU 的机器可用 `check --cpu`、`smoke --cpu --out runs/optimization/smoke-cpu`。正式训练和正式测试使用 CUDA。

## 3. 正式训练

### 推荐主实验

单张 A800、训练种子 100、三个样本档位。每档训练 6 个分类器，分别为 CLS 和 Mean 采用早停、固定 30 轮、预训练 5 轮后固定 30 轮。每档共享一条预训练轨迹。总计 18 个分类器和 3 条预训练轨迹。以下命令只需选择一种启动方式。

```bash
# 前台运行
"$PY" -u optimization/run.py train --suite main --seeds 100 \
  --out runs/optimization/a800-main
```

长任务也可以在同一目录使用 screen。以下命令继承当前 shell 已导出的可见卡和数据路径，调度日志写入输出目录的同级文件。

```bash
mkdir -p runs/optimization
screen -dmS rt-opt -L -Logfile "$PWD/runs/optimization/a800-main.log" \
  "$PY" -u optimization/run.py train --suite main --seeds 100 \
  --out runs/optimization/a800-main

# 查看调度进度和第一个工作进程的日志
screen -ls
tail -n 20 runs/optimization/a800-main.log
tail -n 20 runs/optimization/a800-main/logs/train-s100-n4096.log
```

日志文件在工作进程启动后生成。成功标记为输出目录中的 `TRAIN_DONE`。若 screen 版本不支持 `-Logfile`，可运行 `screen -S rt-opt`，在会话中运行前台命令，再按 Ctrl+A、D 分离。

### 按需选择训练范围

| `--suite` | 无预训练对照 | 预训练轮数 | 每个样本量、每个种子的分类任务数 |
|---|---|---|---:|
| `main`，默认 | 早停与固定 30 轮，各用 CLS 和 Mean | 5 | 6 |
| `pooling` | 早停与固定 30 轮，各用 CLS 和 Mean | 无 | 4 |
| `spt` | 固定 30 轮的 CLS 和 Mean | 5 | 4 |
| `sweep` | 固定 30 轮的 CLS 和 Mean | 1、5、10、20、50、100、200 | 16 |

每个正的预训练轮数都接两组固定 30 轮的监督训练。可用 `--spt-epochs` 覆盖预训练档位，允许 1 至 200 的不重复整数。无预训练对照自动加入。不同套件单独运行时会各自训练对照组。若先做主实验再扩充轮数，可以一开始就用 `main --spt-epochs 1 5 10 20 50 100 200`，一次覆盖全部组合。

```bash
# 只测池化和训练策略，不运行 MLM
"$PY" optimization/run.py train --suite pooling --out runs/optimization/a800-pooling

# 只在 256 条样本上复查短轮次，含 0 轮基线
"$PY" optimization/run.py train --suite spt --samples 256 --spt-epochs 1 5 10 20 \
  --out runs/optimization/a800-short-256

# 复查 maclab 的全部预训练长度和两个种子，共 96 个分类器和 6 条 MLM 轨迹
"$PY" optimization/run.py train --suite sweep --seeds 100 101 \
  --out runs/optimization/a800-sweep
```

### 并行与多种子

一个工作进程负责一个“训练种子 × 样本量”，按顺序运行该组所有条件。已指定多张可见卡时，默认每卡一个进程。未设置 `CUDA_VISIBLE_DEVICES` 时，默认仅使用 0 号卡。先安排 4,096 条的任务，某个进程完成整组后领取下一个组合。没有 DDP，单模型 batch、步数和数值精度不随并行度改变。

```bash
# 示例一，单张卡同时跑三个独立样本档位
CUDA_VISIBLE_DEVICES=0 "$PY" optimization/run.py train --suite main --jobs-per-gpu 3 \
  --out runs/optimization/a800-main-parallel

# 示例二，两张已分配的卡，每张同时跑两个进程，三训练种子
CUDA_VISIBLE_DEVICES=0,1 "$PY" optimization/run.py train --suite main --seeds 100 101 102 \
  --jobs-per-gpu 2 --out runs/optimization/a800-main-3seeds
```

并行度按实际空闲显存和负载选择。只有一个样本量、一个种子时，最多启动一个进程。多卡需要同一 GPU 型号。每个进程只看见分给它的卡。每个种子约需 2.5 GB 磁盘保存主实验权重，全扫描约需 8.2 GB，另留临时写入空间。

## 4. 读取结果和恢复中断

默认输出为仓库下的 `runs/optimization/<suite>/`，冒烟默认 `runs/optimization/smoke/`。显式的 `--out` 覆盖默认位置。以下以主实验为例。

```text
runs/optimization/a800-main/
├── run.json                         计划、软件版本、GPU 型号、代码和输入文件哈希
├── logs/train-s100-n256.log         各进程逐轮日志
├── s100/n256/                       另有 n1024、n4096 和其他种子目录
│   ├── train_ids.json               该组共用的训练样本编号
│   ├── pretrain/                    pooling 套件无此目录
│   │   ├── history.csv              MLM 损失、目标词数、学习率与步数
│   │   ├── encoder-5.pt             预训练 embedding 和 encoder
│   │   └── result.json              各轮次权重校验值
│   ├── early-cls-p0/                同级各组名称见实验设计
│   └── fixed-mean-p5/
│       ├── history.csv              每轮训练损失和验证指标
│       ├── result.json              主结果、最低损失与末轮指标、更新数和耗时
│       ├── selected.pt              按预先指定规则保留的分类模型
│       ├── validation.csv           验证样本 ID、真值、预测、正类概率
│       ├── test.json                单独评测后才有
│       └── test.csv                 单独评测后才有
├── report/
│   ├── validation_per_seed.csv      每组每个种子的结果与配对差
│   ├── validation_means.csv         跨种子均值与 F1 样本标准差
│   ├── test_per_seed.csv            单独评测后才有
│   └── test_means.csv               单独评测后才有
├── TRAIN_DONE                       训练完成且验证分数复算通过
└── TEST_DONE                        正式测试完成且测试分数复算通过
```

- 中断后查看 `logs/`，确认前一个调度进程和子进程已退出，使用**同一条命令和同一输出目录**重启。已完成任务校验后跳过。未完成的单个分类任务或预训练轨迹从头开始。脚本没有保存逐步优化器状态。
- 改动样本量、种子、里程碑、代码、软件版本或 GPU 型号时，使用新的 `--out`。同一目录有进程锁。脚本不会覆盖原复现目录或把冒烟结果合并进正式实验。
- 判断实验完成以成功标记和汇总文件为准。中间状态可直接看对应的 `history.csv`。完整汇总只接受全部预期条件，避免漏掉失败组。

## 5. 生成图表和最终测试

训练后自动生成验证 CSV。重新汇总只需 Python 标准库，绘图额外需要 Matplotlib。可在有绘图环境的电脑上进行，保留输出目录结构、JSON 与 CSV 即可，不需要复制权重或原始数据。

```bash
"$PY" optimization/report.py runs/optimization/a800-main --plot
```

输出为 `report/validation.png` 和 `report/validation.svg`。图中 Early 为早停，30/5 表示固定监督训练 30 轮、此前预训练 5 轮。误差线为跨训练种子的样本标准差。

**最终测试需单独启动。** 先用验证集确定要报告的套件和训练设置。以下命令会评测所指目录的全部已确定条件，不再搜索轮数或重选模型。沿用训练时的环境、GPU 型号和数据目录。

```bash
"$PY" optimization/run.py test --out runs/optimization/a800-main
"$PY" optimization/report.py runs/optimization/a800-main --split test --plot
```

评测会验证权重哈希，按该组池化方式重载并核对验证结果，再在官方测试集上打分。已完成的测试结果会跳过。绘图输出为 `report/test.png` 和 `report/test.svg`。不要用测试集结果重新选择超参数。

## 代码索引

- [run.py](run.py) 负责命令行、环境检查、并行调度和结果目录。
- [protocol.py](protocol.py) 定义实验组合、数据清单和样本编号。
- [model.py](model.py) 实现正文平均池化、动态掩码与权重迁移。
- [worker.py](worker.py) 训练模型、选取检查点并执行独立评测。
- [report.py](report.py) 从逐条预测复算分数，汇总并绘图。
- [test_optimization.py](test_optimization.py) 提供无需显卡的单元测试。
