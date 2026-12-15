# A800 上的 RT-6 与 RT-12 优化实验

用 Rotten Tomatoes 的 256、1,024、4,096 条分层子集，比较 CLS 与正文平均池化、早停与固定训练 30 轮、是否加入 5 轮任务内自预训练（SPT）。[实验设计](DESIGN.md) 说明每组改动、论文来源与比较方法。

## 本次新增哪些实验

**如果 RT-6 的 seed 100 已完成整套 A–F，只需启动 `rt6` 和 `rt12` 两项正式训练。** 两项都运行三档样本量、六种方法。下表的命令名接在 `bash optimization/a800.sh` 后面，准备环境后按第 2 节执行。

| 本次安排 | 快捷命令 | 模型 | 种子 | 分类 / MLM 轨迹 | 默认目录（相对 `runs/optimization/`） |
|---|---|---|---|---:|---|
| **已有，核验后复用** | 仅缺失时跑 `rt6-base` | RT-6 | 100 | 18 / 3 | `a800-main/` |
| **新增 ①，补两个种子** | `rt6` | RT-6 | 101、102 | 36 / 6 | `rt6-s101-102/` |
| **新增 ②，跑全三个种子** | `rt12` | RT-12 | 100、101、102 | 54 / 9 | `rt12-s100-102/` |

已有第一行时新增 **90 次分类、15 条预训练**。最终为两个规模各 3 个种子，合计 108 次分类和 18 条预训练。RT-12 的 seed 100 也要新跑。原复现的 `aligned/` 结果仅用于历史对照，不能替代含 A–F 的优化实验目录。

新版与 [正式复现](../aligned/train.py) 一样，每个种子同时控制抽样与训练。旧版固定抽样 100 的 101、102 与本次新增任务不等价。可从新版 `run.json` 的 `sampling="paired"`、`layers`、`seeds` 和结果目录的 `s种子/n样本量/train_ids.json` 识别。A–F 是六种方法，和新旧批次无关。

## 1. 服务器准备

在已有复现仓库中使用完整的新版 `optimization/`，从仓库根目录用 Bash 执行。优先沿用原 A800 的 `.venv` 和 [requirements.lock](../requirements.lock)（PyTorch 2.7.0、Transformers 4.49.0）。新建环境时可以用 `python3 -m venv .venv` 和 `.venv/bin/python -m pip install -r requirements.lock`。绘图另需 Matplotlib，纯 CSV 汇总只用 Python 标准库。

- 保留仓库的 `assets.sha256`、`aligned/enc6_review/lr1e-5/rt/enc-6-*/train_ids.json`、`aligned/enc_lr_review/lr1e-5/rt/enc-12-*/train_ids.json` 和 `reports/复现结果总表.csv`。对照历史分数时还会读取该表所列目录的 `train_ids.json`。
- 本地 `assets/` 应包含 `bert-base-uncased/{config.json,tokenizer.json}` 和 `rt/{train.parquet,validation.parquet}`，仅最终评测需要 `rt/test.parquet`。其他位置可导出 `OPT_ASSETS=/实际路径/assets` 或用 `--assets` 指定。训练禁用在线下载。
- 一个种子的主实验权重约占 2.5 GB（6 层）或 9.2 GB（12 层）。本次补跑建议预留 40 GB 以上，供权重和中间文件使用。

```bash
export PY=.venv/bin/python        # 已激活环境时也可设为 python
export CUDA_VISIBLE_DEVICES=0     # 示例。若集群已分配卡，保留集群设置
export BASE6=runs/optimization/a800-main   # 改成已有 RT-6 seed 100 的 run.json 所在目录
bash optimization/a800.sh plan
bash optimization/a800.sh check
bash optimization/a800.sh smoke
```

| 准备命令 | 检查内容 | 成功时应看到 |
|---|---|---|
| `plan` | 预览两批新增任务，不读数据、不检查旧目录 | RT-6 的 36 + 6，RT-12 的 54 + 9 |
| `check` | 检查设备、软件版本、文件哈希、三种子各档 ID，运行单元测试 | `IDs verified` 及单元测试 `OK` |
| `smoke` | 用 RT-12、seed 101、训练和验证各 32 条，缩短训练并检查保存、重载和预测 | `Verified 6 validation results`，写入 `$OUT/smoke-rt12-s101/` |

`smoke` 不计入正式实验。无显卡可用时，运行 `"$PY" optimization/run.py check --layers 12 --seeds 100 101 102 --cpu` 和 `"$PY" optimization/run.py smoke --layers 12 --seeds 101 --cpu --out runs/optimization/smoke-cpu`。正式训练和最终测试均用 CUDA。

## 2. 训练命令

### 先判断 RT-6 seed 100 能否复用

以下命令只读旧目录，检查批次、任务和完成标记。若没有旧结果，直接按下方的第二种情况处理。

```bash
"$PY" - "$BASE6" <<'PY'
import json, sys
from pathlib import Path
if not sys.argv[1]:
    raise SystemExit("Set BASE6 to the RT-6 seed 100 directory first.")
root = Path(sys.argv[1])
if not (root / "run.json").is_file():
    raise SystemExit(f"No run.json at {root}. Check BASE6 before running rt6-base.")
cfg = json.loads((root / "run.json").read_text())
expected = {"dataset": "rt", "layers": 6, "seeds": [100], "suite": "main",
            "sizes": [256, 1024, 4096], "milestones": [5], "smoke": False}
wrong = [k for k, v in expected.items() if cfg.get(k) != v]
if wrong or not (root / "TRAIN_DONE").is_file():
    raise SystemExit(f"Check BASE6, TRAIN_DONE and these settings: {wrong}")
print("RT-6 seed 100 found. Run rt6 and rt12 only.")
PY
```

- **已完成**时直接跑下方两批新增实验。若旧结果存放在其他位置，只调整 `BASE6`，无需移动权重。
- **从未跑过 A–F 的 seed 100** 时，将 `BASE6` 指向新目录，先运行 `bash optimization/a800.sh rt6-base`。这条命令只跑 RT-6 的 100，之后仍需执行 `rt6` 和 `rt12`。
- **目录不符或旧任务中断**时，先核对路径和原命令。旧版任务用原版本完成，或换空目录用新版重跑。合并时会继续核对样本、环境和训练设置，最终测试还需要原 `selected.pt` 权重。

### 新增 ① 和 ② 的启动命令

以下三种启动方式任选一种。前台串行时，第一条结束后再运行第二条。

```bash
# 新增 ①  RT-6，只跑 101、102
JOBS=2 bash optimization/a800.sh rt6
# 新增 ②  RT-12，跑 100、101、102
JOBS=1 bash optimization/a800.sh rt12
```

若已分配两张 A800，也可用以下 screen 命令分别启动。卡号仅作示例。日志要等对应进程启动后才会生成。

```bash
CUDA_VISIBLE_DEVICES=0 JOBS=2 screen -dmS opt6 bash optimization/a800.sh rt6
CUDA_VISIBLE_DEVICES=1 JOBS=1 screen -dmS opt12 bash optimization/a800.sh rt12
screen -ls
tail -n 12 runs/optimization/rt6-s101-102/logs/train-s101-n4096.log
tail -n 12 runs/optimization/rt12-s100-102/logs/train-s100-n4096.log
```

也可直接使用下列等价 Python 命令。这里显式使用默认路径。若设置了自定义目录，要同步调整 `--out`。

```bash
# RT-6 补跑另外两个种子
"$PY" -u optimization/run.py train --layers 6 --seeds 101 102 \
  --suite main --jobs-per-gpu 2 --out runs/optimization/rt6-s101-102

# RT-12 三个种子
"$PY" -u optimization/run.py train --layers 12 --seeds 100 101 102 \
  --suite main --jobs-per-gpu 1 --out runs/optimization/rt12-s100-102
```

若自行在一个目录中训练了 RT-6 全部三个种子，后续请使用第 3 节的 Python 命令，只传入两个规模的实际目录。快捷汇总命令按开头的三目录布局读取，不能再重复传入 seed 100。

### 如何确定两批新增任务都已完成

以各目录的 `TRAIN_DONE` 和 `report/validation_per_seed.csv` 为准。默认布局下，新增 ① 目录有 `s101/`、`s102/` 两个种子目录和 36 条分类结果，新增 ② 有 `s100/`、`s101/`、`s102/` 三个种子目录和 54 条分类结果。若进程退出但缺少标记，先检查该目录的 `logs/train-s*-n*.log`。

### 其他配置与恢复

- `--layers` 默认 6，可改为 12。两者按正式复现分别使用 6 头/384 维、12 头/768 维，FFN 都为 3,072，分类学习率均为选定的 `1e-5`。同一模型、档位、种子下两个池化分支复用同一预训练权重。
- `--seeds` 默认 100，支持多个整数。`--samples` 默认三档，可传子集。每个进程运行一个“种子 × 样本量”下的所有条件。多张可见卡应型号相同。没有指定可见卡时默认使用 0 号卡。并行不改变单模型的 batch 或精度。
- 套件 `main` 跑 A–F，`pooling` 跑 A–D，`spt` 跑 C–F，`sweep` 在固定 30 轮下对照 0、1、5、10、20、50、100、200 轮预训练。除 `pooling` 外可用 `--spt-epochs 1 5 10` 等覆盖正的里程碑，0 轮对照自动加入。
- 中断后确认旧进程已退出，重复原命令。完成的任务核验后跳过，未完成的分类任务或 MLM 轨迹从头重跑。不同层数、种子集合、任务、训练代码或环境使用不同目录。默认是 `runs/optimization/rt<层数>-<套件>/`，推荐明确指定 `--out`。
- 旧版 `c98e5ec` 的 **RT-6 单种子 100** 与新版样本一致，支持直接合并和评测。旧版 101、102 使用固定抽样 100，必须重跑。旧版未完成的任务请用原版本完成或在新目录重跑。切勿改旧 `run.json` 绕过检查。

## 3. 总体分析、过拟合分析和测试

### 先分析验证集

以下四个快捷命令都按开头的三目录布局读取，合并时要求每组都有 100、101、102。重开终端后请重新导出自定义变量。分析命令去掉 `PLOT=1` 即只生成 CSV 和清单。

```bash
# 三个目录都有 TRAIN_DONE 后执行，无需显卡或模型权重
PLOT=1 bash optimization/a800.sh validation
PLOT=1 bash optimization/a800.sh overfit
```

### 确定方案后再测试

`test` 会先重新核验验证集汇总，再依次读取三份目录中的模型，访问官方测试集。`summary` 只汇总已有测试结果，不会运行推理。

```bash
# 需要训练环境、selected.pt 权重和 rt/test.parquet
bash optimization/a800.sh test
# 三个目录都有 TEST_DONE 后执行，无需 GPU
PLOT=1 bash optimization/a800.sh summary
```

### 单目录检查和自定义合并

单独检查新增 ① 时，`report.py` 只汇总 101、102，结果不含 100。下方两条命令分别示范如何检查单批、如何把已有 100 与新增 ① 合并为 RT-6 三种子结果。不需要等待 RT-12。

```bash
"$PY" optimization/report.py runs/optimization/rt6-s101-102 --split validation --plot
"$PY" optimization/analyze.py "$BASE6" runs/optimization/rt6-s101-102 \
  --expect-seeds 100 101 102 --out runs/optimization/analysis-rt6 --split validation
```

两个规模完整合并时，可使用以下 Python 命令代替快捷汇总。若只分析已有结果，在原仓库中按原结构复制运行目录的 JSON、CSV、`TRAIN_DONE` 和测试完成后的 `TEST_DONE` 即可。跨目录合并支持一个目录内有多个种子，也支持每个种子分别训练。旧版单独的 `report/` 汇总表不足以校验配对关系。

```bash
# Bash 数组，每个目录应包含 run.json。自定义路径时同步调整下方目录
roots=("$BASE6" runs/optimization/rt6-s101-102 runs/optimization/rt12-s100-102)
dest=runs/optimization/analysis
"$PY" optimization/analyze.py "${roots[@]}" --out "$dest" --split validation \
  --expect-seeds 100 101 102 --reference reports/复现结果总表.csv --plot
"$PY" optimization/overfit.py "${roots[@]}" --out "$dest" --expect-seeds 100 101 102 --plot

# 已逐目录执行 test 后再用这条命令
"$PY" optimization/analyze.py "${roots[@]}" --out "$dest" --split test \
  --expect-seeds 100 101 102 --reference reports/复现结果总表.csv --plot
```

如果要分别测试，使用 `"$PY" optimization/run.py test --out "$BASE6"`，其他目录逐一替换路径，无需再传层数和种子。测试前检查数据、代码、环境和权重摘要，重载后验证主指标。旧版 seed 100 的兼容只对已知原版脚本摘要开放。测试结果已存在时跳过，不用测试分数重选参数。

三份目录完整时，`validation` 和 `summary` 各应报告 108 条分类结果、36 组均值和 54 项分组对照（2 个规模 × 3 档 × 9 项）。`overfit` 应报告 108 条监督训练轨迹。汇总表的 `seeds` 应为 3，`seed_ids` 应为 `100 101 102`。历史复现对照是例外，见下一节。

## 4. 到哪里找结果

**每份训练目录** 含以下文件。

```text
run.json                            参数、输入、样本摘要、软件和代码版本
logs/train-s101-n256.log            各种子和档位的进程日志
logs/test-s101-n256.log             独立评测进程日志
test_input.json                     官方测试集文件哈希，仅 test 后生成
s101/n256/
  train_ids.json                    本组各方法共用的样本编号
  pretrain/                         MLM 逐轮 history.csv、encoder-5.pt、result.json
  fixed-mean-p5/                    A–F 各自独立目录
    history.csv                     每轮训练损失和验证指标
    selected.pt                     按预先规则选定的模型
    result.json                     选定、最低验证损失、末轮结果及耗时
    validation.csv                  逐条真值、预测、正类概率
    test.csv, test.json             仅 test 后生成
report/validation_per_seed.csv       本目录每组、每个种子的验证分数
report/validation_means.csv          本目录跨种子均值。测试后另有 test_per_seed.csv、test_means.csv
TRAIN_DONE, TEST_DONE               各阶段完成标记
```

**合并目录** 默认为 `runs/optimization/analysis/`，下设 `validation/`、`test/` 和 `overfit/`。`validation/` 和 `test/` 各自生成下表中的文件。均值按种子等权，`_sd` 为样本标准差，单种子留空。F1、Accuracy、AUC、正类预测占比、置信度和 ECE 用 0–1 表示，`_pp` 列为百分点。

| 文件 | 主要用途 |
|---|---|
| `per_seed.csv`、`means.csv` | 每种规模、样本量和方法的逐种子指标、均值与标准差，含 Brier、CE、分类耗时与峰值显存 |
| `overall.csv` | 每个种子内先对不同样本量等权平均，再跨种子汇总，分开列出两种规模 |
| `contrasts_per_seed.csv`、`contrasts.csv` | 同种子配对差、差值标准差和正增益次数。主实验覆盖池化、SPT、训练策略、交互以及联合方案共 9 项 |
| `scale_per_seed.csv`、`scale.csv` | 相同种子、样本和方法上的 RT-12 减 RT-6。有配对时才生成 |
| `reference.csv` | 指定 `--reference` 后生成。逐项核对复现表的层数、种子、样本量及编号。当前复现表只含 seed 100，因此仅做该种子的历史对照 |
| `comparison.png/svg` | `--plot` 输出主方案的 F1 学习曲线及 Mean 减 CLS 的差值，误差线为跨种子标准差。其他预训练轮次见 CSV |
| `inputs.json` | 所用目录、层数和种子等来源信息 |

**过拟合分析** 只读监督训练和验证记录，写到 `overfit/`。查看 `curves.csv`、`per_seed.csv`、`means.csv` 及每个规模和样本量的 `rt*-n*-*.png/svg`。图中每条线对应一个种子，圆圈为最低验证 CE 轮，叉号为末轮。各组按实际结束轮数绘制，不补齐早停曲线。

- `min_*` 表示在最低验证 CE 轮取值，`last_*` 表示末轮取值，`delta_*` 为末轮减最低 CE 轮。`min_f1` 是最低 CE 轮的 F1。
- `train_down_val_up_count` 统计同时出现训练损失下降和验证损失上升的种子数。结合 `delta_f1_pp`、`delta_ece10_pp` 分析，勿把它当作显著性检验。
- 新版每轮都记录置信度、10 区间 ECE 和 Brier。旧版只有选定轮的概率，缺失值留空。校准对照仅对两端都有数据的种子求均值，`calibration_pairs` 显示其数量。分类耗时不含共享的 MLM 阶段。

合并时会拒绝重复任务、种子不齐、同种子编号不一致、旧版固定抽样的其他种子及不兼容的训练设置。检查路径时以各目录的 `run.json` 和合并目录的 `inputs.json` 为准。若只有 101、102 的结果，请省略 `--reference`，因为历史表没有这两个种子的记录。

## 5. 命令和脚本速查

### Bash 环境变量

| 变量 | 默认值 | 作用 |
|---|---|---|
| `PY` | `.venv/bin/python` | 解释器路径。执行 Python 示例前需在当前 shell 设置 |
| `CUDA_VISIBLE_DEVICES` | 未设置时仅用卡 0 | 一张卡写 `0`，多卡可写 `0,1`，以实际分配为准 |
| `JOBS` | `1` | 每张卡并行的独立进程上限，仅用于正式训练和测试 |
| `OPT_ASSETS` | 仓库下的 `assets/` | 包含 `rt/` 和 `bert-base-uncased/` 的数据根目录 |
| `OUT` | `runs/optimization` | 快捷脚本的输出根目录 |
| `BASE6` | `$OUT/a800-main` | 已有 RT-6 seed 100，或 `rt6-base` 新建的位置 |
| `EXTRA6` | `$OUT/rt6-s101-102` | 新增 ① 的训练输出 |
| `ALL12` | `$OUT/rt12-s100-102` | 新增 ② 的训练输出 |
| `ANALYSIS` | `$OUT/analysis` | 合并输出目录 |
| `PLOT` | `0` | 设为 `1` 时，`validation`、`overfit`、`summary` 同时生成 PNG 和 SVG |

自定义路径使用 `export` 传给子进程。只改 `OUT` 时，已显式导出的 `BASE6` 等路径优先。直接调用 Python 时用 `--out`、`--jobs-per-gpu` 和 `--plot` 传入对应设置。

### 运行入口与内部模块

| 文件 | 使用方式 |
|---|---|
| [a800.sh](a800.sh) | 快捷入口。准备阶段用 `plan`、`check`、`smoke`，正式训练用 `rt6`、`rt12`，缺少 100 才用 `rt6-base`。分析用 `validation`、`overfit`，最终评测用 `test`，测试汇总用 `summary` |
| [run.py](run.py) | Python 调度入口，支持 `plan`、`check`、`smoke`、`train`、`test`。用 `python optimization/run.py train --help` 查看参数，其他子命令同理 |
| [test_optimization.py](test_optimization.py) | `"$PY" optimization/test_optimization.py -v` 单独运行 CPU 单元测试。`check` 快捷命令已包含此项，不读取官方测试集 |
| [report.py](report.py) | 单目录复算并写入该目录的 `report/`。目录为位置参数，`--split validation` 或 `--split test`，可加 `--plot` |
| [analyze.py](analyze.py) | 合并一个或多个运行目录。需要 `--out`，支持 `--expect-seeds`、`--split`、`--plot`。传 `--reference` 时额外读取历史复现表和对应训练编号 |
| [overfit.py](overfit.py) | 合并监督训练轨迹。需要 `--out`，支持 `--expect-seeds` 和 `--plot`，只分析验证记录，无 `--split` 参数 |
| [protocol.py](protocol.py) | 内部模块，生成实验组合、分层样本编号和校验摘要 |
| [model.py](model.py) | 内部模块，负责分词、CLS/Mean、动态掩码、迁移与评估 |
| [worker.py](worker.py) | 由调度器启动，每个进程处理一个种子和样本档位。不要单独启动，以免绕过调度锁和环境核验 |
| [.gitattributes](.gitattributes) | 保持启动脚本使用 Linux 的 LF 换行符 |

### `run.py` 参数适用范围

| 参数 | 适用子命令 | 用法 |
|---|---|---|
| `--layers`、`--seeds` | `plan`、`check`、`smoke`、`train` | 每次选一个模型规模，可给多个不重复种子。直接调用时默认 6 层、单种子 100 |
| `--suite`、`--samples`、`--spt-epochs` | `plan`、`train` | 默认 `main` 和三档样本。自定义 SPT 轮数须为 1–200 内不重复的整数，0 轮对照自动加入 |
| `--assets` | `check`、`smoke`、`train`、`test` | 参数值优先于 `OPT_ASSETS` |
| `--cpu` | `check`、`smoke` | 不使用 CUDA |
| `--jobs-per-gpu` | `train`、`test` | 每卡并行进程数上限，正整数，默认 1 |
| `--out` | `smoke`、`train`、`test` | 训练时指定输出目录。测试时必填，指向已有训练目录，由脚本读取原配置 |
