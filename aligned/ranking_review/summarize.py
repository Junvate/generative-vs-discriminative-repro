import csv
import json
import tempfile
from pathlib import Path
from statistics import mean, stdev

root = Path("aligned/ranking_review")
cases = [("imdb", 12, 256, "enc", "ar"), ("rt", 6, 1024, "ar-pseudo", "ar")]
records = []
lines = ["# 论文排名差异复查", "", "固定种子 100 的训练样本和验证划分，只改变训练随机种子。沿用正式实验由验证集选出的学习率和检查点规则。三次训练共用同一官方测试集。", ""]
for dataset, layers, size, first, second in cases:
    scores = {}
    for seed in (100, 101, 102):
        for method in (first, second):
            name = f"{method}-{layers}-{size}"
            baseline = Path(f"aligned/results/{dataset}/{name}")
            original = Path("aligned/final_review/records") / f"{dataset}-{name}.json"
            if seed == 100:
                result = json.loads(original.read_text())
                run = Path(result["source"])
            else:
                run = root/f"s{seed}"/dataset/name
                if not (run/"result.json").is_file(): continue
                result = json.loads((run/"result.json").read_text())
                matrix=json.loads((run/"test_confusion.json").read_text())
                assert sum(map(sum,matrix))==(25000 if dataset=="imdb" else 1066)
            for filename in ("train_ids.json","validation_ids.json"):
                assert (run/filename).read_bytes()==(baseline/filename).read_bytes()
            assert result['seed']==seed
            scores[seed,method] = result["test_weighted_f1"]
            records.append([dataset,layers,size,seed,method,result["test_weighted_f1"],result["validation_weighted_f1"],result["best_epoch"],str(run)])
    lines += [f"## {dataset} · {layers} 层 · {size} 条", "",f"| 训练种子 | {first} | {second} | 配对分差（前者减后者） |","|---|---:|---:|---:|"]
    diffs=[]
    for seed in (100,101,102):
        x,y=scores.get((seed,first)),scores.get((seed,second))
        delta=x-y if x is not None and y is not None else None
        if delta is not None: diffs.append(delta)
        lines.append("| "+" | ".join([str(seed),*[f"{v:.4f}" if v is not None else "进行中" for v in (x,y,delta)]])+" |")
    if len(diffs)==3:
        lines.append("")
        lines.append(f"三种子平均测试 F1：{first} {mean(scores[k,first] for k in (100,101,102)):.4f}，{second} {mean(scores[k,second] for k in (100,101,102)):.4f}。")
        lines+=["",f"平均配对差 {mean(diffs):+.4f}，跨训练种子的样本标准差 {stdev(diffs):.4f}。三次中 {sum(x>0 for x in diffs)} 次前者领先。"]
        if mean(diffs)<0:
            lines.append("三种子均值呈现了论文该档的排序。单种子结果和三种子均值存在差异。")
        else:
            lines.append("三种子均值仍与论文该档的排序不同。该对照使用本组固定样本，仅检验训练随机性的影响。")
pfile=root/"positions.json"
if pfile.is_file():
    v=json.loads(pfile.read_text())
    lines+=["## Rotten Tomatoes 的推理位置对照","","在同一份 6 层、1,024 条档 AR-pseudo 权重、同一官方验证集上，只改变推理输入的填充位置与位置编号。", "",
            "| 推理口径 | 验证集 F1 |","|---|---:|"]
    for text, k in [("课程实现：右填充，读取最后有效词元","current"),("公开脚本：固定左填充，默认绝对位置","upstream"),("保持左填充，按有效词元重新编号","upstream_position_corrected")]:
        lines.append(f"| {text} | {v[k]['f1']:.4f} |")
    lines+=["",f"同一档课程 AR 的验证 F1 为 {v['ar_reference']:.4f}。这项对照量化了位置处理对当前权重的影响，不能单独证明论文原图由哪一版代码生成。",""]
tfile=root/"positions_test.json"
if tfile.exists():
    t=json.loads(tfile.read_text())
    lines+=["",f"完整测试集：课程 AR-pseudo {t['current']['f1']:.4f}，公开左填充 {t['upstream']['f1']:.4f}，左填充并校正位置 {t['upstream_position_corrected']['f1']:.4f}；同档 AR {t['ar_reference']:.4f}。公开填充缩小了测试分差，但本种子测试排名仍与图 3 不同。",""]
tests=[root/f for f in ("positions_test.json","positions_101_test.json","positions_102_test.json")]
if all(f.is_file() for f in tests):
    paired=[json.loads(f.read_text()) for f in tests]
    lines+=["", "同一套权重在三种子上的官方测试集结果如下。", "", "| 种子 | AR 对照 | AR-pseudo 课程口径 | AR-pseudo 公开左填充 | AR-pseudo 校正位置 |","|---|---:|---:|---:|---:|"]
    for seed,x in zip((100,101,102),paired):
        lines.append(f"| {seed} | {x['ar_reference']:.4f} | {x['current']['f1']:.4f} | {x['upstream']['f1']:.4f} | {x['upstream_position_corrected']['f1']:.4f} |")
    for key,label in (("current","课程实现"),("upstream","公开推理口径"),("upstream_position_corrected","校正位置")):
        changes=[x[key]["f1"]-x["ar_reference"] for x in paired]
        lines.append(f"- {label}下，标签后置减标签前置的平均测试 F1 分差为 {mean(changes):+.4f}。")
    lines+=[""]
lines+=["## IMDb 的输入与训练口径对照",""]
imdb_template=root/"imdb_template.json"
if imdb_template.exists():
    q=json.loads(imdb_template.read_text())
    lines.append("同一 AR 权重的官方分层验证 F1：课程共享正文 512 上限 %.4f，作者文本模板 512 上限 %.4f，作者文本模板 1,024 上限 %.4f。" % (q["shared_512"],q["upstream_text_512"],q["upstream_text_1024"]))
lines+=["","固定种子与训练样本，ENC 按第 30 轮取值。在此对照中学习率仍为 1e-5，线性调度总轮数为 30。与主实验相比，轮数、检查点规则及调度长度同时变化，因此仅说明组合设置的敏感性。",""]
for batch in (16,32):
    trial=root/f"enc30-b{batch}"/"enc-12-256"
    if (trial/"result.json").is_file():
        row=list(csv.DictReader((trial/"validation.csv").open()))[-1]
        lines.append(f"- batch {batch}，第 {row['epoch']} 轮验证 F1 为 {float(row['weighted_f1']):.4f}。")
ref=json.loads(Path("aligned/final_review/records/imdb-enc-12-256.json").read_text())
arref=json.loads(Path("aligned/final_review/records/imdb-ar-12-256.json").read_text())
lines+=["",f"同种子正式实验的验证 F1 为 ENC {ref['validation_weighted_f1']:.4f}、AR {arref['validation_weighted_f1']:.4f}。这里使用验证分数比较协议，分数不同于上表的测试 F1。",""]
draws=[root/f"draw-{k}"/"enc-12-256" for k in (79140,24561,54641)]
if all((p/"result.json").exists() for p in draws):
    base=Path("aligned/results/imdb/enc-12-256")
    lines+=["## IMDb 的训练样本敏感性","", "固定模型种子 100、验证集、学习率和全部训练规则，仅在剩余训练集中按正负各半重新抽取 256 条。抽样种子取自公开代码；作者原始样本编号未逐项公开。该组仅评估 ENC 的验证表现，不用于选取正式测试成绩。",""]
    for p in draws:
        assert (base/"validation_ids.json").read_bytes()==(p/"validation_ids.json").read_bytes()
        ids=json.loads((p/"train_ids.json").read_text())
        assert len(set(ids))==256 and ids!=json.loads((base/"train_ids.json").read_text())
        x=json.loads((p/"result.json").read_text())
        lines.append(f"- 抽样种子 {p.parent.name.split('-')[1]}，验证 F1 {x['validation_weighted_f1']:.4f}，最佳轮次 {x['best_epoch']}。")
    lines.append("")
ar_draws=[p.parent/"ar-12-256" for p in draws]
if all((p/"result.json").exists() for p in ar_draws):
    lines+=["### 同样本下的配对验证","", "为检验抽样影响，三组重抽样全部补跑 AR，模型种子、验证集和其余训练超参固定。AR 统一取前 30 轮中验证 F1 最高的检查点，原始抽样也用相同窗口重算。ENC 保留最低验证损失规则。这里比较验证结果，独立于上方三训练种子的完整测试结果。","", "| 抽样 | ENC 验证 F1 | AR 验证 F1 | ENC 减 AR |","|---|---:|---:|---:|"]
    origar=Path("aligned/results/imdb/ar-12-256")
    origenc=Path("aligned/enc_lr_review/lr1e-5/imdb/enc-12-256")
    for e,a,label in [(origenc,origar,"主表")]+[(e,a,e.parent.name.split("-")[1]) for e,a in zip(draws,ar_draws)]:
        for f in ("train_ids.json","validation_ids.json"): assert (e/f).read_bytes()==(a/f).read_bytes()
        ev=json.loads((e/"result.json").read_text())["validation_weighted_f1"]
        curve=list(csv.DictReader((a/"validation.csv").open()))[:30]
        assert len(curve)==30
        av=max(float(q["weighted_f1"]) for q in curve)
        lines.append(f"| {label} | {ev:.4f} | {av:.4f} | {ev-av:+.4f} |")
    lines.append("")
if all((p/"paired_test.json").is_file() for p in draws+ar_draws):
    lines+=["### 三份重抽样的官方测试复评","", "在完成验证对照后，全部三对已选定的权重在同一官方测试集上各评一次；保留所有抽样结果。AR 训练窗口为 30 轮，ENC 采用原有验证损失选权重规则。这是附加的样本敏感性实验。","", "| 抽样种子 | ENC 测试 F1 | AR 测试 F1 | ENC 减 AR |","|---|---:|---:|---:|"]
    test_gaps=[]
    for e,a in zip(draws,ar_draws):
        ev=json.loads((e/"paired_test.json").read_text())["test_weighted_f1"]
        av=json.loads((a/"paired_test.json").read_text())["test_weighted_f1"]
        test_gaps.append(ev-av)
        lines.append(f"| {e.parent.name.split('-')[1]} | {ev:.4f} | {av:.4f} | {ev-av:+.4f} |")
    lines.append("")
    lines.append(f"三份新抽样中，AR 领先 {sum(d<0 for d in test_gaps)} 次，ENC 领先 {sum(d>0 for d in test_gaps)} 次。三份平均分差（ENC 减 AR）为 {mean(test_gaps):+.4f}。抽样改变了实测排名。该结果不识别作者实际使用的 256 条样本，也不代表所有随机抽样的平均表现。")
    lines.append("")
lines+=["## 可复现性说明","","论文图 8 中 IMDb 12 层、256 条时 AR 高于 ENC；图 3 中 Rotten Tomatoes 6 层、1,024 条时 AR 略高于 AR-pseudo。本文比较排名方向，没有将图中读数视为逐种子原始结果。","", "论文报告三种子均值，本组主表以单种子报告。补充实验固定了样本划分，衡量初始化、批次顺序和 dropout 的合并影响。原作者脚本还包含不同抽样、截断、验证及超参设置，因此不能仅凭排名差异把原因归给某一项。"]
def store(path,text):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(text)
    Path(f.name).replace(path)
store(root/"review.md","\n".join(lines)+"\n")
import io
buf=io.StringIO()
w=csv.writer(buf)
w.writerow(["dataset","layers","samples","training_seed","method","test_weighted_f1","validation_weighted_f1","best_epoch","source"])
w.writerows(records)
store(root/"review.csv",buf.getvalue())
print(len(records))
