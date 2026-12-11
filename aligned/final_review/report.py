"""Export only independently verified results; mark partial reports as such."""
import argparse, base64, csv, html, io, itertools, json, math, os, tempfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
records=[json.loads(p.read_text()) for p in sorted((root/"records").glob("*.json"))]
if not records: raise SystemExit("No verified rows yet.")
key=lambda r:(r["dataset"],r["layers"],r["samples"],r["method"])
records.sort(key=key)
db={key(r):r for r in records}
assert len(db)==len(records)
sizes=(256,1024,4096)
methods=("enc","ar","ar-pseudo")
names=dict(rt="Rotten Tomatoes",imdb="IMDb",enc="ENC",ar="AR",**{"ar-pseudo":"AR-pseudo"})
out=root/"deliverables"
out.mkdir(exist_ok=True)
def save(name,b):
    p=out/name
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_bytes(b)
    tmp.replace(p)
def score(d,l,n,m):
    r=db.get((d,l,n,m))
    return r["test_weighted_f1"] if r else None
def fmt(x):
    return "待核验" if x is None else f"{x:.4f}"
stream=io.StringIO()
writer=csv.writer(stream)
writer.writerow(["dataset","layers","samples","method","seed","lr","original_test_f1","selected_test_f1","validation_f1","best_epoch","epochs_run","train_seconds","peak_torch_mib","test_true_negative","test_false_positive","test_false_negative","test_true_positive","checkpoint_directory"])
for r in records:
    (tn,fp),(fn,tp)=r["test_confusion"]
    writer.writerow([r["dataset"],r["layers"],r["samples"],r["method"],r["seed"],r["lr"],r["original_test_f1"],r["test_weighted_f1"],r["validation_weighted_f1"],r["best_epoch"],r["epochs_run"],r["train_seconds"],r["peak_allocated_mib"],tn,fp,fn,tp,r["source"]])
save("results.csv",stream.getvalue().encode("utf-8-sig"))
fig, axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
for ax,(d,l) in zip(axes.flat,itertools.product(("rt","imdb"),(6,12))):
    for m,col,mark in zip(methods,("#156082","#ba5121","#46915a"),("o","s","^")):
        yy=[score(d,l,n,m) for n in sizes]
        ax.plot(range(3),[float("nan") if v is None else v for v in yy],color=col,marker=mark,label=names[m],linewidth=2)
    ax.set_title(f"{names[d]} · {l} layers / {l} heads")
    ax.set_xticks(range(3),["256","1,024","4,096"])
    ax.set_ylim(.30,.92)
    ax.grid(axis="y",alpha=.22)
    ax.spines[["top","right"]].set_visible(False)
for ax in axes[:,0]: ax.set_ylabel("Test weighted F1")
for ax in axes[-1]: ax.set_xlabel("Labeled training examples")
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False)
fig.tight_layout(rect=[0,0,1,.94])
buf=io.BytesIO()
fig.savefig(buf,format="png",dpi=185)
plt.close(fig)
png=buf.getvalue()
save("learning-curves.png",png)
def table(cols,rows):
    return "<table><thead><tr>"+"".join(f"<th>{html.escape(str(x))}</th>" for x in cols)+"</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{html.escape(str(x))}</td>" for x in row)+"</tr>" for row in rows)+"</tbody></table>"
body=[f"<h1>影评分类的样本效率与标签位置</h1><p>课程作业扩展版 · 已通过最佳检查点独立复评 {len(records)}/36 组 · 种子 100。所有分数采用官方测试集加权 F1。空格标为待核验。</p>"]
body+=["<h2>核心对照</h2><p>论文图 2、3 对照 Rotten Tomatoes，附录图 8、9 对照 IMDb。论文报告三种子均值与离散程度，本实验给出单次观测；以下比较排名方向。</p>"]
for d in ("rt","imdb"):
    if all((d,12,n,m) in db for n in (256,4096) for m in ("enc","ar")):
        lo=score(d,12,256,"enc")-score(d,12,256,"ar")
        hi=score(d,12,4096,"enc")-score(d,12,4096,"ar")
        body.append(f"<p><b>{names[d]}，12 层。</b> ENC 减 AR 的分差从 256 条时的 {lo:+.4f} 变为 4,096 条时的 {hi:+.4f}。"+("观察到从 AR 领先到 ENC 领先的反转。" if lo<0<hi else "在所选档位没有观察到论文所讨论的低样本 AR 领先、高样本 ENC 追平或反超的完整两阶段模式。")+"</p>")
    for l in (6,12):
        gap=[]
        for n in sizes:
            a,b=score(d,l,n,"ar"),score(d,l,n,"ar-pseudo")
            gap.append("待核验" if a is None or b is None else f"{b-a:+.4f}")
        body.append(f"<p>{names[d]} {l} 层，AR-pseudo 减 AR 的分差（256 / 1,024 / 4,096 条）为 {' / '.join(gap)}。正值表示标签后置得分更高。</p>")
body+=["<p>论文图 3 中，Rotten Tomatoes 的标签后置方法在两种规模的 4,096 档领先；图 9 中 IMDb 同档的 AR 领先。曲线交叉的具体样本档位可能与论文不同。</p>"]
body.append('<img alt="两库两种模型规模的学习曲线" src="data:image/png;base64,'+base64.b64encode(png).decode()+'">')
body.append("<h2>36 组测试分数</h2>"+table(["数据集","层数","训练样本","ENC","AR","AR-pseudo"],[[names[d],l,n,*[fmt(score(d,l,n,m)) for m in methods]] for d,l,n in itertools.product(("rt","imdb"),(6,12),sizes)]))
def diff(a,b): return "待核验" if a is None or b is None else f"{a-b:+.4f}"
body.append("<h2>样本量增加带来的 F1 增益</h2>"+table(["数据集","层数",*[names[m] for m in methods]],[[names[d],l,*[diff(score(d,l,4096,m),score(d,l,256,m)) for m in methods]] for d,l in itertools.product(("rt","imdb"),(6,12))]))
for d,l in itertools.product(("rt","imdb"),(6,12)):
    if all(score(d,l,n,m) is not None for n in (256,4096) for m in methods):
        gains={m:score(d,l,4096,m)-score(d,l,256,m) for m in methods}
        winner=max(gains,key=gains.get)
        body.append(f"<p>{names[d]} {l} 层：从 256 至 4,096 条，{names[winner]} 的加权 F1 增益最大（{gains[winner]:+.4f}）。</p>")
body.append("<h2>从 6 层到 12 层的 F1 变化</h2>"+table(["数据集","训练样本",*[names[m] for m in methods]],[[names[d],n,*[diff(score(d,12,n,m),score(d,6,n,m)) for m in methods]] for d,n in itertools.product(("rt","imdb"),sizes)]))
body.append("""<h2>复现与复评口径</h2><ul>
<li>从零训练，两档模型的层数、头数和隐藏维度同时变化（6/6/384 和 12/12/768）。各档分层嵌套采样，同档方法与规模共享样本编号。Rotten Tomatoes 使用官方划分 8,530 / 1,066 / 1,066。IMDb 从官方训练集 25,000 条中按标签分层留出 2,500 条，官方测试集 25,000 条。</li>
<li>AR 与 AR-pseudo 使用相同 GPT-2 正文词元、右侧截断、含模板上限 512。正文预算 506 个词元，测试集中 Rotten Tomatoes 有 0/1,066 条、IMDb 有 3,247/25,000 条触发截断；这衡量文本截断比例，GPU 时间还受模型、序列长度与实际轮数影响。</li>
<li>ENC 使用 batch 16、最多 200 轮，以验证损失选权重，10 轮早停。AR 系列使用 batch 8、学习率 1e-5、最多 500 轮，以验证加权 F1 选权重，早停耐心 100、最小改善 0.001。论文附录 B 的 ENC 固定 30 轮，AR 最多 100 轮，论文与仓库在部分细节上存在差异。</li>
<li>ENC 初始学习率为 5e-5。观察到单类退化后，两个数据集的 12 层 ENC、Rotten Tomatoes 的 6 层 ENC 均在 1,024 条档对比 1e-5 与原值，以最低验证损失决定是否跨档复用。补充设置是在基线结果已被查看后提出的，原始与选定版本的得分均保留在表格中。IMDb 6 层沿用原配置。AR 系列使用原配置。</li>
<li>每份入表结果都重新载入最佳检查点，复算验证与测试加权 F1；核对类别分布、训练编号、最佳轮次、实际耗时及峰值显存。CSV 含测试混淆矩阵、源检查点目录及原始基线成绩。耗时含逐轮验证及保存权重，显存采用 PyTorch 峰值已分配量。</li>
<li>每组分数表见同目录 results.csv；每行列明原始与选用的实际版本。训练与复评脚本、样本编号和全套日志指标收录于最终生成的 reproduction.zip。</li><li>上游 amazon-science/Generative-vs-Discriminative-Classifiers 固定提交 7ae2a97d3785fe26c39592638e075fe0a96fe758。使用本组适配脚本，单卡独立训练、动态填充，AR-pseudo 在最后一个有效模板词元读取标签分数。单种子结果仅支持本设置下的趋势判断。</li></ul>""")
save("report.html",('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>影评分类复现报告</title><style>body{max-width:940px;margin:40px auto;padding:0 20px;color:#172d36;font:16px/1.65 system-ui,sans-serif}h1,h2{line-height:1.3}h2{margin-top:2em}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:.45em;border-bottom:1px solid #ccd6db;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#edf3f5}img{width:100%}li{margin:.45em 0}</style><main>'+''.join(body)+'</main></html>').encode())
print("Verified rows exported:",len(records))
