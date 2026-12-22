# -*- coding: utf-8 -*-
"""生成论文插图（中文标注）。"""
import os, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False
rcParams["figure.dpi"] = 200

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(BASE, "results"), os.path.join(BASE, "figures")
C1, C2, C3 = "#8a5a2b", "#c79b62", "#4a6b8a"


def read_csv(fn):
    with open(os.path.join(RES, fn), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


SHORT = {"闭卷生成（无检索）": "闭卷生成", "一跳贪心检索": "一跳贪心", "多跳穷举检索": "多跳穷举",
         "A*路径搜索（无校准）": "A*（无校准）", "A*+特征校准（本文）": "A*+校准\n（本文）",
         "MCTS+特征校准": "MCTS+校准", "消融：去启发式": "消融\n去启发",
         "消融：去答案类型约束": "消融\n去类型约束", "消融：去字号别名扩展": "消融\n去别名"}


def fig_main():
    rows = [r for r in read_csv("metrics.csv") if not r["method"].startswith("消融")]
    names = [SHORT.get(r["method"], r["method"]) for r in rows]
    acc = [float(r["acc"]) * 100 for r in rows]
    hall = [float(r["hallucination"]) * 100 for r in rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.bar(x - 0.2, acc, 0.4, label="可回答集准确率", color=C1)
    ax.bar(x + 0.2, hall, 0.4, label="幻觉率", color=C3)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.4)
    ax.set_ylabel("百分比 / %")
    ax.set_ylim(0, 112)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="lower left",
              bbox_to_anchor=(0, 1.0, 1, 0.12), mode="expand")
    ax.grid(axis="y", ls=":", alpha=.4)
    for i, (a, h) in enumerate(zip(acc, hall)):
        ax.text(i - .2, a + 1.5, f"{a:.1f}", ha="center", fontsize=6.6)
        ax.text(i + .2, h + 1.5, f"{h:.1f}", ha="center", fontsize=6.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_main.png"))
    plt.close(fig)


def fig_reliability():
    rows = read_csv("reliability.csv")
    conf = [float(r["conf"]) for r in rows]
    acc = [float(r["acc"]) for r in rows]
    n = [int(r["n"]) for r in rows]
    # 逐样本置信度分布
    preds = []
    with open(os.path.join(RES, "predictions_ours.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            preds.append((float(d.get("conf", 0.0)), d["pred"] == d["gold"]))
    ok = [c for c, k in preds if k]
    ng = [c for c, k in preds if not k]
    bins = np.linspace(0.3, 1.0, 15)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    a = axes[0]
    a.hist(ok, bins=bins, color=C1, alpha=.85, label=f"回答正确（n={len(ok)}）")
    a.hist(ng, bins=bins, color=C3, alpha=.85, label=f"回答错误（n={len(ng)}）")
    a.set_yscale("log")
    a.set_xlabel("校准置信度")
    a.set_ylabel("样本数（对数）")
    a.legend(fontsize=7.5, frameon=False, loc="upper left")
    a.grid(axis="y", ls=":", alpha=.4)
    a.set_title("(a) 置信度分布", fontsize=9)
    b = axes[1]
    b.plot([0, 1], [0, 1], ls="--", color="#b03a2e", lw=1, label="理想校准")
    b.plot(conf, acc, "o-", color=C1, lw=1.6, ms=6, label="实测（分箱）")
    # 分箱样本数较多，逐点标注会互相压盖，故省略
    b.set_xlabel("预测置信度")
    b.set_ylabel("实际正确率")
    b.set_xlim(0, 1.05)
    b.set_ylim(0, 1.20)
    b.legend(fontsize=7.5, frameon=False, loc="lower right")
    b.grid(ls=":", alpha=.4)
    b.set_title("(b) 可靠性曲线", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_reliability.png"))
    plt.close(fig)


def fig_risk():
    rows = read_csv("risk_coverage.csv")
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for name, color, marker in (("原始搜索分数", C3, "s"), ("校准置信度（本文）", C1, "o")):
        pts = [(float(r["coverage"]), float(r["risk"])) for r in rows if r["method"] == name]
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, ms=4, color=color, label=name)
    ax.set_xlabel("覆盖率")
    ax.set_ylabel("风险（错误率）")
    ax.set_ylim(0, 0.10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(ls=":", alpha=.4)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_risk.png"))
    plt.close(fig)


def fig_scale():
    rows = read_csv("expand_study.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for name, color, marker in (("A*", C1, "o"), ("MCTS", C2, "^"), ("穷举", C3, "s")):
        pts = [(int(r["edges"]), float(r["avg_expanded"])) for r in rows if r["method"] == name]
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, ms=4, color=color, label=name)
    ax.set_xlabel("图谱边数")
    ax.set_ylabel("平均扩展状态数")
    ax.set_yscale("log")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(ls=":", alpha=.4)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_scale.png"))
    plt.close(fig)


def fig_noise():
    rows = read_csv("noise_study.csv")
    r = [float(x["noise_ratio"]) * 100 for x in rows]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.plot(r, [float(x["hall_raw"]) * 100 for x in rows], "o-", color=C3, label="幻觉率（原始分数）")
    ax.plot(r, [float(x["hall_calib"]) * 100 for x in rows], "s-", color=C1, label="幻觉率（特征校准）")
    ax.plot(r, [float(x["refusal_calib"]) * 100 for x in rows], "^--", color=C2, label="拒答率（不可回答集）")
    ax.set_xlabel("注入噪声边比例 / %")
    ax.set_ylabel("百分比 / %")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(ls=":", alpha=.4)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_noise.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_main()
    fig_reliability()
    fig_risk()
    fig_scale()
    fig_noise()
    print("图已生成:", os.listdir(FIG))