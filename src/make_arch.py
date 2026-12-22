# -*- coding: utf-8 -*-
"""绘制系统总体架构示意图。"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
rcParams["axes.unicode_minus"] = False
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(BASE, "figures")
C1, C2 = "#8a5a2b", "#4a6b8a"

fig, ax = plt.subplots(figsize=(10, 4.3))
ax.set_xlim(0, 104)
ax.set_ylim(0, 44)
ax.axis("off")


def box(x, y, w, h, text, fc="#f8f6f1", ec=C1, fs=7.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.6)


def arrow(x1, y1, x2, y2, color=C1):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                 lw=1.0, color=color, shrinkA=1, shrinkB=1))


box(1, 25, 17, 10, "文言问句\n「李白所交者\n尝撰何文？」")
box(21, 25, 18, 10, "问句解析\n① 头实体链接\n② 关系触发+语义匹配\n③ 答案类型推断")
box(42, 25, 18, 10, "图谱路径搜索\nA* 启发式 / UCT-MCTS\n代价=相似度+边权+先验")
box(63, 25, 17, 10, "候选级特征校准\n9 维路径特征\n→ 逻辑回归置信度")
box(83, 25, 19, 10, "证据约束生成\n沿路径拼接史料句\n置信度<τ 则拒答")

box(42, 4, 18, 10, "文言知识图谱\n175 实体 / 191 三元组\n（含抽取噪声边）", fc="#f3efe7")
box(63, 4, 17, 10, "校准器与阈值 τ\n开发集训练\n贝叶斯阈值 0.5", fc="#f3efe7")
box(83, 4, 19, 10, "Flask 前后端\n问答界面\n证据与特征可视化", fc="#f3efe7")

for x in (18, 39, 60, 80):
    arrow(x, 30, x + 2.6, 30)
arrow(51, 14.2, 51, 24.4, color=C2)
arrow(71.5, 14.2, 71.5, 24.4, color=C2)
arrow(92.5, 14.2, 92.5, 24.4, color=C2)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_arch.png"), dpi=220)
print("ok")