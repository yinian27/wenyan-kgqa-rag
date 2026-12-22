# -*- coding: utf-8 -*-
"""对比实验与消融：可回答集准确率、不可回答集拒答率、幻觉率、搜索代价与校准质量。"""
import json, os, csv
import numpy as np
from pipeline import Pipeline, ClosedBook, FEAT_NAMES

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")


def load(fn):
    return [json.loads(l) for l in open(os.path.join(DATA, fn), encoding="utf-8")]


def ece(confs, corrects, bins=10):
    confs, corrects = np.array(confs), np.array(corrects)
    if len(confs) == 0:
        return 0.0
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (confs > edges[i]) & (confs <= edges[i + 1])
        if m.sum() > 0:
            e += m.sum() / len(confs) * abs(corrects[m].mean() - confs[m].mean())
    return float(e)


def score(name, pos, neg, pp, pn, store, details):
    npos, nneg = len(pos), len(neg)
    ans_p = [x for x in pp if x["pred"] is not None]
    ans_n = [x for x in pn if x["pred"] is not None]
    acc = sum(x["pred"] == r["answer"] for x, r in zip(pp, pos)) / npos
    cov = len(ans_p) / npos
    refuse = 1 - len(ans_n) / nneg
    hall_items = [x for x in ans_p if x["pred"] != pos[pp.index(x)]["answer"]] if False else None
    wrong = sum(1 for x, r in zip(pp, pos) if x["pred"] is not None and x["pred"] != r["answer"])
    hall = (wrong + len(ans_n)) / max(1, len(ans_p) + len(ans_n))
    confs = [x["conf"] for x in pp] + [x["conf"] for x in pn]
    corr = [1 if (x["pred"] is not None and x["pred"] == r["answer"]) else
            1 if (r["answer"] is None and x["pred"] is None) else 0 for x, r in zip(pp, pos)] + \
           [1 if r["answer"] is None and x["pred"] is None else 0 for x, r in zip(pn, neg)]
    store.append(dict(method=name, acc=round(acc, 4), coverage=round(cov, 4),
                      refusal=round(refuse, 4), hallucination=round(hall, 4),
                      avg_expanded=round(float(np.mean([x["expanded"] for x in pp + pn])), 2),
                      avg_ms=round(float(np.mean([x["cost_ms"] for x in pp + pn])), 3),
                      ece=round(ece(confs, corr), 4),
                      brier=round(float(np.mean([(c - k) ** 2 for c, k in zip(confs, corr)])), 4)))
    details[name] = (confs, np.array(corr))


def main():
    os.makedirs(RES, exist_ok=True)
    dev, test = load("qa_dev.jsonl"), load("qa_test.jsonl")
    ndev, ntest = load("qa_neg_dev.jsonl"), load("qa_neg_test.jsonl")
    print(f"可回答 test={len(test)}  不可回答 test={len(ntest)}")

    pipe = Pipeline()
    tau_a = pipe.fit_calibration(dev, ndev, method="astar_calib")
    print("A*+校准 tau =", round(tau_a, 2), "权重:", pipe.weights())

    pipe_m = Pipeline()
    tau_m = pipe_m.fit_calibration(dev, ndev, method="mcts_calib")
    print("MCTS+校准 tau =", round(tau_m, 2))

    cb = ClosedBook(pipe.kg)
    cb.fit(dev)

    runs = {
        "闭卷生成（无检索）": lambda r: cb.answer(r["q"]),
        "一跳贪心检索": lambda r: pipe.answer(r["q"], method="greedy1"),
        "多跳穷举检索": lambda r: pipe.answer(r["q"], method="brute"),
        "A*路径搜索（无校准）": lambda r: pipe.answer(r["q"], method="astar"),
        "A*+特征校准（本文）": lambda r: pipe.answer(r["q"], method="astar_calib"),
        "MCTS+特征校准": lambda r: pipe_m.answer(r["q"], method="mcts_calib"),
        "消融：去启发式": lambda r: pipe.answer(r["q"], method="astar_calib", use_h=False),
        "消融：去答案类型约束": lambda r: pipe.answer(r["q"], method="astar_calib", check_type=False),
        "消融：去字号别名扩展": lambda r: pipe.answer(r["q"], method="astar_calib", alias=False),
    }

    summary, details, all_preds = [], {}, {}
    for name, fn in runs.items():
        pp = [fn(r) for r in test]
        pn = [fn(r) for r in ntest]
        score(name, test, ntest, pp, pn, summary, details)
        all_preds[name] = (pp, pn)
        s = summary[-1]
        print(f"{name}: acc={s['acc']} cov={s['coverage']} refuse={s['refusal']} "
              f"hall={s['hallucination']} exp={s['avg_expanded']} ms={s['avg_ms']} ece={s['ece']}")

    # 校准阈值的工作点扫描（部署时可调的"风险阀"）
    ops = []
    for tau in np.arange(0.30, 1.0, 0.05):
        pp, pn = all_preds["A*+特征校准（本文）"]
        keep = [x for x in pp if x["conf"] >= tau]
        keepn = [x for x in pn if x["conf"] >= tau]
        acc = sum(x["pred"] == r["answer"] for x, r in zip(keep, [t for t, x in zip(test, pp) if x["conf"] >= tau])) if keep else 0
        ops.append(dict(tau=round(float(tau), 2), coverage=round(len(keep) / len(pp), 3),
                        acc=round(acc / max(1, len(keep)), 3),
                        neg_refusal=round(1 - len(keepn) / len(pn), 3),
                        hallucination=round((len(keep) - acc + len(keepn)) / max(1, len(keep) + len(keepn)), 4)))
    with open(os.path.join(RES, "operating_points.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["tau", "coverage", "acc", "neg_refusal", "hallucination"])
        w.writeheader()
        for o in ops:
            w.writerow(o)

    with open(os.path.join(RES, "metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        for s in summary:
            w.writerow(s)

    # 分跳数准确率
    by_hop = {}
    for name in ("一跳贪心检索", "多跳穷举检索", "A*+特征校准（本文）"):
        pp = all_preds[name][0]
        for hop in (1, 2, 3):
            idx = [i for i, r in enumerate(test) if len(r["chain"]) == hop]
            if not idx:
                continue
            by_hop.setdefault(name, {})[hop] = round(
                sum(pp[i]["pred"] == test[i]["answer"] for i in idx) / len(idx), 4)
    with open(os.path.join(RES, "by_hop.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["method", "hop1", "hop2", "hop3"])
        for k, v in by_hop.items():
            w.writerow([k, v.get(1, ""), v.get(2, ""), v.get(3, "")])
    print("分跳数:", by_hop)

    # 可靠性曲线（本文）
    p = all_preds["A*+特征校准（本文）"][0]
    confs = np.array([x["conf"] for x in p])
    corr = np.array([x["pred"] == r["answer"] for x, r in zip(p, test)])
    curve = []
    for lo in np.arange(0, 1.0, 0.1):
        m = (confs >= lo) & (confs < lo + 0.1)
        if m.sum():
            curve.append(dict(bin=f"{lo:.1f}-{lo+0.1:.1f}", n=int(m.sum()),
                              conf=round(float(confs[m].mean()), 3), acc=round(float(corr[m].mean()), 3)))
    with open(os.path.join(RES, "reliability.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["bin", "n", "conf", "acc"])
        w.writeheader()
        for c in curve:
            w.writerow(c)
    print("可靠性曲线:", curve)

    # 风险—覆盖率（合并可回答/不可回答，统一"闭合集"口径）
    rc, aurc = [], {}
    for label, key in (("原始搜索分数", "A*路径搜索（无校准）"), ("校准置信度（本文）", "A*+特征校准（本文）")):
        pp, pn = all_preds[key]
        items = [(x["conf"], 1 if (x["pred"] is not None and x["pred"] == r["answer"]) else 0)
                 for x, r in zip(pp, test)]
        items += [(x["conf"], 0) for x in pn]
        items.sort(key=lambda t: -t[0])
        risks, covs = [], []
        for k in range(1, len(items) + 1):
            covs.append(k / len(items))
            risks.append(1 - np.mean([c for _, c in items[:k]]))
        aurc[label] = round(float(np.trapezoid(risks, covs)), 4)
        for frac in (0.5, 0.7, 0.9, 1.0):
            k = max(1, int(len(items) * frac))
            rc.append(dict(method=label, coverage=round(frac, 2), risk=round(float(risks[k - 1]), 4)))
    with open(os.path.join(RES, "risk_coverage.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["method", "coverage", "risk"])
        w.writeheader()
        for row in rc:
            w.writerow(row)
    with open(os.path.join(RES, "aurc.json"), "w", encoding="utf-8") as f:
        json.dump(aurc, f, ensure_ascii=False, indent=1)
    print("AURC(越低越好):", aurc)

    p = all_preds["A*+特征校准（本文）"][0]
    with open(os.path.join(RES, "predictions_ours.jsonl"), "w", encoding="utf-8") as f:
        for r, x in zip(test, p):
            f.write(json.dumps(dict(q=r["q"], gold=r["answer"], pred=x["pred"], conf=x["conf"],
                                    text=x["text"], path=r["chain"]), ensure_ascii=False) + "\n")
    errs = [(r["q"], r["answer"], x["pred"]) for r, x in zip(test, p) if x["pred"] != r["answer"]]
    print("可回答集错误数:", len(errs))
    for e in errs[:6]:
        print("  ", e)
    print("结果已写入 results/")


if __name__ == "__main__":
    main()