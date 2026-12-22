# -*- coding: utf-8 -*-
"""补充实验：① 图谱噪声强度的影响；② 搜索代价随图谱分支度的可扩展性。"""
import json, os, csv, random
import numpy as np
from kg import KG
from pipeline import Pipeline
from build_kg import inject_noise, TAIL_TYPE_MAP

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
RES = os.path.join(BASE, "results")


def load(fn):
    return [json.loads(l) for l in open(os.path.join(DATA, fn), encoding="utf-8")]


CLEAN = [json.loads(l) for l in open(os.path.join(DATA, "triples.jsonl"), encoding="utf-8")]
CLEAN = [(t["h"], t["r"], t["t"], t["src"], t["w"]) for t in CLEAN]


def metric(pp, pn, pos, neg):
    acc = sum(x["pred"] == r["answer"] for x, r in zip(pp, pos)) / len(pos)
    ans_p = [x for x in pp if x["pred"] is not None]
    ans_n = [x for x in pn if x["pred"] is not None]
    wrong = sum(1 for x, r in zip(pp, pos) if x["pred"] is not None and x["pred"] != r["answer"])
    hall = (wrong + len(ans_n)) / max(1, len(ans_p) + len(ans_n))
    return round(acc, 4), round(1 - len(ans_n) / len(neg), 4), round(hall, 4)


def noise_study():
    dev, test = load("qa_dev.jsonl"), load("qa_test.jsonl")
    ndev, ntest = load("qa_neg_dev.jsonl"), load("qa_neg_test.jsonl")
    rows = []
    for ratio in (0.0, 0.05, 0.10, 0.20, 0.30):
        triples = CLEAN if ratio == 0 else inject_noise(CLEAN, json.load(
            open(os.path.join(DATA, "entities.json"), encoding="utf-8")), ratio=ratio)
        kg = KG([{"h": h, "r": r, "t": t, "src": s, "w": w} for h, r, t, s, w in triples])
        p = Pipeline(kg)
        p.fit_calibration(dev, ndev)
        pp = [p.answer(r["q"], method="astar") for r in test]
        pn = [p.answer(r["q"], method="astar") for r in ntest]
        a1, r1, h1 = metric(pp, pn, test, ntest)
        pp2 = [p.answer(r["q"], method="astar_calib") for r in test]
        pn2 = [p.answer(r["q"], method="astar_calib") for r in ntest]
        a2, r2, h2 = metric(pp2, pn2, test, ntest)
        rows.append(dict(noise_ratio=ratio, edges=len(triples),
                         acc_raw=a1, hall_raw=h1, acc_calib=a2, refusal_calib=r2, hall_calib=h2))
        print(rows[-1])
    with open(os.path.join(RES, "noise_study.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def expand_study(sample=120):
    """在固定图谱上为每个 (实体,关系) 增加 b 条同关系竞争者，观察搜索代价增长。"""
    dev, test = load("qa_dev.jsonl"), load("qa_test.jsonl")[:sample]
    ndev = load("qa_neg_dev.jsonl")
    ents = json.load(open(os.path.join(DATA, "entities.json"), encoding="utf-8"))
    by_type = {}
    for n, e in ents.items():
        by_type.setdefault(e["type"], []).append(n)
    rows = []
    for b in (0, 2, 5, 10, 20):
        rng = random.Random(11)
        triples = list(CLEAN)
        if b:
            extra = []
            for h, r, t, s, w in CLEAN:
                if ents[h]["type"] not in ("人物", "政权"):
                    continue
                for _ in range(b):
                    t2 = rng.choice(by_type[TAIL_TYPE_MAP[r]])
                    extra.append((h, r, t2, "（干扰）", 0.3))
            triples += extra
        kg = KG([{"h": h, "r": r, "t": t, "src": s, "w": w} for h, r, t, s, w in triples])
        p = Pipeline(kg)
        p.fit_calibration(dev, ndev)
        for name, method, kw in (("A*", "astar", {}), ("MCTS", "mcts_calib", {}),
                                 ("两者-无启发", "astar", {"use_h": False})):
            if name == "两者-无启发":
                continue
            out = [p.answer(r["q"], method=method, **kw) for r in test]
            acc = sum(x["pred"] == r["answer"] for x, r in zip(out, test)) / len(test)
            rows.append(dict(branch=b, edges=len(triples), method=name,
                             acc=round(acc, 4),
                             avg_expanded=round(float(np.mean([x["expanded"] for x in out])), 2),
                             avg_ms=round(float(np.mean([x["cost_ms"] for x in out])), 3)))
        # 穷举基线（图变大后开销显著）
        out = [p.answer(r["q"], method="brute") for r in test]
        acc = sum(x["pred"] == r["answer"] for x, r in zip(out, test)) / len(test)
        rows.append(dict(branch=b, edges=len(triples), method="穷举",
                         acc=round(acc, 4),
                         avg_expanded=round(float(np.mean([x["expanded"] for x in out])), 2),
                         avg_ms=round(float(np.mean([x["cost_ms"] for x in out])), 3)))
        print("b=", b, "edges=", len(triples), rows[-3:])
    with open(os.path.join(RES, "expand_study.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


if __name__ == "__main__":
    noise_study()
    expand_study()