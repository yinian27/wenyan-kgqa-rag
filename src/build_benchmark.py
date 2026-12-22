# -*- coding: utf-8 -*-
"""由知识图谱自动生成文言问答基准（含别名扰动与语序变体）。

输出:
    data/qa_dev.jsonl    开发集（用于特征校准与阈值选择）
    data/qa_test.jsonl   测试集（用于最终对比实验）
每条: {"id", "q", "head", "chain":[[r,t],...], "answer", "type", "src"}
"""
import json, os, random

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")

random.seed(20260110)

ENT = json.load(open(os.path.join(DATA, "entities.json"), encoding="utf-8"))
TRIPLES = [json.loads(l) for l in open(os.path.join(DATA, "triples.jsonl"), encoding="utf-8")]

# 出边索引
OUT = {}
IN = {}
for tr in TRIPLES:
    OUT.setdefault(tr["h"], []).append(tr)
    IN.setdefault(tr["t"], []).append(tr)

TAIL_TYPE = {"师承": "人物", "友": "人物", "仕于": "政权", "任": "官职",
             "著": "著作", "籍贯": "地点", "都于": "地点", "代": "政权"}

T1 = {
    "师承": ["{A}之师为谁？", "问{A}受业于何人？", "{A}学于何人？", "{A}尝师事谁氏？"],
    "友":   ["{A}之友为谁？", "{A}与何人友善？", "{A}所交何人？", "{A}与谁相善？"],
    "仕于": ["{A}仕于何朝？", "{A}尝效力于何国？", "{A}尝佐何国？", "{A}所臣者何朝？"],
    "任":   ["{A}尝居何官？", "{A}所任何职？", "{A}所拜何职？", "{A}居位何官？"],
    "著":   ["{A}所著何书？", "{A}尝撰何书？", "{A}尝撰何文？", "{A}所述何书？"],
    "籍贯": ["{A}籍于何地？", "{A}之乡里何在？", "{A}何许人也？", "{A}之邑里安在？"],
    "都于": ["{A}都于何地？", "{A}定都何处？", "{A}之都城安在？", "{A}之京邑何处？"],
    "代":   ["代{A}者何朝？", "{A}为哪一朝所代？", "承{A}者何朝？", "{A}既亡，何朝承之？"],
}
T2 = {
    ("师承", "仕于"): ["{A}之师尝仕于何朝？", "问{A}之师所事何国？", "{A}之师所佐何国？"],
    ("友", "著"):     ["{A}之友所著何书？", "{A}之友尝撰何书？", "{A}所交者尝撰何文？"],
    ("师承", "著"):   ["{A}之师所著何书？", "{A}之师尝撰何书？", "{A}之师所述何书？"],
    ("友", "籍贯"):   ["{A}之友籍于何地？", "{A}之友之乡里何在？", "{A}所交者何许人也？"],
    ("友", "仕于"):   ["{A}之友仕于何朝？", "{A}所交者所臣何朝？"],
    ("仕于", "都于"): ["{A}所仕之朝都于何地？", "{A}所事之国定都何处？", "{A}所佐之国，其都城安在？"],
    ("师承", "籍贯"): ["{A}之师籍于何地？", "{A}之师何许人也？"],
}
T3 = {
    ("师承", "仕于", "都于"): ["{A}之师所仕之朝都于何地？", "{A}之师所佐之国，其京邑何处？"],
}
PREFACE = ["按前史旧记，", "观夫载籍，", "考之故书，", "尝闻长老言，", "史传所录，"]


def alias_of(name):
    al = ENT[name]["aliases"]
    return random.choice(al) if al and random.random() < 0.35 else name


def walk(head, chain_len, rel_pat):
    """按关系模板在图上走出一条路径。"""
    nodes = [(head, [])]
    for r in rel_pat:
        nxt = []
        for node, path in nodes:
            for tr in OUT.get(node, []):
                if tr["r"] == r:
                    nxt.append((tr["t"], path + [[r, tr["t"], tr["src"]]]))
        nodes = nxt
    return nodes


def gen_neg(n_dev=60, n_test=100):
    """构造"图谱中无支撑答案"的问句（不可回答集），用于检验拒答/幻觉抑制。

    两类：① 头实体缺少该关系边；② 第一跳存在但第二跳缺失。
    """
    neg = []
    persons = [n for n in ENT if ENT[n]["type"] in ("人物", "政权")]
    rels_1 = ["师承", "友", "仕于", "任", "著", "籍贯", "都于", "代"]
    for h in persons:
        have = {e["r"] for e in OUT.get(h, [])}
        for r in rels_1:
            if r not in have:
                neg.append(dict(q=T1[r][0].format(A=h), head=h, chain=[[r, None]],
                                answer=None, type=TAIL_TYPE[r], src=""))
    # 二跳缺口：第一跳存在、第二跳缺失
    for h in persons:
        for e in OUT.get(h, []):
            have2 = {x["r"] for x in OUT.get(e["t"], [])}
            for r2 in ("著", "籍贯", "仕于", "都于"):
                if r2 not in have2 and (e["r"], r2) in T2:
                    neg.append(dict(q=T2[(e["r"], r2)][0].format(A=h), head=h,
                                    chain=[[e["r"], e["t"]], [r2, None]],
                                    answer=None, type=TAIL_TYPE[r2], src=""))
    random.shuffle(neg)
    seen, uniq = set(), []
    for it in neg:
        if it["q"] in seen:
            continue
        seen.add(it["q"])
        uniq.append(it)
    return uniq[:n_dev], uniq[n_dev:n_dev + n_test]


def gen():
    items = []
    qid = 0
    # ---- 一跳
    for tr in TRIPLES:
        h, r, t = tr["h"], tr["r"], tr["t"]
        for tpl in random.sample(T1[r], min(2, len(T1[r]))):
            head = alias_of(h)
            q = tpl.format(A=head)
            items.append(dict(q=q, head=h, chain=[[r, t]], answer=t, type=TAIL_TYPE[r], src=tr["src"]))
    # ---- 二跳
    for pat, tpls in T2.items():
        for h in ENT:
            if ENT[h]["type"] != "人物":
                continue
            for t, path in walk(h, 2, pat):
                if ENT.get(t, {}).get("type") != TAIL_TYPE[pat[-1]]:
                    continue
                for tpl in random.sample(tpls, min(2, len(tpls))):
                    items.append(dict(q=tpl.format(A=alias_of(h)), head=h,
                                      chain=[[p[0], p[1]] for p in path], answer=t,
                                      type=TAIL_TYPE[pat[-1]], src=path[-1][2]))
    # ---- 三跳
    for pat, tpls in T3.items():
        for h in ENT:
            if ENT[h]["type"] != "人物":
                continue
            for t, path in walk(h, 3, pat):
                for tpl in tpls:
                    items.append(dict(q=tpl.format(A=alias_of(h)), head=h,
                                      chain=[[p[0], p[1]] for p in path], answer=t,
                                      type=TAIL_TYPE[pat[-1]], src=path[-1][2]))

    # ---- 加文言前言噪声（模拟真实文言篇章中的冗余上下文）
    for it in items:
        if random.random() < 0.25:
            it["q"] = random.choice(PREFACE) + it["q"]

    # ---- 去重后按问句划分
    seen, uniq = set(), []
    for it in items:
        key = (it["q"], it["answer"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(it)
    random.shuffle(uniq)
    for i, it in enumerate(uniq):
        it["id"] = i
    n_dev = 100
    dev, test = uniq[:n_dev], uniq[n_dev:]
    for fn, rows in (("qa_dev.jsonl", dev), ("qa_test.jsonl", test)):
        with open(os.path.join(DATA, fn), "w", encoding="utf-8") as f:
            for it in rows:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    from collections import Counter
    nd, nt = gen_neg()
    for fn, rows in (("qa_neg_dev.jsonl", nd), ("qa_neg_test.jsonl", nt)):
        with open(os.path.join(DATA, fn), "w", encoding="utf-8") as f:
            for it in rows:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print("可回答集 dev/test:", len(dev), len(test), " 不可回答集 dev/test:", len(nd), len(nt))
    print("总问句:", len(uniq), "dev:", len(dev), "test:", len(test))
    print("跳数分布:", Counter(len(x["chain"]) for x in uniq))
    print("类型分布:", Counter(x["type"] for x in test))
    print("示例:", uniq[-1])


if __name__ == "__main__":
    gen()