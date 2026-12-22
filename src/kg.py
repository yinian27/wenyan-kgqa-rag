# -*- coding: utf-8 -*-
"""知识图谱加载、实体链接与关系语义相似度计算。"""
import json, os, math
from collections import Counter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")

TAIL_TYPE = {"师承": "人物", "友": "人物", "仕于": "政权", "任": "官职",
             "著": "著作", "籍贯": "地点", "都于": "地点", "代": "政权"}


def _bigrams(s):
    s = "".join(s.split())
    if len(s) < 2:
        return Counter([s]) if s else Counter()
    return Counter(s[i:i + 2] for i in range(len(s) - 1))


class KG:
    def __init__(self, triples=None):
        self.ent = json.load(open(os.path.join(DATA, "entities.json"), encoding="utf-8"))
        self.rel = json.load(open(os.path.join(DATA, "relations.json"), encoding="utf-8"))
        if triples is None:
            fn = os.environ.get("KG_TRIPLES", "triples_noisy.jsonl")
            triples = [json.loads(l) for l in open(os.path.join(DATA, fn), encoding="utf-8")]
        self.triples = triples
        self.out, self.inn = {}, {}
        for tr in self.triples:
            self.out.setdefault(tr["h"], []).append(tr)
            self.inn.setdefault(tr["t"], []).append(tr)
        # 实体别名索引：别名 -> 规范名（长词优先）
        self.alias = {}
        for name, e in self.ent.items():
            self.alias[name] = name
            for a in e["aliases"]:
                self.alias.setdefault(a, name)
        self.alias_keys = sorted(self.alias, key=len, reverse=True)
        self._cache = {}

    # ------------------------------------------------ 实体链接
    def link(self, question):
        """最长匹配 + 覆盖率打分，返回 (规范名, 链接置信度)。"""
        hits, i, n = [], 0, len(question)
        while i < n:
            for k in self.alias_keys:
                if question.startswith(k, i):
                    hits.append((i, k, self.alias[k]))
                    i += len(k)
                    break
            else:
                i += 1
        if not hits:
            return None, 0.0
        # 优先取出现在问句前部的、非"著作/官职"类实体作为头实体
        cands = [(pos, name) for pos, _, name in hits
                 if self.ent.get(name, {}).get("type") in ("人物", "政权")]
        if not cands:
            cands = [(pos, name) for pos, _, name in hits]
        pos, name = min(cands, key=lambda x: x[0])
        covered = sum(len(k) for _, k, _ in hits) / max(1, n)
        return name, round(min(1.0, 0.55 + 0.45 * covered), 3)

    # ------------------------------------------------ 问句解析
    def parse(self, question):
        head, link_conf = self.link(question)
        # 目标答案类型
        if any(w in question for w in ("谁", "何人", "孰")):
            ttype = "人物"
        elif any(w in question for w in ("何地", "何处", "何在", "安在")):
            ttype = "地点"
        elif any(w in question for w in ("何书", "何篇", "何文")):
            ttype = "著作"
        elif any(w in question for w in ("何朝", "何国", "何代")):
            ttype = "政权"
        elif any(w in question for w in ("何官", "何职")):
            ttype = "官职"
        else:
            ttype = None
        # 关系触发词（保留出现顺序，去重）
        rels = []
        for r, info in self.rel.items():
            for t in info["trig"]:
                if t in question:
                    if r not in rels:
                        rels.append(r)
                    break
        # "代X者何朝" 与 "X为哪一朝所代" 的语义顺序修正
        rels = rels[:3] if len(rels) > 3 else rels
        return dict(head=head, link_conf=link_conf, ttype=ttype, rels=rels)

    # ------------------------------------------------ 关系相似度
    def rel_sim(self, clause, r):
        """问句片段与关系释义的字二元组 TF-IDF 余弦相似度 + 触发词命中奖励。"""
        key = (clause, r)
        if key in self._cache:
            return self._cache[key]
        a = _bigrams(clause)
        b = _bigrams(r + " " + self.rel[r]["gloss"])
        inter = sum((a & b).values())
        denom = math.sqrt(sum(a.values()) * sum(b.values())) or 1.0
        s = 0.6 * inter / denom
        if any(t in clause for t in self.rel[r]["trig"]):
            s += 0.55
        for t in self.rel[r]["trig"]:
            if t in clause:
                s += 0.15 * min(2, len(t) / 2)
                break
        s = min(1.0, s)
        self._cache[key] = s
        return s

    # ------------------------------------------------ 图访问
    def edges(self, node, r=None):
        es = self.out.get(node, [])
        return [e for e in es if r is None or e["r"] == r] if r else es

    def type_of(self, node):
        return self.ent.get(node, {}).get("type")

    def degree(self, node):
        return max(1, len(self.out.get(node, [])) + len(self.inn.get(node, [])))