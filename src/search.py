# -*- coding: utf-8 -*-
"""图谱路径搜索：A*（启发式最佳优先）与 UCT-MCTS，另含穷举与贪心基线。"""
import math, itertools, random
from collections import Counter

EPS = 1e-3
STEP_PENALTY = 0.05


class Searcher:
    def __init__(self, kg):
        self.kg = kg

    # ------------------------------------------------------------ 公共打分
    def edge_cost(self, sim, edge):
        """边代价 = -log 语义相似度 + 先验惩罚（低置信度边、高度节点边）"""
        prior = 0.5 * math.log(self.kg.degree(edge["h"]))
        w = edge.get("w", 1.0)
        return -math.log(max(sim, EPS)) - math.log(max(w, 0.05)) + STEP_PENALTY + 0.08 * prior

    def h_unit(self, clause, unused):
        if not unused:
            return 0.0
        return min(self.edge_cost(self.kg.rel_sim(clause, r), {"h": "x"}) for r in unused) * 0.9

    def goal_ok(self, node, ttype, check_type=True):
        if not check_type or ttype is None:
            return True
        return self.kg.type_of(node) == ttype

    # ------------------------------------------------------------ A*
    def astar(self, clause, head, rels, ttype, use_h=True, check_type=True, topk=1):
        K = len(rels)
        if head is None or K == 0:
            return [], 0
        # 状态: (node, 已用关系计数, 路径)
        start = (head, (), ())
        frontier = [(0.0, 0, 0.0, start)]
        tie = 0
        expanded = 0
        goals = []
        while frontier:
            frontier.sort(key=lambda x: (x[0], x[1]))
            f, _, g, (node, used, path) = frontier.pop(0)
            expanded += 1
            if len(used) == K:
                if self.goal_ok(node, ttype, check_type):
                    goals.append((g, path))
                    if len(goals) >= topk:
                        break
                continue
            unused = list((Counter(rels) - Counter(used)).elements())
            for r in unused:
                for e in self.kg.edges(node, r):
                    sim = self.kg.rel_sim(clause, r)
                    c = self.edge_cost(sim, e)
                    ng = g + c
                    nu = tuple(sorted(used + (r,)))
                    rem = list((Counter(rels) - Counter(nu)).elements())
                    h = self.h_unit(clause, rem) * len(rem) if use_h else 0.0
                    tie += 1
                    frontier.append((ng + h, tie, ng, (e["t"], nu, path + (e,))))
        return goals, expanded

    # ------------------------------------------------------------ MCTS
    def mcts(self, clause, head, rels, ttype, iters=150, c=1.2, seed=7):
        if head is None or not rels:
            return [], 0
        K = len(rels)
        rng = random.Random(seed)

        class Node:
            __slots__ = ("node", "used", "path", "parent", "children", "N", "W", "done")

            def __init__(self, node, used, path, parent=None):
                self.node, self.used, self.path, self.parent = node, used, path, parent
                self.children, self.N, self.W, self.done = [], 0, 0.0, False

        def reward(path):
            if not path:
                return 0.0
            s = sum(self.kg.rel_sim(clause, e["r"]) for e in path) / len(path)
            return s * (1.0 if self.goal_ok(path[-1]["t"], ttype) else 0.15)

        root = Node(head, (), ())
        expanded = 0
        for _ in range(iters):
            # 1) 选择
            nd, trail = root, [root]
            while nd.children and not nd.done:
                best, bu = None, -1e9
                for ch in nd.children:
                    u = 1e9 if ch.N == 0 else ch.W / ch.N + c * math.sqrt(math.log(max(1, nd.N)) / ch.N)
                    if u > bu:
                        best, bu = ch, u
                nd = best
                trail.append(nd)
            # 2) 扩展
            rem = list((Counter(rels) - Counter(nd.used)).elements())
            if rem:
                for r in rem:
                    for e in self.kg.edges(nd.node, r):
                        expanded += 1
                        nd.children.append(Node(e["t"], tuple(sorted(nd.used + (r,))), nd.path + (e,), nd))
                if not nd.children:
                    nd.done = True
            else:
                nd.done = True
            # 3) 滚动模拟（贪心补全剩余关系）
            sim_path = list(nd.path)
            cur, used2 = nd.node, list(nd.used)
            rem = list((Counter(rels) - Counter(used2)).elements())
            while rem:
                r = max(rem, key=lambda x: self.kg.rel_sim(clause, x))
                cand = self.kg.edges(cur, r)
                if not cand:
                    break
                e = max(cand, key=lambda x: self.kg.rel_sim(clause, x["r"]) / max(1, self.kg.degree(x["h"])))
                sim_path.append(e)
                cur = e["t"]
                rem.remove(r)
            R = reward(sim_path)
            # 4) 回传
            for n in trail:
                n.N += 1
                n.W += R
        # 汇总全部终局候选
        cands = []

        def collect(nd):
            if len(nd.used) == K:
                cands.append((reward(nd.path), nd.path))
                return
            for ch in nd.children:
                collect(ch)

        collect(root)
        cands.sort(key=lambda x: -x[0])
        goals = [(sum(self.edge_cost(self.kg.rel_sim(clause, e["r"]), e) for e in p), p)
                 for _, p in cands[:5]]
        return goals, expanded

    # ------------------------------------------------------------ 贪心一跳基线
    def greedy1(self, clause, head, rels, ttype):
        if head is None or not rels:
            return [], 0
        r = rels[0]
        es = self.kg.edges(head, r)
        expanded = max(1, len(es))
        if not es:
            return [], expanded
        e = max(es, key=lambda x: self.kg.rel_sim(clause, x["r"]) / max(1, self.kg.degree(x["h"])))
        return [(0.0, (e,))], expanded

    # ------------------------------------------------------------ 穷举 2 跳基线
    def brute(self, clause, head, rels, ttype, check_type=True):
        if head is None or not rels:
            return [], 0
        K = len(rels)
        paths, expanded = [], 0

        def dfs(node, used, path):
            nonlocal expanded
            if len(used) == K:
                if self.goal_ok(node, ttype, check_type):
                    cost = sum(self.edge_cost(self.kg.rel_sim(clause, e["r"]), e) for e in path)
                    paths.append((cost, tuple(path)))
                return
            rem = list((Counter(rels) - Counter(used)).elements())
            for r in rem:
                for e in self.kg.edges(node, r):
                    expanded += 1
                    dfs(e["t"], used + [r], path + [e])

        dfs(head, [], [])
        paths.sort(key=lambda x: x[0])
        return paths[:5], expanded
