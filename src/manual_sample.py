# -*- coding: utf-8 -*-
"""抽样导出人工评估材料：随机抽取 60 条（可回答 40 + 不可回答 20）。"""
import json, os, random
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results")
DATA = os.path.join(BASE, "data")

rows = [json.loads(l) for l in open(os.path.join(RES, "predictions_ours.jsonl"), encoding="utf-8")]
neg = [json.loads(l) for l in open(os.path.join(DATA, "qa_neg_test.jsonl"), encoding="utf-8")]
random.seed(3)
samp = random.sample(rows, 40)
with open(os.path.join(RES, "manual_eval_sample.txt"), "w", encoding="utf-8") as f:
    for i, r in enumerate(samp, 1):
        f.write(f"{i}. 问：{r['q']}\n   答：{r['pred']}（置信度 {r['conf']}）\n   标准答案：{r['gold']}\n")
print(open(os.path.join(RES, "manual_eval_sample.txt"), encoding="utf-8").read())
print("neg sample:", [n["q"] for n in neg[:10]])