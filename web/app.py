# -*- coding: utf-8 -*-
"""文言检索增强推理系统 —— Flask 前端/后端。

启动: python web/app.py   然后浏览器访问 http://127.0.0.1:5000
"""
import os, sys, json, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from flask import Flask, request, jsonify, render_template
from pipeline import Pipeline

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = Flask(__name__)

print("正在加载知识图谱与校准器 ...")
PIPE = Pipeline()
DEV = [json.loads(l) for l in open(os.path.join(BASE, "data", "qa_dev.jsonl"), encoding="utf-8")]
NDEV = [json.loads(l) for l in open(os.path.join(BASE, "data", "qa_neg_dev.jsonl"), encoding="utf-8")]
PIPE.fit_calibration(DEV, NDEV)
print("就绪，校准阈值 τ =", round(PIPE.tau, 2))

EXAMPLES = [
    "李白所交者尝撰何文？",
    "山谷之师所佐之国，其京邑何处？",
    "君实何许人也？",
    "建安以后，魏武尝居何官？",
    "曹雪芹之师为谁？",
]


@app.route("/")
def index():
    q = request.args.get("q", "")
    m = request.args.get("m", "astar_calib")          # 便于分享「指定问句 + 指定方法」的直达链接
    auto = request.args.get("auto", "1") != "0"        # auto=0 只回填问句、不自动推理（录屏/演示用）
    return render_template("index.html", examples=EXAMPLES, tau=PIPE.tau,
                           q=q, m=m, auto=auto)


@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True)
    q = (data.get("q") or "").strip()
    method = data.get("method", "astar_calib")
    if not q:
        return jsonify(dict(error="请输入问句"))
    out = PIPE.answer(q, method=method)
    return jsonify(dict(
        q=q,
        head=out["head"], rels=out["rels"],
        pred=out["pred"], conf=out["conf"], tau=PIPE.tau,
        text=out["text"], cite=out["cite"],
        path=[dict(p) for p in out["path"]],
        expanded=out["expanded"], n_cand=out["n_cand"],
        ms=out["cost_ms"],
        feats=dict(zip(["搜索奖励", "与最优奖励差", "均值关系相似", "答案类型匹配",
                        "路径跳数", "实体链接置信度", "候选排名", "候选总数", "边先验均值"], out["feats"]))
    ))


@app.route("/api/stats")
def stats():
    fn = os.path.join(BASE, "results", "metrics.csv")
    if not os.path.exists(fn):
        return jsonify([])
    with open(fn, encoding="utf-8-sig") as f:
        return jsonify(list(csv.DictReader(f)))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)