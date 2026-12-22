# -*- coding: utf-8 -*-
"""构建文言文知识图谱（低资源语言场景：古汉语问句 + 小型人工校订图谱）。

输出:
    data/entities.json   实体表（名称、类型、别名、释义）
    data/triples.jsonl   三元组（头实体、关系、尾实体、出处、边权）
    data/relations.json  关系表（中文名、文言触发词、释义）
"""
import json, os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")

# ---------------------------------------------------------------- 关系表
# gloss 用于计算"问句片段—关系"的语义相似度（字二元组 TF-IDF）
RELATIONS = {
    "师承": {"gloss": "师从 受业 门下 弟子 问学 受学 学于 师事 之师",
             "trig": ["之师", "师从", "受业", "门下", "学于", "师事", "问学"]},
    "友":   {"gloss": "交游 友善 为友 相知 友 所交 相善 结交 之友",
             "trig": ["之友", "交游", "友善", "所交", "相善"]},
    "仕于": {"gloss": "仕于 出仕 效力 事 为官于 佐 臣 归 所仕",
             "trig": ["仕于", "所仕", "出仕", "效力", "所佐", "所臣", "所事", "佐"]},
    "任":   {"gloss": "官职 拜 授 任 居官 职 位 官 所任",
             "trig": ["何官", "何职", "居何官", "所任", "所拜"]},
    "著":   {"gloss": "著 撰 作 书 篇 文集 述 所著",
             "trig": ["所著", "著", "何书", "何篇", "撰", "述"]},
    "籍贯": {"gloss": "籍贯 乡里 郡望 里籍 生地 何许人 邑里",
             "trig": ["籍于", "乡里", "郡望", "何许人", "邑里"]},
    "都于": {"gloss": "建都 都城 都于 定都 京城 京邑 都邑",
             "trig": ["都于", "建都", "定都", "都城", "京邑"]},
    "代":   {"gloss": "代 灭 更替 承继 亡 承 继之",
             "trig": ["代之者", "代", "灭", "承"]},
}

# ---------------------------------------------------------------- 政权与都城
REGIMES = {
    "周": "镐京", "秦": "咸阳", "汉": "长安", "隋": "大兴", "唐": "长安",
    "宋": "开封", "元": "大都", "明": "北京", "清": "北京",
    "鲁": "曲阜", "齐": "临淄", "楚": "郢", "赵": "邯郸", "韩": "新郑",
    "晋": "建康", "蜀汉": "成都",
}
SUCCEED = [("秦", "周"), ("汉", "秦"), ("唐", "隋"), ("元", "宋"), ("明", "元"), ("清", "明")]

# ---------------------------------------------------------------- 人物
# (姓名, 字/别称, 仕于, 官职, 籍贯, 师承, 友, 著作, 出处)
PERSONS = [
    ("孔子", "仲尼", "鲁", "司寇", "曲阜", "老子", None, "春秋", "史记·孔子世家"),
    ("老子", "李耳", "周", "守藏室之史", "苦县", None, None, "道德经", "史记·老子韩非列传"),
    ("孟子", "孟轲", "齐", "客卿", "邹", "子思", None, "孟子", "史记·孟子荀卿列传"),
    ("荀子", "荀况", "楚", "兰陵令", "邯郸", None, None, "荀子", "史记·孟子荀卿列传"),
    ("韩非", "韩非子", "韩", None, "新郑", "荀子", None, "韩非子", "史记·老子韩非列传"),
    ("李斯", None, "秦", "丞相", "上蔡", "荀子", None, "谏逐客书", "史记·李斯列传"),
    ("董仲舒", None, "汉", None, "广川", None, None, "春秋繁露", "汉书·董仲舒传"),
    ("司马迁", "太史公", "汉", "太史令", "夏阳", None, None, "史记", "汉书·司马迁传"),
    ("班固", "孟坚", "汉", None, "扶风", None, None, "汉书", "后汉书·班固传"),
    ("王充", "仲任", "汉", None, "会稽", None, None, "论衡", "后汉书·王充传"),
    ("张衡", "平子", "汉", "太史令", "南阳", None, None, "二京赋", "后汉书·张衡传"),
    ("曹操", "孟德", "汉", "丞相", "沛国", None, None, None, "三国志·武帝纪"),
    ("诸葛亮", "孔明", "蜀汉", "丞相", None, None, None, "出师表", "三国志·诸葛亮传"),
    ("王羲之", "逸少", "晋", "右军将军", "琅琊", "卫夫人", None, "兰亭集序", "晋书·王羲之传"),
    ("陶渊明", "陶潜", "晋", "彭泽令", "浔阳", None, None, "归去来兮辞", "晋书·陶潜传"),
    ("李白", "太白", "唐", "翰林供奉", None, None, "杜甫", "李太白集", "新唐书·李白传"),
    ("杜甫", "子美", "唐", "工部员外郎", "襄阳", None, "李白", "杜工部集", "新唐书·杜甫传"),
    ("韩愈", "退之", "唐", "吏部侍郎", "河阳", None, "柳宗元", "昌黎先生集", "新唐书·韩愈传"),
    ("柳宗元", "子厚", "唐", "柳州刺史", "河东", None, "韩愈", "柳河东集", "新唐书·柳宗元传"),
    ("白居易", "乐天", "唐", "杭州刺史", "太原", None, "元稹", "白氏长庆集", "新唐书·白居易传"),
    ("元稹", "微之", "唐", "宰相", "洛阳", None, "白居易", "元氏长庆集", "新唐书·元稹传"),
    ("王维", "摩诘", "唐", "尚书右丞", "河东", None, "孟浩然", "王右丞集", "新唐书·王维传"),
    ("孟浩然", "浩然", None, None, "襄阳", None, "王维", "孟浩然集", "新唐书·孟浩然传"),
    ("李商隐", "义山", "唐", "秘书省校书郎", "荥阳", "令狐楚", None, "李义山诗集", "新唐书·李商隐传"),
    ("令狐楚", None, "唐", "宰相", None, None, None, None, "新唐书·令狐楚传"),
    ("欧阳修", "永叔", "宋", "参知政事", "吉州", None, None, "欧阳文忠公集", "宋史·欧阳修传"),
    ("苏轼", "子瞻", "宋", "翰林学士", "眉山", "欧阳修", None, "东坡七集", "宋史·苏轼传"),
    ("黄庭坚", "山谷", "宋", "起居舍人", "分宁", "苏轼", None, "山谷集", "宋史·黄庭坚传"),
    ("秦观", "少游", "宋", None, "高邮", "苏轼", None, "淮海集", "宋史·秦观传"),
    ("王安石", "介甫", "宋", "宰相", "临川", None, None, "临川先生文集", "宋史·王安石传"),
    ("司马光", "君实", "宋", "尚书左仆射", "夏县", None, None, "资治通鉴", "宋史·司马光传"),
    ("朱熹", "元晦", "宋", None, "婺源", "李侗", None, "四书章句集注", "宋史·朱熹传"),
    ("李侗", "愿中", "宋", None, None, None, None, None, "宋史·李侗传"),
    ("陆游", "务观", "宋", "严州知州", "山阴", None, None, "剑南诗稿", "宋史·陆游传"),
    ("辛弃疾", "幼安", "宋", "安抚使", "历城", None, "陈亮", "稼轩长短句", "宋史·辛弃疾传"),
    ("陈亮", "同甫", "宋", None, "永康", None, "辛弃疾", "龙川文集", "宋史·陈亮传"),
    ("李清照", "易安", None, None, "济南", None, None, "漱玉词", "宋史·李格非传"),
    ("关汉卿", None, "元", "太医院尹", "大都", None, None, "窦娥冤", "录鬼簿"),
    ("施耐庵", None, "元", None, None, None, None, "水浒传", "兴化县续志"),
    ("罗贯中", None, None, None, None, "施耐庵", None, "三国演义", "三国演义序"),
    ("汤显祖", "义仍", "明", "遂昌知县", "临川", None, None, "牡丹亭", "明史·汤显祖传"),
    ("曹雪芹", "霑", None, None, "江宁", None, None, "红楼梦", "清史稿·文苑传"),
    ("顾炎武", "亭林", None, None, "昆山", None, None, "日知录", "清史稿·儒林传"),
    ("黄宗羲", "太冲", None, None, "余姚", None, None, "明夷待访录", "清史稿·儒林传"),
    ("王夫之", "船山", None, None, "衡阳", None, None, "读通鉴论", "清史稿·儒林传"),
]


def inject_noise(triples, entities, ratio=0.15, seed=2026):
    """向图谱注入随机错误边，模拟真实低资源图谱的抽取噪声（不改变标注答案）。"""
    import random
    rng = random.Random(seed)
    exist = {(h, r, t) for h, r, t, _, _ in triples}
    nodes_by_type = {}
    for n, e in entities.items():
        nodes_by_type.setdefault(e["type"], []).append(n)
    cand = [h for h, r, t, _, _ in triples if entities[h]["type"] in ("人物", "政权")]
    n_noise = int(len(triples) * ratio / (1 - ratio))
    out = list(triples)
    for _ in range(n_noise):
        h = rng.choice(cand)
        r = rng.choice(list(RELATIONS))
        t = rng.choice(nodes_by_type[TAIL_TYPE_MAP[r]])
        if (h, r, t) in exist or h == t:
            continue
        exist.add((h, r, t))
        out.append((h, r, t, "（抽取噪声）", 0.35))
    return out


TAIL_TYPE_MAP = {"师承": "人物", "友": "人物", "仕于": "政权", "任": "官职",
                 "著": "著作", "籍贯": "地点", "都于": "地点", "代": "政权"}


def build():
    os.makedirs(DATA, exist_ok=True)
    entities, triples = {}, []

    def add(name, etype, alias=None, note=""):
        if name in entities:
            if alias and alias not in entities[name]["aliases"]:
                entities[name]["aliases"].append(alias)
            return
        entities[name] = {"name": name, "type": etype, "aliases": [alias] if alias else [], "note": note}

    for reg, cap in REGIMES.items():
        add(reg, "政权")
        add(cap, "地点")
        triples.append((reg, "都于", cap, "读史方舆纪要", 1.0))
    for a, b in SUCCEED:
        triples.append((a, "代", b, "资治通鉴", 1.0))

    for name, alias, regime, office, origin, teacher, friend, work, src in PERSONS:
        add(name, "人物", alias, "")
        if regime:
            add(regime, "政权")
            triples.append((name, "仕于", regime, src, 1.0))
        if office:
            add(office, "官职")
            triples.append((name, "任", office, src, 1.0))
        if origin:
            add(origin, "地点")
            triples.append((name, "籍贯", origin, src, 1.0))
        if teacher:
            add(teacher, "人物")
            triples.append((name, "师承", teacher, src, 1.0))
        if friend:
            add(friend, "人物")
            triples.append((name, "友", friend, src, 1.0))
        if work:
            add("《%s》" % work, "著作")
            triples.append((name, "著", "《%s》" % work, src, 1.0))

    with open(os.path.join(DATA, "entities.json"), "w", encoding="utf-8") as f:
        json.dump(entities, f, ensure_ascii=False, indent=1)
    with open(os.path.join(DATA, "relations.json"), "w", encoding="utf-8") as f:
        json.dump(RELATIONS, f, ensure_ascii=False, indent=1)
    with open(os.path.join(DATA, "triples.jsonl"), "w", encoding="utf-8") as f:
        for h, r, t, s, w in triples:
            f.write(json.dumps({"h": h, "r": r, "t": t, "src": s, "w": w}, ensure_ascii=False) + "\n")
    noisy = inject_noise(triples, entities)
    with open(os.path.join(DATA, "triples_noisy.jsonl"), "w", encoding="utf-8") as f:
        for h, r, t, s, w in noisy:
            f.write(json.dumps({"h": h, "r": r, "t": t, "src": s, "w": w}, ensure_ascii=False) + "\n")
    print("噪声边:", len(noisy) - len(triples))

    # 统计
    from collections import Counter
    print("实体数:", len(entities), Counter(e["type"] for e in entities.values()))
    print("三元组数:", len(triples), Counter(r for _, r, _, _, _ in triples))


if __name__ == "__main__":
    build()
