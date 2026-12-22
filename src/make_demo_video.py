# -*- coding: utf-8 -*-
"""把真实系统界面截图合成为 56 秒 DEMO 视频（1920x1080 / 30fps / 无配音，纯字幕）。

前置：先启动 web/app.py，再用无头 Edge 截图到 D:\\豆包\\_shot（见 README 的「DEMO 录制」一节）。
输出：D:\\豆包\\202425310101_陈培润_DEMO.mp4
"""
import os
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

SHOT = r"D:\豆包\_shot"
OUT = r"D:\豆包\202425310101_陈培润_DEMO.mp4"
W, H, FPS = 1920, 1080, 30

F_TITLE = r"C:\Windows\Fonts\simhei.ttf"
F_BODY = r"C:\Windows\Fonts\simsun.ttc"
f_title = ImageFont.truetype(F_TITLE, 62)
f_title2 = ImageFont.truetype(F_BODY, 44)
f_sub = ImageFont.truetype(F_BODY, 38)
f_small = ImageFont.truetype(F_BODY, 30)


def load(name):
    return Image.open(os.path.join(SHOT, name)).convert("RGB")


SH = {n[:-4]: load(n) for n in os.listdir(SHOT) if n.endswith(".png")}


def view(name, off=0):
    """从高截图里取 1080 高的视窗，off 为纵向滚动偏移。"""
    img = SH[name]
    off = int(max(0, min(off, img.height - H)))
    return img.crop((0, off, W, off + H))


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def cursor(draw, x, y, pressed=False):
    x, y = int(x), int(y)
    pts = [(x, y), (x + 3, y + 30), (x + 10, y + 22), (x + 16, y + 36),
           (x + 24, y + 32), (x + 18, y + 19), (x + 29, y + 18)]
    if pressed:
        draw.ellipse([x - 18, y - 18, x + 18, y + 18], outline=(180, 90, 40), width=3)
    draw.polygon(pts, fill=(20, 20, 20), outline=(255, 255, 255))


def subtitle(draw, lines, alpha=255):
    pad, gap = 26, 12
    hs = [draw.textbbox((0, 0), t, font=f_sub)[3] for t in lines]
    total = sum(hs) + gap * (len(lines) - 1)
    y0 = H - 46 - total
    for i, t in enumerate(lines):
        w = draw.textbbox((0, 0), t, font=f_sub)[2]
        x = (W - w) // 2
        draw.rectangle([x - pad, y0 + sum(hs[:i]) + gap * i - 12,
                        x + w + pad, y0 + sum(hs[:i + 1]) + gap * i + 12],
                       fill=(0, 0, 0, int(150 * alpha / 255)))
        draw.text((x + 2, y0 + sum(hs[:i]) + gap * i), t, font=f_sub,
                  fill=(255, 255, 255, alpha))


def dim(img, k):
    a = np.asarray(img).astype(np.float32)
    return Image.fromarray((a * (1 - k)).astype(np.uint8))


def card(img, t, t0, t1):
    """居中的半透明信息卡淡入淡出。"""
    a = ease((t - t0) / 0.6) * ease((t1 - t) / 0.6)
    if a <= 0:
        return img
    base = dim(img, 0.62 * a).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle([210, 300, W - 210, 760], radius=22,
                        fill=(16, 18, 22, int(250 * a)))
    d.text((W // 2, 380), "面向低资源语言的可信检索增强推理系统", font=f_title,
           fill=(255, 255, 255, int(255 * a)), anchor="mm")
    d.text((W // 2, 460), "—— 文言知识图谱上的 A*/MCTS 路径搜索与特征校准", font=f_title2,
           fill=(226, 190, 140, int(255 * a)), anchor="mm")
    d.text((W // 2, 540), "陈培润   202425310101   24 计算机 1 班", font=f_small,
           fill=(200, 200, 200, int(255 * a)), anchor="mm")
    d.text((W // 2, 620), "准确率 99.79%    拒答率 99%    幻觉率 0.21%", font=f_sub,
           fill=(235, 235, 235, int(255 * a)), anchor="mm")
    d.text((W // 2, 690), "github.com/yinian27/wenyan-kgqa-rag", font=f_small,
           fill=(160, 170, 190, int(255 * a)), anchor="mm")
    return Image.alpha_composite(base, ov).convert("RGB")


# ---------------- 时间线 ----------------
T_TYPE = [5.0, 12.6]        # 逐字输入
T_CLICK = [12.6, 13.4]
T_ASTAR = [13.4, 22.4]
T_GREEDY = [22.4, 31.6]
T_REJECT = [31.6, 41.6]
T_TABLE = [41.6, 50.6]
T_END = [50.6, 56.4]
DUR = T_END[1]

TYPE_IMGS = ["10_type1", "10_type2", "10_type3", "10_type4", "10_type5", "10_type6",
             "10_type7", "11_typefull"]
REJ_IMGS = ["20_reject1", "20_reject2", "20_reject3"]


def render(t):
    """返回 t 时刻的画面（含光标、点击反馈、字幕）。"""
    # --- 1 标题 ---
    if t < T_TYPE[0]:
        img = SH["01_home"].copy()
        img = card(img, t, 0.2, T_TYPE[0] - 0.1)
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["用真实运行的系统，演示三跳推理、模式对比与拒答"])
        return img

    # --- 2 逐字输入 ---
    if t < T_CLICK[0]:
        k = (t - T_TYPE[0]) / (T_TYPE[1] - T_TYPE[0])
        idx = min(len(TYPE_IMGS) - 1, int(k * len(TYPE_IMGS)))
        img = SH[TYPE_IMGS[idx]].copy()
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["输入文言问句：山谷之师所佐之国，其京邑何处？",
                     "（别名「山谷」= 黄庭坚；疑问词「何处」→ 答案类型要求「地点」）"])
        n = [7, 15, 45, 75, 105, 150, 195, 260][idx]
        cursor(d, 400 + n, 200)
        return img

    # --- 3 点击「解析」 ---
    if t < T_ASTAR[0]:
        k = ease((t - T_CLICK[0]) / (T_CLICK[1] - T_CLICK[0]))
        img = SH["11_typefull"].copy()
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["点「解析」：A* 在图上搜路径，校准器给出置信度"])
        x = 640 + (415 - 640) * k
        y = 200 + (348 - 200) * k
        cursor(d, x, y, pressed=(t - T_CLICK[0]) > 0.55)
        return img

    # --- 4 A* 三跳结果 ---
    if t < T_ASTAR[1]:
        k = (t - T_ASTAR[0]) / (T_ASTAR[1] - T_ASTAR[0])
        off = 420 * ease(min(1, k * 3)) if k < 0.45 else 420 * ease(max(0, (1 - k) / 0.2))
        img = view("04_astar", off)
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["三跳推理：黄庭坚 —师承→ 苏轼 —仕于→ 宋 —都于→ 开封",
                     "关系集｛师承·仕于·都于｝｜置信度 0.932（τ=0.50）｜出处《读史方舆纪要》"])
        cursor(d, 1250, 560 - off * 0.3)
        return img

    # --- 5 一跳贪心对照 ---
    if t < T_GREEDY[1]:
        k = (t - T_GREEDY[0]) / (T_GREEDY[1] - T_GREEDY[0])
        off = 300 * ease(min(1, k * 2.5))
        img = view("05_greedy", off)
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["同一问句换成「一跳贪心检索」：只走第一跳，把「师承」终点苏轼当成答案",
                     "而且置信度还标到 1.000 —— 多跳搜索 + 校准，才是幻觉率 35%→0.2% 的分水岭"])
        cursor(d, 780, 640 - off * 0.3)
        return img

    # --- 6 正确拒答 ---
    if t < T_REJECT[1]:
        local = t - T_REJECT[0]
        if local < 1.8:
            idx = min(2, int(local / 0.6))
            img = SH[REJ_IMGS[idx]].copy()
            d = ImageDraw.Draw(img, "RGBA")
            subtitle(d, ["换一个图谱里没有证据的问题：曹雪芹之师为谁？"])
            cursor(d, 400 + [30, 90, 175][idx], 200)
            return img
        img = view("06_reject")
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["证据不足，不敢妄答 —— 图谱里曹雪芹只有「著《红楼梦》」与籍贯两条边",
                     "系统不猜，说明缺哪条关系并要求人工复核；闭卷生成同类问题幻觉率 86.56%"])
        cursor(d, 900, 470)
        return img

    # --- 7 校准特征表 ---
    if t < T_TABLE[1]:
        k = (t - T_TABLE[0]) / (T_TABLE[1] - T_TABLE[0])
        off = 300 + 240 * ease(k)
        img = view("04_astar", off)
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["9 维路径特征（奖励、跳数、关系相似度、实体链接置信度…）经逻辑回归校准 → P(答案正确)",
                     "阈值 τ=0.50；测试集 476+100 条：准确率 99.79%｜拒答率 99%｜幻觉率 0.21%｜ECE 0.161"])
        cursor(d, 1150, 700)
        return img

    # --- 8 结尾 ---
    img = SH["01_home"].copy()
    img = card(img, t, T_END[0] + 0.1, DUR + 1)
    d = ImageDraw.Draw(img, "RGBA")
    subtitle(d, ["代码、数据、实验脚本与论文图表全部开源，一键复现"])
    return img


def main():
    n = int(DUR * FPS)
    writer = imageio.get_writer(OUT, fps=FPS, codec="libx264", quality=8,
                                pixelformat="yuv420p", macro_block_size=None)
    prev = None
    for i in range(n):
        t = i / FPS
        img = render(t)
        if prev is not None:
            # 场景切换时 0.25s 交叉淡入
            a = diff = None
            if abs(t - T_TYPE[0]) < 0.25 or abs(t - T_CLICK[0]) < 0.25 or \
               abs(t - T_ASTAR[0]) < 0.25 or abs(t - T_GREEDY[0]) < 0.25 or \
               abs(t - T_REJECT[0]) < 0.25 or abs(t - T_TABLE[0]) < 0.25 or \
               abs(t - T_END[0]) < 0.25:
                a = np.asarray(prev).astype(np.float32) * 0.5 + np.asarray(img).astype(np.float32) * 0.5
                img = Image.fromarray(a.astype(np.uint8))
        writer.append_data(np.asarray(img))
        prev = img
        if i % 150 == 0:
            print(f"  {i}/{n} frames")
    writer.close()
    print("saved:", OUT)


if __name__ == "__main__":
    main()