# -*- coding: utf-8 -*-
"""把真实系统界面截图 + 中文旁白合成为 55 秒 DEMO 视频（1920x1080 / 30fps）。

前置：
  1. 启动 web/app.py，用无头 Edge 把各状态截图到 D:\\豆包\\_shot
     （见 DEMO视频分镜脚本.md 的「重录流程」）
  2. 六段旁白 wav 放在 D:\\豆包\\_audio\\seg1..seg6.wav
输出：
  D:\\豆包\\202425310101_陈培润_DEMO.mp4（含旁白音轨）
时间线由旁白时长自动推算，改旁白即可自动对齐画面。
"""
import os
import subprocess
import wave
import numpy as np
import imageio.v2 as imageio
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

SHOT = r"D:\豆包\_shot"
AUD = r"D:\豆包\_audio"
OUT = r"D:\豆包\202425310101_陈培润_DEMO.mp4"
TMP = os.path.join(AUD, "_proc")
W, H, FPS = 1920, 1080, 30
SPEED = 1.22          # 旁白加速比（1.22 倍，约 5 字/秒，听感自然）
GAP = 0.35            # 段间停顿

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

F_TITLE = r"C:\Windows\Fonts\simhei.ttf"
F_BODY = r"C:\Windows\Fonts\simsun.ttc"
f_title = ImageFont.truetype(F_TITLE, 62)
f_title2 = ImageFont.truetype(F_BODY, 44)
f_sub = ImageFont.truetype(F_BODY, 38)
f_small = ImageFont.truetype(F_BODY, 30)


# ---------------- 旁白：变速 + 拼接 ----------------
def prep_audio():
    os.makedirs(TMP, exist_ok=True)
    durs = []
    for i in range(1, 7):
        src = os.path.join(AUD, f"seg{i}.wav")
        dst = os.path.join(TMP, f"seg{i}.wav")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src,
                        "-filter:a", f"atempo={SPEED}", "-ar", "44100", dst], check=True)
        with wave.open(dst) as w:
            durs.append(w.getnframes() / w.getframerate())
    return durs


def build_narration(durs, starts, total):
    """把 6 段旁白按 starts 放到绝对时间轴上，输出整条音轨。"""
    sr, ch = 44100, 2
    buf = np.zeros((int(total * sr) + sr, ch), dtype=np.int16)
    for i, (d, st) in enumerate(zip(durs, starts), start=1):
        with wave.open(os.path.join(TMP, f"seg{i}.wav")) as w:
            assert w.getframerate() == sr
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            data = data.reshape(-1, w.getnchannels())
            if data.shape[1] == 1:
                data = np.repeat(data, 2, axis=1)
        a = int(st * sr)
        b = min(len(buf), a + len(data))
        buf[a:b] += data[:b - a]
    fn = os.path.join(AUD, "narration.wav")
    with wave.open(fn, "w") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(buf.astype(np.int16).tobytes())
    return fn


# ---------------- 截图 ----------------
def load(name):
    return Image.open(os.path.join(SHOT, name)).convert("RGB")


SH = {n[:-4]: load(n) for n in os.listdir(SHOT) if n.endswith(".png")}


def view(name, off=0):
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
    y0 = H - 46 - (sum(hs) + gap * (len(lines) - 1))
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
    a = ease((t - t0) / 0.6) * ease((t1 - t) / 0.6)
    if a <= 0:
        return img
    base = dim(img, 0.62 * a).convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle([210, 300, W - 210, 760], radius=22, fill=(16, 18, 22, int(250 * a)))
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


TYPE_IMGS = ["10_type1", "10_type2", "10_type3", "10_type4", "10_type5", "10_type6",
             "10_type7", "11_typefull"]
REJ_IMGS = ["20_reject1", "20_reject2", "20_reject3"]

# 由 build_timeline() 填充
T = {}


def build_timeline(durs):
    d1, d2, d3, d4, d5, d6 = durs
    click = 0.85
    seq = [
        ("title", d1 + GAP),
        ("type", d2 + GAP),
        ("click", click),
        ("astar", d3 + GAP + 0.2),
        ("greedy", d4 + GAP),
        ("reject", d5 + GAP),
        ("table", d6 * 0.70 + 0.4),
        ("end", d6 * 0.30 + 1.2),
    ]
    t = 0.0
    for name, dur in seq:
        T[name] = (t, t + dur)
        t += dur
    T["dur"] = t
    starts = [T["title"][0] + 0.25, T["type"][0] + 0.1, T["astar"][0] + 0.15,
              T["greedy"][0] + 0.15, T["reject"][0] + 0.15, T["table"][0] + 0.1]
    return starts


def render(t):
    # --- 1 标题 ---
    if t < T["type"][0]:
        t0, t1 = T["title"]
        img = card(SH["01_home"].copy(), t, t0 + 0.2, t1 - 0.05)
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["用真实运行的系统，演示三跳推理、模式对比与拒答"])
        return img

    # --- 2 逐字输入 ---
    if t < T["click"][0]:
        t0, t1 = T["type"]
        k = (t - t0) / (t1 - t0)
        idx = min(len(TYPE_IMGS) - 1, int(k * len(TYPE_IMGS)))
        img = SH[TYPE_IMGS[idx]].copy()
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["输入文言问句：山谷之师所佐之国，其京邑何处？",
                     "别名「山谷」= 黄庭坚；疑问词「何处」→ 答案类型要求「地点」"])
        cursor(d, 400 + [7, 15, 45, 75, 105, 150, 195, 260][idx], 200)
        return img

    # --- 3 点击「解析」 ---
    if t < T["click"][1]:
        t0, t1 = T["click"]
        k = ease((t - t0) / (t1 - t0))
        img = SH["11_typefull"].copy()
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["点「解析」：A* 在图上搜路径，校准器给出置信度"])
        cursor(d, 640 + (415 - 640) * k, 200 + (348 - 200) * k, pressed=(t - t0) > 0.5)
        return img

    # --- 4 A* 三跳结果 ---
    if t < T["astar"][1]:
        t0, t1 = T["astar"]
        k = (t - t0) / (t1 - t0)
        off = 420 * ease(min(1, k * 3)) if k < 0.5 else 420 * ease(max(0, (1 - k) / 0.15))
        img = view("04_astar", off)
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["三跳推理：黄庭坚 —师承→ 苏轼 —仕于→ 宋 —都于→ 开封",
                     "置信度 0.932（τ=0.50）｜出处《读史方舆纪要》｜A* 扩展 6 个状态"])
        cursor(d, 1250, 560 - off * 0.3)
        return img

    # --- 5 一跳贪心对照 ---
    if t < T["greedy"][1]:
        t0, t1 = T["greedy"]
        k = (t - t0) / (t1 - t0)
        off = 300 * ease(min(1, k * 2.5))
        img = view("05_greedy", off)
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["同一问句换成「一跳贪心检索」：只走第一跳，答案变成苏轼",
                     "置信度还标到 1.000 —— 多跳搜索 + 校准，才是幻觉率 35%→0.2% 的分水岭"])
        cursor(d, 780, 640 - off * 0.3)
        return img

    # --- 6 正确拒答 ---
    if t < T["reject"][1]:
        t0, t1 = T["reject"]
        local = t - t0
        if local < 1.8:
            idx = min(2, int(local / 0.6))
            img = SH[REJ_IMGS[idx]].copy()
            d = ImageDraw.Draw(img, "RGBA")
            subtitle(d, ["换一个图谱里没有证据的问题：曹雪芹之师为谁？"])
            cursor(d, 400 + [30, 90, 175][idx], 200)
            return img
        img = view("06_reject")
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["证据不足，不敢妄答：图谱里曹雪芹只有「著《红楼梦》」与籍贯两条边",
                     "系统不猜，说明缺哪条关系并要求人工复核；闭卷生成同类问题幻觉率 86.56%"])
        cursor(d, 900, 470)
        return img

    # --- 7 校准特征表 ---
    if t < T["table"][1]:
        t0, t1 = T["table"]
        k = (t - t0) / (t1 - t0)
        off = 300 + 240 * ease(k)
        img = view("04_astar", off)
        d = ImageDraw.Draw(img, "RGBA")
        subtitle(d, ["9 维路径特征经逻辑回归校准 → P(答案正确)，阈值 τ=0.50",
                     "测试集 476+100 条：准确率 99.79%｜拒答率 99%｜幻觉率 0.21%｜ECE 0.161"])
        cursor(d, 1150, 700)
        return img

    # --- 8 结尾 ---
    t0, t1 = T["end"]
    img = card(SH["01_home"].copy(), t, t0 + 0.1, T["dur"] + 1)
    d = ImageDraw.Draw(img, "RGBA")
    subtitle(d, ["代码、数据、实验脚本与论文图表全部开源，一键复现"])
    return img


def main():
    durs = prep_audio()
    starts = build_timeline(durs)
    total = T["dur"]
    print("配音时长", [round(x, 2) for x in durs], "视频总长", round(total, 2))
    silent = os.path.join(AUD, "video_silent.mp4")
    n = int(total * FPS)
    writer = imageio.get_writer(silent, fps=FPS, codec="libx264", quality=8,
                                pixelformat="yuv420p", macro_block_size=None)
    prev = None
    cuts = [T["type"][0], T["click"][0], T["click"][1], T["astar"][1],
            T["greedy"][1], T["reject"][1], T["table"][1]]
    for i in range(n):
        t = i / FPS
        img = render(t)
        if prev is not None and any(abs(t - c) < 0.25 for c in cuts):
            a = np.asarray(prev).astype(np.float32) * 0.5 + np.asarray(img).astype(np.float32) * 0.5
            img = Image.fromarray(a.astype(np.uint8))
        writer.append_data(np.asarray(img))
        prev = img
        if i % 300 == 0:
            print(f"  {i}/{n}")
    writer.close()

    narr = build_narration(durs, starts, total)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", silent, "-i", narr,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                    "-shortest", OUT], check=True)
    print("saved:", OUT, round(total, 2), "s")


if __name__ == "__main__":
    main()