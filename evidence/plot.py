"""Plot measured lip separation, unprompted emissions and subtitle anchors."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent


def read(stem):
    with (HERE / (stem + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def draw(fontfile, index=0):
    fg, gray, line = "#eef2f4", "#acb7c0", "#343b41"
    accent = "#ff9853"
    im = Image.new("RGB", (1920, 850), "#0d1116")
    panel = ImageDraw.Draw(im)

    def text(x, y, string, size, color=fg, anchor="mm"):
        font = ImageFont.truetype(str(fontfile), size, index=index)
        panel.text((x, y), string, fill=color, anchor=anchor, font=font)

    def x(t):
        return round(212 + (float(t) - 64.42) * 1640)

    def y(gap):
        return round(496 - float(gap) * 25)

    text(65, 72, "同一时间轴上的口型、模型输出与字幕", 52, anchor="lm")
    text(1855, 76, "首份录屏   64.439 – 65.390 秒", 34, gray, "rm")
    text(66, 152, "内唇间距", 32, gray, "lm")
    text(1855, 152, "两眼外眼角间距归一为 100", 30, gray, "rm")
    panel.rectangle((x(64.717), 195, x(64.845), 743), "#37281f")
    for n in range(0, 13, 3):
        panel.line((x(64.439), y(n), x(65.39), y(n)), line, 2)
        text(184, y(n), str(n), 27, gray, "rm")
    points = [(x(row["ref_s"]), y(row["normalized_gap"])) for row in read("lip_gap")]
    panel.line(points, fg, 5)
    for a, b in points:
        panel.ellipse((a-7, b-7, a+7, b+7), fg)
    text(65, 573, "视觉解码", 33, anchor="lm")
    text(65, 685, "字幕锚点", 33, anchor="lm")
    for row in read("uncued"):
        if row["model"] == "joint":
            t = row["ref_s"]
            text(x(t), 573, row["pinyin"], 36, accent if t == "64.77" else fg)
    for row in read("caption"):
        c = row["character"]
        text(x(row["ref_s"]), 685, c, 46, accent if c == "瞅" else fg)
    panel.line((x(64.439), 744, x(65.39), 744), line, 2)
    for i in range(645, 654):
        a = x(i / 10)
        panel.line((a, 744, a, 760), gray, 2)
        text(a, 795, f"{i/10:.1f}", 31, gray)
    text(66, 795, "时间（秒）", 28, gray, "lm")
    return im


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", type=Path, required=True)
    ap.add_argument("--index", type=int, default=0)
    args = ap.parse_args()
    draw(args.font, args.index).save(HERE.parent / "assets" / "timing.png")
