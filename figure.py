"""Render the comparison chart from matched pairs. Supply a local CJK typeface."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from mirror import paired, summarize
from reproduce import load

BG = "#080a0c"
FG = "#f6f6f3"
MUTED = "#b6bec5"
ACCENT = "#ff944d"
BASE = Path(__file__).resolve().parent


def render(fontpath, index):
    _, meta, scores = load()
    result = summarize(paired(meta, scores))
    n = result["pairs"]
    if result["B_to_A"] or result["tie_in_either"]:
        raise ValueError("This chart layout assumes A→B, A→A and B→B only.")
    image = Image.new("RGB", (1920, 840), BG)
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size, fill=FG, anchor="lm"):
        font = ImageFont.truetype(str(fontpath), size, index=index)
        draw.text((x, y), text, font=font, fill=fill, anchor=anchor)

    label(94, 95, "同一段口型，镜像前后的候选排序", 64)
    label(1822, 96, f"{n} 对设置", 40, MUTED, "rm")
    draw.line((94, 174, 1826, 174), "#42484c", 2)
    x1, x2 = 502, 1418
    h = 5
    gap = 60
    top = 310
    y0 = top + result["A_to_A"] * h
    y1 = y0 + result["A_to_B"] * h
    end = y1 + gap + result["B_to_B"] * h
    label(x1 - 6, 235, "原方向", 40, MUTED, "rm")
    label(x2 + 6, 235, "水平镜像", 40, MUTED)

    def ribbon(y_from, y_to, width, color):
        points = []
        for i in range(x2 - x1 + 1):
            p = i / (x2 - x1)
            y = y_from + (y_to - y_from) * p * p * (3 - 2 * p)
            points.append((x1 + i, round(y)))
        draw.polygon(points + [(x, y + width - 1) for x, y in points[::-1]], color)

    ribbon(top, top, y0 - top, "#68747e")
    ribbon(y0, y0 + gap, y1 - y0, ACCENT)
    ribbon(y1 + gap, y1 + gap, end - y1 - gap, "#68747e")
    label(960, (y0 + y1 + gap) // 2 - 5,
          f"{result['A_to_B']} 对改选「嫌小」", 66, BG, "mm")
    for left, x, anchor in [(True, x1 - 52, "rm"), (False, x2 + 52, "lm")]:
        a = result["A_to_A"] + (result["A_to_B"] if left else 0)
        b = n - a
        boundary = top + h * a
        for lo, hi in [(top, boundary), (boundary + gap, end)]:
            draw.rectangle((x - 1 + (35 if left else -35), lo,
                            x + 7 + (35 if left else -35), hi - 1), FG)
        label(x, (top + boundary) // 2, f"傻乐   {a}", 48, FG, anchor)
        label(x, (boundary + gap + end) // 2, f"嫌小   {b}", 48, FG, anchor)
    label(960, 771, "同一段画面反复测试，只比较两句候选。没有原声，无法确认原话。", 37, MUTED, "mm")
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0, help="Typeface index for TTC files")
    args = parser.parse_args()
    render(args.font, args.index).save(BASE / "assets" / "mirror.png")
