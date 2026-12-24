"""Draw the two nominal-window comparisons. Requires Pillow and a local CJK font."""
import argparse
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from orientation import experiments

BASE = Path(__file__).resolve().parent
PAPER, INK, GRAY = "#0c1118", "#f2f5f7", "#b6c2cf"
ACCENT, STEADY = "#ff995a", "#a4cfe5"


def draw(fontfile, index):
    canvas = Image.new("RGB", (1920, 1140), PAPER)
    p = ImageDraw.Draw(canvas)

    @lru_cache(None)
    def face(size):
        return ImageFont.truetype(str(fontfile), size, index=index)

    def label(x, y, text, size=30, color=INK, anchor="lm"):
        p.text((x, y), text, font=face(size), fill=color, anchor=anchor)

    def dot(x, y, changed):
        if changed:
            p.ellipse((x-10, y-10, x+10, y+10), fill=ACCENT, outline=PAPER, width=2)
        else:
            p.ellipse((x-9, y-9, x+9, y+9), outline=STEADY, width=4)

    label(64, 68, "水平镜像前后的候选句分差", 48)
    dot(1350, 68, True)
    label(1376, 68, "排序改变", 32)
    dot(1604, 68, False)
    label(1630, 68, "排序不变", 32)
    p.line((64, 127, 1856, 127), fill="#485361", width=2)
    p.line((960, 172, 960, 1068), fill="#303c49", width=2)

    for col, (name, a, b, pairs) in enumerate(experiments()):
        if name == "mirror":
            # Both sentences share the same prefix.
            a, b = a[-2:], b[-2:]
        left, top, span = 164 + 936 * col, 298, 692
        mid = left + span // 2
        changed = sum(x*y < 0 for x, y in pairs.values())
        label(left-66, 191, "AB"[col], 42, ACCENT)
        label(left, 190, f"「{a}」−「{b}」", 37)
        label(left, 255, "镜像分差", 27, GRAY)
        label(left+span, 252, f"{changed} / {len(pairs)} 对排序改变", 30, ACCENT, "rm")
        for tick in [-8, -4, 0, 4, 8]:
            i = round(span*(8+tick)/16)
            x, y = left+i, top+span-i
            color = "#8492a0" if not tick else "#33404e"
            p.line((x, top, x, top+span), fill=color, width=2)
            p.line((left, y, left+span, y), fill=color, width=2)
            label(x, top+span+34, str(tick), 27, GRAY, "mm")
            label(left-23, y, str(tick), 27, GRAY, "rm")
        for i in range(0, span-7, 16):
            x, y = left+i, top+span-i
            p.line((x, y, x+7, y-7), fill="#687788", width=2)
        for x, y in pairs.values():
            if max(abs(x), abs(y)) > 8 or x*y == 0:
                raise ValueError("Update figure limits or handle exact ties")
            dot(round(mid+x*span/16), round(top+span/2-y*span/16), x*y < 0)
        label(mid, 1081, "原方向分差", 30, GRAY, "mm")
    return canvas


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--font", type=Path, required=True)
    args.add_argument("--index", type=int, default=0)
    args.add_argument("--output", type=Path, default=BASE / "assets" / "paired.png")
    opts = args.parse_args()
    draw(opts.font, opts.index).save(opts.output)
