"""Лист кадров с номерами: так агент смотрит видео подряд, а не по одному кадру.

python sheet.py clip.mp4 -o sheet.jpg                    весь клип, 24 кадра
python sheet.py clip.mp4 --from 60 --to 80 --step 1 -o s.jpg   спорное место, каждый кадр
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import frames, need_ffmpeg, probe


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("video")
    a.add_argument("-o", "--out", required=True)
    a.add_argument("--from", dest="start", type=int, default=0, help="первый кадр")
    a.add_argument("--to", dest="end", type=int, help="последний кадр, не включается")
    a.add_argument("--step", type=int, help="каждый N-й кадр; по умолчанию около 24 кадров на лист")
    a.add_argument("--cols", type=int, default=4)
    a.add_argument("--width", type=int, default=480, help="ширина одного кадра")
    o = a.parse_args()
    need_ffmpeg()
    p = probe(o.video)
    end = min(o.end or p["frames"], p["frames"])
    if o.start >= end:
        raise SystemExit(f"В видео {p['frames']} кадров, диапазон {o.start}-{end} пустой")
    step = o.step or max(1, -(-(end - o.start) // 24))
    ids, fr = frames(o.video, o.width, o.start, end, step)
    h, w = fr.shape[1:3]
    rows = -(-len(ids) // o.cols)
    sheet = Image.new("RGB", (o.cols * (w + 4), rows * (h + 4)), "black")
    try:
        font = ImageFont.load_default(size=max(16, w // 18))
    except TypeError:
        font = ImageFont.load_default()
    for i, (n, f) in enumerate(zip(ids, fr)):
        im = Image.fromarray(np.ascontiguousarray(f))
        d = ImageDraw.Draw(im)
        text = f"{n}  {n / p['fps']:.2f}s"
        d.rectangle(d.textbbox((6, 4), text, font=font), fill="black")
        d.text((6, 4), text, fill="yellow", font=font)
        sheet.paste(im, ((i % o.cols) * (w + 4), (i // o.cols) * (h + 4)))
    sheet.save(o.out, quality=90)
    print(f"{o.out}: {len(ids)} кадров, {ids[0]}-{ids[-1]} через {step}; в видео {p['frames']} кадров, {p['fps']:.3g} fps")


if __name__ == "__main__":
    main()
