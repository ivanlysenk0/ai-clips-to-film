"""Проверка клипа или готового ролика: скачки фона, застывшие и чёрные кадры, тишина, громкость.

python check.py film.mp4
Числа не заменяют просмотр: каждое подозрительное место открыть через sheet.py.
"""
import argparse
import re
import subprocess

import numpy as np

from common import frames, need_ffmpeg, probe


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("video")
    a.add_argument("--jump", type=float, default=1.8,
                   help="во сколько раз кадр меняется сильнее соседних; обычное движение даёт до 1,5")
    o = a.parse_args()
    need_ffmpeg()
    p = probe(o.video)
    print(f"{p['width']}x{p['height']}, {p['fps']:.3g} fps, {p['frames']} кадров, {p['duration']:.2f} с, "
          f"звук: {'есть' if p['audio'] else 'нет'}")
    _, f = frames(o.video, 160)
    f = f.astype(np.float32)
    d = np.abs(np.diff(f, axis=0)).mean((1, 2, 3))
    found = []
    for i, v in enumerate(d):
        near = np.r_[d[max(0, i - 9):max(0, i - 1)], d[i + 2:i + 10]]
        ratio = v / (np.median(near) + 1) if len(near) else 0
        if v > 8 and ratio > o.jump:
            if found and i + 1 - found[-1][1] <= 2:
                found[-1][1] = i + 1
                found[-1][2] = max(found[-1][2], ratio)
            else:
                found.append([i + 1, i + 1, ratio])
    print("Скачки (склейка или брак внутри клипа):", "нет" if not found else "")
    for n, last, r in found:
        print(f"  кадр {n}" + (f"-{last}" if last > n else "") + f", {n / p['fps']:.2f} с, сильнее соседних в {r:.1f} раза")
    still, start = [], None
    for i, v in enumerate(np.r_[d, 99]):
        if v < 0.05:
            start = i if start is None else start
        elif start is not None:
            if i - start >= p["fps"] / 2:
                still.append((start, i))
            start = None
    print("Застывшие места от 0,5 с:", ", ".join(f"{s / p['fps']:.2f}-{e / p['fps']:.2f} с" for s, e in still) or "нет")
    dark = np.where(f.mean((1, 2, 3)) < 6)[0]
    print("Чёрные кадры:", f"{len(dark)}, первый {dark[0]}" if len(dark) else "нет")
    if p["audio"]:
        r = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", o.video, "-vn", "-af",
                            "silencedetect=n=-50dB:d=0.4,ebur128=peak=true", "-f", "null", "-"], capture_output=True)
        t = r.stderr.decode(errors="replace")
        s = [float(x) for x in re.findall(r"silence_start: ([-\d.]+)", t)]
        e = [float(x) for x in re.findall(r"silence_end: ([-\d.]+)", t)] + [p["duration"]]
        print("Тишина от 0,4 с:", ", ".join(f"{max(0, x):.2f}-{y:.2f} с" for x, y in zip(s, e)) or "нет")
        tail = t[t.rfind("Summary:"):]
        i, k = re.search(r"I:\s+([-\d.]+) LUFS", tail), re.search(r"Peak:\s+([-\d.]+|-inf) dBFS", tail)
        print(f"Громкость: {i.group(1) if i else '?'} LUFS, пик {k.group(1) if k else '?'} dBTP")


if __name__ == "__main__":
    main()
