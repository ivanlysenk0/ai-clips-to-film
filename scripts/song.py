"""Песня под длину ролика: найти повторы и вырезать их без сбоя ритма.

python song.py find song.mp3 --target 99.3
python song.py cut song.mp3 --remove 67.75:83.09 --remove 100.06:115.39 --length 99.3 -o song_cut.wav

find показывает пары мест, где музыка повторяется: кусок между ними можно вырезать.
cut сам подвигает каждую склейку на миллисекунды, чтобы удары совпали.
"""
import argparse
import itertools

import numpy as np

from common import SR, db, load_audio, need_ffmpeg, save_audio

FSR, HOP = 22050, 256


def features(path):
    x = load_audio(path, FSR).mean(1)
    n = 2048
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(x, n // 2), n)[::HOP] * np.hanning(n)
    mag = np.empty((len(fr), n // 2 + 1), np.float32)
    for i in range(0, len(fr), 2000):
        mag[i:i + 2000] = np.abs(np.fft.rfft(fr[i:i + 2000], axis=1))
    f = np.fft.rfftfreq(n, 1 / FSR)
    note = np.full(len(f), -1)
    ok = (f > 60) & (f < 4000)
    note[ok] = np.round(12 * np.log2(f[ok] / 440)).astype(int) % 12
    chroma = np.stack([mag[:, note == k].sum(1) for k in range(12)], 1)
    logm = np.log1p(mag)
    edges = np.unique(np.geomspace(2, len(f) - 1, 25).astype(int))
    bands = np.stack([logm[:, a:b].mean(1) for a, b in zip(edges, edges[1:])], 1)
    flux = np.maximum(0, np.diff(bands, axis=0, prepend=bands[:1]))
    return chroma, flux, FSR / HOP, len(x) / FSR


def similar(a, b):
    def z(v):
        v = v - v.mean(0)
        return v / (np.linalg.norm(v) + 1e-9)
    return float((z(a) * z(b)).sum())


def find(o):
    ch, fl, fps, dur = features(o.song)
    w = int(3 * fps)
    hits = []
    for t in np.arange(4, dur - 10, 1.0):
        i = int(t * fps)
        best = []
        for lag in range(int(o.min * fps), int(min(o.max, dur - t - 3.5) * fps), 2):
            j = i + lag
            c = similar(ch[i - w:i + w:4], ch[j - w:j + w:4])
            if c > 0.2:
                best.append((c + similar(fl[i - w:i + w], fl[j - w:j + w]), lag / fps))
        kept = []
        for v, lag in sorted(best, reverse=True):
            if v < o.min_score or len(kept) == 6:
                break
            if all(abs(lag - k) > 0.3 for k in kept):
                kept.append(lag)
                hits.append((t, lag, v))
    groups = []
    for t, lag, s in hits:
        g = next((g for g in groups if abs(g[-1][1] - lag) < 0.12 and 0 < t - g[-1][0] <= 3), None)
        g.append((t, lag, s)) if g else groups.append([(t, lag, s)])
    groups = [g for g in groups if len(g) >= 3]
    print(f"Песня {dur:.2f} с" + (f", нужно {o.target:.2f} с, лишнее {dur - o.target:.2f} с" if o.target else ""))
    print("Повторы: любая точка из диапазона, вырезать от неё до точки + длина")
    cands = []
    for g in sorted(groups, key=lambda g: -np.mean([x[2] for x in g]))[:o.show]:
        lag, score = float(np.median([x[1] for x in g])), np.mean([x[2] for x in g])
        cands.append((g[0][0], g[-1][0], lag))
        print(f"  {g[0][0]:.0f}-{g[-1][0]:.0f} с, длина {lag:.2f} с, похожесть {score:.2f}")
    if o.target and cands:
        res = []
        for r in (1, 2, 3):
            for c in itertools.combinations(cands, r):
                c = sorted(c)
                if all(x[0] + x[2] <= y[1] for x, y in zip(c, c[1:])):
                    left = dur - sum(x[2] for x in c) - o.target
                    if -0.5 <= left <= 3:
                        res.append((abs(left - 0.8), len(c), c))
        print("Наборы вырезов под нужную длину (лишние 0-3 с уйдут в затухание):" if res else
              "Набора под эту длину нет: меняйте монтаж, вырезайте вступление или уводите песню в затухание")
        for d, _, c in sorted(res, key=lambda x: (x[1], x[0]))[:6]:
            print(f"  останется {dur - sum(x[2] for x in c):.2f} с: вырезать " +
                  " + ".join(f"{x[2]:.2f} с из места {x[0]:.0f}-{x[1]:.0f}" for x in c))


def align(x, a, b, reach=0.08):
    """Уточняет конец выреза b: ритм после b должен продолжать ритм до a."""
    h = SR // 1000
    e = np.array([np.abs(np.diff(x[i:i + h].mean(1))).sum() for i in range(0, len(x) - h, h)])
    on = np.maximum(0, np.diff(np.convolve(e, np.ones(8) / 8, "same"), prepend=0))
    on = np.convolve(on, np.hanning(15), "same")
    i, j = int(a * 1000), int(b * 1000)
    m, r = int(min(2500, i, len(on) - j - reach * 1000 - 1)), int(reach * 1000)
    if m < 500:
        return b, 0.0
    base = on[i - m:i + m]
    best = max(((similar(base[:, None], on[j + d - m:j + d + m][:, None]), d) for d in range(-r, r + 1)
                if len(on[j + d - m:j + d + m]) == len(base)), default=(0.0, 0))
    if best[0] < 0.3:
        return b, best[0]
    return b + best[1] / 1000, best[0]


def cut(o):
    x = load_audio(o.song)
    cuts = sorted(tuple(map(float, r.split(":"))) for r in o.remove)
    h = int(0.012 * SR)
    r = np.linspace(0, 1, 2 * h)[:, None]
    out, pos, at, prev = [], 0, 0, 0.0
    for a, b in cuts:
        if not (prev + 0.1 < a < b < len(x) / SR - 0.1):
            raise SystemExit(f"Вырез {a}:{b} пересекается с соседним или выходит за песню")
        b2, score = align(x, a, b)
        i, j = int(a * SR), int(b2 * SR)
        out += [x[pos:i - h], x[i - h:i + h] * (1 - r) + x[j - h:j + h] * r]
        at += i - pos if pos else i
        print(f"Склейка на {at / SR:.2f} с новой песни: вырезано {a:.3f}-{b2:.3f}, сдвиг {1000 * (b2 - b):+.0f} мс, "
              f"совпадение ритма {score:.2f}" + ("  <- слабое, послушать" if score < 0.3 else ""))
        pos, prev = j + h, b2
        at += h
    out.append(x[pos:])
    y = np.concatenate(out)
    print(f"После вырезов {len(y) / SR:.2f} с")
    if o.length:
        n = int(o.length * SR)
        lead = min(max(0, n - len(y)), int(o.max_lead * SR))
        y = np.concatenate([np.zeros((lead, 2)), y])
        if len(y) < n:
            print(f"ВНИМАНИЕ: песня короче ролика на {(n - len(y)) / SR:.2f} с, в конце будет тишина")
            y = np.pad(y, ((0, n - len(y)), (0, 0)))
        elif len(y) > n:
            print(f"Хвост {(len(y) - n) / SR:.2f} с обрезан затуханием: проверьте, что там нет слов")
        y = y[:n]
    k = int(o.fade * SR)
    if k:
        y[-k:] *= (np.cos(np.linspace(0, np.pi, k)) / 2 + 0.5)[:, None]
    save_audio(o.out, y)
    print(f"{o.out}: {len(y) / SR:.2f} с, {db(y):.1f} дБ. Обязательно прослушать каждую склейку")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = a.add_subparsers(dest="cmd", required=True)
    f = s.add_parser("find")
    f.add_argument("song")
    f.add_argument("--target", type=float, help="нужная длина, с")
    f.add_argument("--min", type=float, default=6)
    f.add_argument("--max", type=float, default=50)
    f.add_argument("--min-score", type=float, default=0.8)
    f.add_argument("--show", type=int, default=16, help="сколько повторов показать")
    c = s.add_parser("cut")
    c.add_argument("song")
    c.add_argument("--remove", action="append", required=True, metavar="ОТ:ДО")
    c.add_argument("--length", type=float)
    c.add_argument("--fade", type=float, default=1.3)
    c.add_argument("--max-lead", type=float, default=0.5, help="сколько тишины можно добавить в начало, с")
    c.add_argument("-o", "--out", required=True)
    o = a.parse_args()
    need_ffmpeg()
    find(o) if o.cmd == "find" else cut(o)


if __name__ == "__main__":
    main()
