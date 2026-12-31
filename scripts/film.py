"""Сборка ролика по монтажному листу и перенос звука на новый монтаж.

python film.py build project.json out.mp4
python film.py resync old.json new.json --out sound/v2      звук старого монтажа под новый

project.json (кадры источника, out не включается):
{
  "fps": 24, "size": [1280, 720],
  "clips": [{"file": "clips/01.mp4", "in": 0, "out": 313},
            {"file": "clips/02.mp4", "in": 26, "out": 94, "fade": 10}],
  "audio": [{"file": "sound/background.wav", "gain_db": -6, "role": "background"},
            {"file": "sound/voices.wav"},
            {"file": "sound/song.wav", "duck_under": "sound/voices.wav", "duck_db": -3.5}]
}
fade - наплыв из предыдущего клипа, в кадрах; ролик от него короче на столько же.
Пути считаются от папки project.json.
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from common import SR, db, load_audio, need_ffmpeg, probe, save_audio


def load(path):
    with open(path, encoding="utf-8") as f:
        p = json.load(f)
    p["_dir"] = os.path.dirname(os.path.abspath(path))
    pos = 0
    for i, c in enumerate(p["clips"]):
        n = probe(full(p, c["file"]))["frames"]
        c.setdefault("in", 0)
        c["out"] = n if c.get("out") is None else c["out"]
        if not 0 <= c["in"] < c["out"] <= n:
            sys.exit(f"{c['file']}: диапазон {c['in']}-{c['out']} вне клипа (0-{n})")
        c["fade"] = c.get("fade", 0) if i else 0
        c["at"] = pos - c["fade"]
        pos = c["at"] + c["out"] - c["in"]
    p["frames"] = pos
    return p


def full(p, f):
    return f if os.path.isabs(f) else os.path.join(p["_dir"], f)


def video(p, out):
    w, h = p["size"]
    size = w * h * 3
    enc = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{w}x{h}", "-r", str(p["fps"]), "-i", "-", "-c:v", "libx264", "-crf",
                            str(p.get("crf", 17)), "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    tail, total = [], 0
    for i, c in enumerate(p["clips"]):
        after = p["clips"][i + 1]["fade"] if i + 1 < len(p["clips"]) else 0
        length = c["out"] - c["in"]
        if c["fade"] + after > length:
            sys.exit(f"{c['file']}: наплывы длиннее самого клипа")
        vf = (f"select='between(n,{c['in']},{c['out'] - 1})',scale={w}:{h}:force_original_aspect_ratio=decrease,"
              f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1")
        dec = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", full(p, c["file"]), "-vf", vf, "-fps_mode",
                                "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        keep = []
        for k in range(length):
            b = dec.stdout.read(size)
            if len(b) < size:
                sys.exit(f"{c['file']}: кончились кадры на {c['in'] + k}")
            if k < c["fade"]:
                t = (k + 1) / (c["fade"] + 1)
                a0, a1 = (np.frombuffer(x, np.uint8).astype(np.float32) for x in (tail[k], b))
                b = (a0 * (1 - t) + a1 * t).astype(np.uint8).tobytes()
            if k >= length - after:
                keep.append(b)
            else:
                enc.stdin.write(b)
                total += 1
        dec.stdout.close()
        dec.wait()
        tail = keep
    enc.stdin.close()
    if enc.wait():
        sys.exit("ffmpeg не смог записать видео")
    return total


def smooth(x, n):
    k = np.hanning(max(3, n))
    return np.convolve(x, k / k.sum(), "same")


def activity(x):
    """Где в дорожке есть звук: 0..1 с шагом 10 мс, с плавными краями."""
    h = SR // 100
    e = np.array([np.sqrt(np.mean(x[i:i + h] ** 2)) for i in range(0, len(x), h)])
    return np.clip(smooth((smooth(e, 12) > 10 ** (-40 / 20)).astype(float), 50) * 1.3, 0, 1)


def mix(p):
    n = int(round(p["frames"] / p["fps"] * SR))
    total = np.zeros((n, 2))
    for t in p.get("audio", []):
        x = load_audio(full(p, t["file"]))
        if abs(len(x) - n) > SR / p["fps"]:
            print(f"ВНИМАНИЕ: {t['file']} длиной {len(x) / SR:.2f} с, а ролик {n / SR:.2f} с. "
                  "После правки монтажа звук надо перенести: film.py resync")
        x = np.pad(x[:n], ((0, max(0, n - len(x))), (0, 0)))
        g = np.full(n, float(t.get("gain_db", 0)))
        if t.get("duck_under"):
            v = load_audio(full(p, t["duck_under"]))[:n]
            act = activity(np.pad(v, ((0, n - len(v)), (0, 0))))
            g += float(t.get("duck_db", -3.5)) * np.interp(np.arange(n) / SR * 100, np.arange(len(act)), act)
        total += x * (10 ** (g / 20))[:, None]
    peak = 20 * np.log10(np.abs(total).max() + 1e-9)
    if peak > -1:
        total *= 10 ** ((-1 - peak) / 20)
        print(f"Пик был {peak:.1f} дБ, весь микс убавлен на {peak + 1:.1f} дБ")
    return total


def build(o):
    p = load(o.project)
    tmp = tempfile.mkdtemp()
    v, a = os.path.join(tmp, "v.mp4"), os.path.join(tmp, "a.wav")
    n = video(p, v)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", v]
    if p.get("audio"):
        save_audio(a, mix(p))
        cmd += ["-i", a, "-c:a", "aac", "-b:a", "256k"]
    subprocess.run(cmd + ["-c:v", "copy", "-movflags", "+faststart", o.out], check=True)
    print(f"{o.out}: {n} кадров, {n / p['fps']:.2f} с")
    for c in p["clips"]:
        print(f"  {c['at'] / p['fps']:7.2f} с  {c['file']}  {c['in']}-{c['out']}")


def pieces(old, new):
    """Куски нового монтажа: (начало в новом, начало в старом или None, длина), в кадрах."""
    out = []
    used = 0
    for c in new["clips"]:
        k = c["in"]
        while k < c["out"]:
            cand = []
            for o in old["clips"]:
                if o["file"] == c["file"] and o["out"] > k:
                    s = max(k, o["in"])
                    if s < c["out"]:
                        cand.append((s, abs(o["at"] + s - o["in"] - used), o))
            if not cand:
                out.append([c["at"] + k - c["in"], None, c["out"] - k])
                break
            s, _, o = min(cand, key=lambda q: q[:2])
            if s > k:
                out.append([c["at"] + k - c["in"], None, s - k])
            e = min(c["out"], o["out"])
            used = o["at"] + s - o["in"]
            out.append([c["at"] + s - c["in"], used, e - s])
            used += e - s
            k = e
    joined = []
    for q in out:
        if joined and q[1] is not None and joined[-1][1] is not None \
                and joined[-1][0] - joined[-1][1] == q[0] - q[1] and joined[-1][0] + joined[-1][2] >= q[0]:
            joined[-1][2] = q[0] + q[2] - joined[-1][0]
        else:
            joined.append(q)
    return joined


def resync(o):
    old, new = load(o.old), load(o.new)
    if old["fps"] != new["fps"]:
        sys.exit("У монтажей разный fps")
    fps = new["fps"]
    cut = pieces(old, new)
    os.makedirs(o.out, exist_ok=True)
    n = int(round(new["frames"] / fps * SR))
    result = copy.deepcopy([t for t in old.get("audio", [])])
    for t in result:
        if t.get("role") == "song":
            print(f"{t['file']}: песню по кускам не режу, подгоните её через song.py")
            continue
        x = load_audio(full(old, t["file"]))
        half = int((0.25 if t.get("role") == "background" else 0.005) * SR)
        y = np.zeros((n, 2))
        for i, (a, b, length) in enumerate(cut):
            if b is None:
                continue
            a0, b0, m = (int(round(v / fps * SR)) for v in (a, b, length))
            left = half if i and b0 >= half else 0
            right = half if i + 1 < len(cut) else 0
            s = x[b0 - left:b0 + m + right].copy()
            if left:
                s[:2 * half] *= np.sqrt(np.linspace(0, 1, 2 * half))[:len(s), None]
            if right and len(s) >= 2 * half:
                s[-2 * half:] *= np.sqrt(np.linspace(1, 0, 2 * half))[:, None]
            s = s[:max(0, n - a0 + left)]
            y[a0 - left:a0 - left + len(s)] += s
        t["file"] = os.path.abspath(os.path.join(o.out, os.path.basename(t["file"])))
        save_audio(t["file"], y)
        print(f"{t['file']}: {n / SR:.2f} с")
    for t in result:
        if t.get("duck_under"):
            t["duck_under"] = os.path.abspath(os.path.join(o.out, os.path.basename(t["duck_under"])))
    print("Стыки, которые надо проверить глазами и на слух:")
    for i, (a, b, length) in enumerate(cut):
        if b is None:
            print(f"  {a / fps:.2f}-{(a + length) / fps:.2f} с: в старом монтаже этого куска не было, звук здесь пустой")
        elif i:
            print(f"  {a / fps:.2f} с: склейка, хвосты шагов, всплесков и голосов могли обрезаться")
    path = os.path.join(o.out, "audio.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Список дорожек для нового project.json: {path}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = a.add_subparsers(dest="cmd", required=True)
    b = s.add_parser("build")
    b.add_argument("project")
    b.add_argument("out")
    r = s.add_parser("resync")
    r.add_argument("old")
    r.add_argument("new")
    r.add_argument("--out", required=True)
    o = a.parse_args()
    need_ffmpeg()
    build(o) if o.cmd == "build" else resync(o)


if __name__ == "__main__":
    main()
