"""Общие функции: ffmpeg, чтение кадров и звука."""
import json
import shutil
import subprocess
import sys

import numpy as np

SR = 48000


def need_ffmpeg():
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"Не найден {tool}. Поставьте ffmpeg и добавьте его в PATH.")


def run(cmd):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode:
        sys.exit("Ошибка: " + " ".join(map(str, cmd[:6])) + " ...\n" + r.stderr.decode(errors="replace")[-1500:])
    return r


def probe(path):
    r = run(["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_type,width,height,avg_frame_rate,nb_frames:format=duration", "-of", "json", path])
    d = json.loads(r.stdout)
    out = {"duration": float(d["format"].get("duration", 0)), "audio": False, "video": False}
    for s in d["streams"]:
        if s["codec_type"] == "audio":
            out["audio"] = True
        elif s["codec_type"] == "video" and not out["video"]:
            a, b = s["avg_frame_rate"].split("/")
            fps = float(a) / float(b) if float(b) else 0.0
            n = s.get("nb_frames")
            out.update(video=True, width=s["width"], height=s["height"], fps=fps,
                       frames=int(n) if n and n.isdigit() else int(round(out["duration"] * fps)))
    return out


def frames(path, width, start=0, end=None, step=1):
    """Возвращает (номера кадров, массив N x H x W x 3). end не включается."""
    p = probe(path)
    end = p["frames"] if end is None else min(end, p["frames"])
    height = int(round(p["height"] * width / p["width"] / 2)) * 2
    vf = f"select='between(n,{start},{end - 1})*not(mod(n-{start},{step}))',scale={width}:{height}"
    r = run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vf", vf, "-fps_mode", "passthrough",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    a = np.frombuffer(r.stdout, np.uint8).reshape(-1, height, width, 3)
    return list(range(start, end, step))[:len(a)], a


def load_audio(path, sr=SR):
    r = run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"])
    return np.frombuffer(r.stdout, np.float32).reshape(-1, 2).astype(np.float64)


def save_audio(path, x, sr=SR):
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "-",
                        "-c:a", "pcm_s24le", path], input=x.astype(np.float32).tobytes(), capture_output=True)
    if p.returncode:
        sys.exit(p.stderr.decode(errors="replace")[-800:])


def db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9) if len(x) else -180.0
