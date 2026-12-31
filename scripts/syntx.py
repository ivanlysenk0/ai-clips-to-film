"""Генерация видео через SYNTX.AI (MCP по ключу) с защитой от лишних трат.

python syntx.py balance
python syntx.py params kling_4_keyframes
python syntx.py price job.json                      бесплатно
python syntx.py run job.json --max-cost 19.2        тратит токены, один раз на job.json
python syntx.py wait job.json                       дождаться и скачать, повторно не платит

job.json:
{"model": "kling_4_keyframes", "prompt": "...", "first_frame": "start.jpg", "last_frame": "end.jpg",
 "settings": {"mode": "standart", "video_duration": 3, "native_audio": false, "version": "4.0"},
 "out": "gen/shot.mp4"}

Ключ: переменная SYNTX_API_KEY или файл, путь к которому в SYNTX_KEY_FILE. В чат и в репозиторий ключ не класть.
"""
import argparse
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request

URL = "https://api.syntx.ai/api/mcp"


def key():
    k = os.environ.get("SYNTX_API_KEY", "").strip()
    f = os.environ.get("SYNTX_KEY_FILE")
    if not k and f:
        with open(os.path.expanduser(f), encoding="utf-8") as h:
            k = h.read().strip()
    if not k:
        sys.exit("Нет ключа. Создать: syntx.ai, профиль, раздел MCP, вкладка Cursor и другие клиенты. "
                 "Затем задать SYNTX_API_KEY или SYNTX_KEY_FILE.")
    return k


def call(tool, args=None, timeout=90):
    k = key()
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args or {}}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {
        "Authorization": "Bearer " + k, "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream", "User-Agent": "ai-clips-to-film/1.0"})
    try:
        s = urllib.request.urlopen(req, timeout=timeout).read().decode()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: " + e.read().decode(errors="replace")[:400].replace(k, "***"))
    if s.lstrip().startswith(("event:", "data:")):
        s = [x[5:] for x in s.splitlines() if x.startswith("data:")][-1]
    d = json.loads(s)
    if "error" in d:
        raise RuntimeError(json.dumps(d["error"], ensure_ascii=False)[:400])
    r = d["result"]
    text = (r.get("content") or [{}])[0].get("text", "")
    if r.get("isError"):
        raise RuntimeError(text[:600])
    if r.get("structuredContent"):
        return r["structuredContent"]
    try:
        return json.loads(text)
    except ValueError:
        return {"text": text}


def upload(path):
    u = call("create_upload", {"filename": os.path.basename(path)})
    with open(path, "rb") as f:
        data = f.read()
    typ = mimetypes.guess_type(path)[0] or "application/octet-stream"
    urllib.request.urlopen(urllib.request.Request(u["upload_url"], data, {"Content-Type": typ}, method="PUT"), timeout=180)
    for _ in range(20):
        q = call("get_upload", {"upload_id": u["upload_id"]})
        if q.get("status") == "completed":
            return q["url"]
        time.sleep(2)
    sys.exit(f"{path}: загрузка не завершилась")


def job(path):
    with open(path, encoding="utf-8") as f:
        j = json.load(f)
    j["_dir"] = os.path.dirname(os.path.abspath(path))
    fr = [("first_frame", j.get("first_frame"))] + [("middle_frame", m) for m in j.get("middle_frames", [])] + \
         [("last_frame", j.get("last_frame"))]
    j["_frames"] = [(t, os.path.join(j["_dir"], p)) for t, p in fr if p]
    for _, p in j["_frames"]:
        if not os.path.exists(p):
            sys.exit(f"Нет картинки {p}")
    return j


def price(j, urls=None):
    s = dict(j["settings"])
    if j["_frames"]:
        s["file_urls"] = [{"type": t, "url": u} for (t, _), u in
                          zip(j["_frames"], urls or ["https://example.com/frame.jpg"] * len(j["_frames"]))]
    c = call("estimate_cost", {"model": j["model"], "settings": s})
    if c.get("cost_credits") is None:
        sys.exit("Цена не получена: " + json.dumps(c, ensure_ascii=False)[:400])
    return float(c["cost_credits"]), s


def state_path(path):
    return path + ".state.json"


def save(path, d):
    with open(state_path(path), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


def run(o):
    if os.path.exists(state_path(o.job)):
        sys.exit(f"Этот job уже запускали, повтор спишет токены ещё раз. Забрать результат: wait {o.job}. "
                 "Для новой попытки нужен новый job.json и новое согласие владельца токенов.")
    j = job(o.job)
    if len(j["_frames"]) > 2 and not o.many_frames:
        sys.exit(f"Опорных картинок {len(j['_frames'])}. Модель обязана пройти через каждую и дорисовывает лишнее, "
                 "если фон на них не совпадает. Оставьте 1-2 или подтвердите --many-frames.")
    c, _ = price(j)
    if c > o.max_cost:
        sys.exit(f"Цена {c} выше согласованной {o.max_cost}. Ничего не запущено.")
    urls = [upload(p) for _, p in j["_frames"]]
    c, s = price(j, urls)
    before = call("get_balance").get("balance_credits")
    if c > o.max_cost or (before is not None and before < c):
        sys.exit(f"Цена {c}, согласовано {o.max_cost}, баланс {before}. Ничего не запущено.")
    save(o.job, {"status": "launching", "cost": c, "balance_before": before})
    g = call("generate_video", {"model": j["model"], "prompt": j["prompt"], "settings": s}, 180)
    save(o.job, {**g, "cost": c, "balance_before": before})
    print(f"Запущено за {c}, баланс был {before}. Дальше: wait {o.job}")


def wait(o):
    try:
        with open(state_path(o.job), encoding="utf-8") as f:
            st = json.load(f)
    except FileNotFoundError:
        sys.exit("Этот job ещё не запускали")
    if not st.get("generation_id"):
        sys.exit("Запуск оборвался до получения номера. Не запускайте снова: проверьте историю и баланс на сайте.")
    j, t = job(o.job), time.time()
    r = {}
    while time.time() - t < o.minutes * 60:
        try:
            r = call("get_generation", {"generation_id": st["generation_id"], "wait_seconds": 25})
        except (RuntimeError, OSError) as e:
            print("Сбой связи, жду дальше:", str(e)[:120])
            time.sleep(5)
            continue
        if r.get("status") in ("completed", "failed"):
            break
        time.sleep(3)
    save(o.job, {**st, **r})
    if r.get("status") != "completed":
        sys.exit(f"Статус: {r.get('status')}. Генерация бывает дольше 7 минут, просто повторите wait.")
    out = os.path.join(j["_dir"], j["out"])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    req = urllib.request.Request(r["outputs"][0]["url"], headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as h, open(out, "wb") as f:
        f.write(h.read())
    print(f"{out}. Баланс {call('get_balance').get('balance_credits')}. "
          "Теперь посмотреть подряд: sheet.py и check.py, и только потом показывать.")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = a.add_subparsers(dest="cmd", required=True)
    s.add_parser("balance")
    s.add_parser("models")
    s.add_parser("params").add_argument("model")
    s.add_parser("price").add_argument("job")
    r = s.add_parser("run")
    r.add_argument("job")
    r.add_argument("--max-cost", type=float, required=True, help="сумма, на которую согласился владелец токенов")
    r.add_argument("--many-frames", action="store_true")
    w = s.add_parser("wait")
    w.add_argument("job")
    w.add_argument("--minutes", type=float, default=9)
    o = a.parse_args()
    try:
        if o.cmd == "balance":
            print(call("get_balance"))
        elif o.cmd == "models":
            print(json.dumps(call("list_models", {"kind": "video"}), ensure_ascii=False, indent=1))
        elif o.cmd == "params":
            print(json.dumps(call("get_model_parameters", {"model": o.model}), ensure_ascii=False, indent=1))
        elif o.cmd == "price":
            j = job(o.job)
            print(f"Цена {price(j)[0]}, баланс {call('get_balance').get('balance_credits')}, картинок {len(j['_frames'])}")
        else:
            run(o) if o.cmd == "run" else wait(o)
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
