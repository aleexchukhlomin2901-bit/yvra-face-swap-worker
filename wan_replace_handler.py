"""Кастомный handler для RunPod: запускает ComfyUI внутри готового образа
wlsdml1114/wan22:1.3 и прогоняет ОФИЦИАЛЬНЫЙ воркфлоу Wan 2.2 Animate (Mix/Replace).

Образ уже содержит ComfyUI, ноды WanVideoWrapper/KJNodes/SAM/DWPose и модели.
Мы не пересобираем образ — подменяем только команду запуска (dockerArgs).

Вход: source_image, target_video (base64/url/path), prompt, negative_prompt,
      fps, width, height, seed, cfg, steps, workflow ("replace"|"nosam")
Выход: {video_base64, size_bytes, yavg}
"""
import base64
import os
import re
import subprocess
import sys
import time
import urllib.request
import uuid

import runpod

COMFY_DIR = os.environ.get("COMFY_DIR", "/ComfyUI")
SERVER = "127.0.0.1"
PORT = "8188"
BASE = f"http://{SERVER}:{PORT}"
STARTUP_TIMEOUT = int(os.environ.get("COMFY_START_TIMEOUT", "420"))
JOB_TIMEOUT = int(os.environ.get("JOB_TIMEOUT_SECONDS", "1800"))
INPUT_DIR = os.path.join(COMFY_DIR, "input")
COMFY_LOG = "/tmp/comfyui.log"


def _download_or_decode(ref, suffix):
    if not isinstance(ref, str) or not ref:
        raise ValueError("missing input")
    if ref.startswith("http://") or ref.startswith("https://"):
        with urllib.request.urlopen(ref, timeout=120) as resp:
            data = resp.read()
    else:
        if ref.startswith("data:"):
            ref = ref.split(",", 1)[1]
        data = base64.b64decode(ref)
    if not data:
        raise ValueError("empty input")
    os.makedirs(INPUT_DIR, exist_ok=True)
    path = os.path.join(INPUT_DIR, f"{uuid.uuid4().hex}{suffix}")
    with open(path, "wb") as fh:
        fh.write(data)
    return os.path.basename(path)


def _http(method, url, data=None, timeout=30):
    import json
    import urllib.error
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, method=method)
    if body:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"http_{exc.code}: {detail[:900]}")


def _ensure_comfy():
    try:
        _http("GET", f"{BASE}/system_stats", timeout=3)
        return
    except Exception:
        pass
    log = open(COMFY_LOG, "ab")
    subprocess.Popen(
        [sys.executable, os.path.join(COMFY_DIR, "main.py"),
         "--listen", SERVER, "--port", PORT, "--disable-auto-launch"],
        cwd=COMFY_DIR, stdout=log, stderr=log,
    )
    started = time.time()
    while time.time() - started < STARTUP_TIMEOUT:
        try:
            _http("GET", f"{BASE}/system_stats", timeout=3)
            return
        except Exception:
            time.sleep(3)
    raise RuntimeError("comfyui_start_failed")


def _set(workflow, node, key, value):
    if node in workflow and isinstance(workflow[node].get("inputs"), dict):
        workflow[node]["inputs"][key] = value


def _build_workflow(job_input, image_name, video_name):
    import json
    which = (job_input.get("workflow") or "replace").lower()
    path = "/rh_wf_nosam.json" if which == "nosam" else "/rh_wf_api.json"
    if not os.path.exists(path):
        for candidate in ("/newWanAnimate_api.json", "/newWanAnimate_noSAM_api.json",
                          "/ComfyUI/newWanAnimate_api.json", "/app/newWanAnimate_api.json"):
            if os.path.exists(candidate):
                path = candidate
                break
    with open(path, "r") as fh:
        wf = json.load(fh)
    fps = int(job_input.get("fps") or 16)
    width = int(job_input.get("width") or 832)
    height = int(job_input.get("height") or 480)
    _set(wf, "57", "image", image_name)
    _set(wf, "63", "video", video_name)
    _set(wf, "63", "force_rate", fps)
    _set(wf, "30", "frame_rate", fps)
    _set(wf, "65", "positive_prompt", job_input.get("prompt") or "a person, realistic")
    _set(wf, "65", "negative_prompt", job_input.get("negative_prompt") or "blurry, low quality")
    _set(wf, "27", "seed", int(job_input.get("seed") or 12345))
    _set(wf, "27", "cfg", float(job_input.get("cfg") or 1.0))
    _set(wf, "27", "steps", int(job_input.get("steps") or 6))
    for node in ("62", "198", "64"):
        _set(wf, node, "width", width)
        _set(wf, node, "height", height)
    return wf


def _wait_result(prompt_id):
    started = time.time()
    while time.time() - started < JOB_TIMEOUT:
        hist = _http("GET", f"{BASE}/history/{prompt_id}", timeout=30)
        entry = hist.get(prompt_id) if isinstance(hist, dict) else None
        if entry and entry.get("outputs"):
            return entry["outputs"]
        time.sleep(4)
    raise RuntimeError("timeout")


def _yavg(path):
    try:
        probe = subprocess.run(
            ["ffmpeg", "-hide_banner", "-i", path, "-vf",
             "crop=iw/2:ih:iw/4:0,signalstats,metadata=print:key=lavfi.signalstats.YAVG",
             "-frames:v", "5", "-f", "null", "-"],
            capture_output=True, text=True, timeout=120,
        )
        m = re.search(r"YAVG=([0-9.]+)", probe.stderr or "")
        return round(float(m.group(1)), 2) if m else None
    except Exception:
        return None


def _diag():
    info = {}
    try:
        info["root"] = sorted(os.listdir("/"))[:150]
    except Exception as exc:  # noqa: BLE001
        info["root_err"] = str(exc)
    try:
        info["comfy_nodes"] = sorted(os.listdir(os.path.join(COMFY_DIR, "custom_nodes")))
    except Exception as exc:  # noqa: BLE001
        info["comfy_nodes_err"] = str(exc)
    found = []
    try:
        for dirpath, dirnames, filenames in os.walk("/"):
            if dirpath.count("/") > 3:
                dirnames[:] = []
                continue
            for fn in filenames:
                if fn.lower().endswith(".json") and "animate" in fn.lower():
                    found.append(os.path.join(dirpath, fn))
            if len(found) > 60:
                break
    except Exception as exc:  # noqa: BLE001
        info["walk_err"] = str(exc)
    info["workflows"] = found[:60]
    for path in ("/handler.py", "/entrypoint.sh"):
        try:
            with open(path, "r", errors="replace") as fh:
                info[path] = fh.read()[:1600]
        except Exception:
            pass
    return info


def handler(job):
    job_input = job.get("input") or {}
    if job_input.get("diag"):
        return {"diag": _diag()}
    try:
        _ensure_comfy()
        image_name = _download_or_decode(job_input.get("source_image"), ".png")
        video_name = _download_or_decode(job_input.get("target_video"), ".mp4")
        wf = _build_workflow(job_input, image_name, video_name)
        client_id = uuid.uuid4().hex
        queued = _http("POST", f"{BASE}/prompt", {"prompt": wf, "client_id": client_id}, timeout=60)
        prompt_id = queued.get("prompt_id")
        if not prompt_id:
            return {"error": "queue_failed", "detail": str(queued)[:300]}
        outputs = _wait_result(prompt_id)
        for node_out in outputs.values():
            for item in node_out.get("gifs", []) or []:
                fullpath = item.get("fullpath")
                if fullpath and os.path.exists(fullpath):
                    with open(fullpath, "rb") as fh:
                        data = fh.read()
                    return {"video_base64": base64.b64encode(data).decode("ascii"),
                            "size_bytes": len(data), "yavg": _yavg(fullpath),
                            "mime_type": "video/mp4",
                            "workflow": job_input.get("workflow", "replace")}
        return {"error": "no_output", "detail": str(outputs)[:300]}
    except Exception as exc:  # noqa: BLE001
        return {"error": "handler_error", "detail": str(exc)[:400]}


runpod.serverless.start({"handler": handler})

