"""RunPod Serverless handler: Face Swap в ВИДЕО через FaceFusion.

Вход (job["input"]):
  source_image  — строка base64 или http(s)-ссылка на фото лица
  target_video  — строка base64 или http(s)-ссылка на видео
  face_swapper_model (необязательно) — по умолчанию inswapper_128

Выход:
  {"video_base64": "...", "mime_type": "video/mp4"} либо {"error": "..."}

Ограничение: экспериментальная реализация. Требует проверки при первой сборке образа.
"""
import base64
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

import runpod

FACEFUSION_DIR = os.environ.get("FACEFUSION_DIR", "/facefusion")
DEFAULT_MODEL = os.environ.get("FACE_SWAPPER_MODEL", "inswapper_128")
MAX_INPUT_BYTES = int(os.environ.get("MAX_INPUT_BYTES", str(60 * 1024 * 1024)))
JOB_TIMEOUT_SECONDS = int(os.environ.get("JOB_TIMEOUT_SECONDS", "900"))


def _download_or_decode(ref, suffix):
    if not isinstance(ref, str) or not ref:
        raise ValueError("missing input")
    if ref.startswith("http://") or ref.startswith("https://"):
        with urllib.request.urlopen(ref, timeout=60) as resp:
            data = resp.read(MAX_INPUT_BYTES + 1)
    else:
        if ref.startswith("data:"):
            ref = ref.split(",", 1)[1]
        data = base64.b64decode(ref)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("input too large")
    if not data:
        raise ValueError("empty input")
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return path


def handler(job):
    job_input = job.get("input") or {}
    workdir = tempfile.mkdtemp(prefix="yvra_face_swap_")
    source_path = None
    target_path = None
    try:
        source_path = _download_or_decode(job_input.get("source_image"), ".jpg")
        target_path = _download_or_decode(job_input.get("target_video"), ".mp4")
        output_path = os.path.join(workdir, "output.mp4")

        command = [
            sys.executable, "facefusion.py", "headless-run",
            "--source-paths", source_path,
            "--target-path", target_path,
            "--output-path", output_path,
            "--processors", "face_swapper",
            "--face-swapper-model", str(job_input.get("face_swapper_model") or DEFAULT_MODEL),
            "--execution-providers", "cuda",
            "--execution-thread-count", "1",
            # Явный H.264 + yuv420p: защита от «чёрного видео» при сборке из кадров.
            "--temp-frame-format", "png",
            "--output-video-encoder", "libx264",
            "--output-video-preset", "veryfast",
            "--output-video-quality", "90",
            "--log-level", "error",
        ]
        result = subprocess.run(
            command, cwd=FACEFUSION_DIR, capture_output=True, text=True, timeout=JOB_TIMEOUT_SECONDS
        )
        if result.returncode != 0 or not os.path.exists(output_path):
            return {"error": "face_swap_failed", "detail": (result.stderr or "")[-600:]}

        with open(output_path, "rb") as handle:
            video_bytes = handle.read()

        # Само-проверка: средняя яркость результата (YAVG). ~16 = чёрное, 60+ = есть картинка.
        yavg = None
        try:
            probe = subprocess.run(
                ["ffmpeg", "-hide_banner", "-i", output_path,
                 "-vf", "signalstats,metadata=print:key=lavfi.signalstats.YAVG",
                 "-frames:v", "5", "-f", "null", "-"],
                capture_output=True, text=True, timeout=60,
            )
            match = re.search(r"YAVG=([0-9.]+)", probe.stderr or "")
            if match:
                yavg = round(float(match.group(1)), 2)
        except Exception:  # noqa: BLE001
            yavg = None

        size_bytes = len(video_bytes)
        verdict = "OK" if (yavg is not None and yavg >= 40) else "BLACK_OR_EMPTY"
        if job_input.get("probe_only"):
            out = {"mime_type": "video/mp4", "size_bytes": size_bytes, "verdict": verdict}
            if yavg is not None:
                out["yavg"] = yavg
            return out

        result = {
            "video_base64": base64.b64encode(video_bytes).decode("ascii"),
            "mime_type": "video/mp4",
            "size_bytes": size_bytes,
        }
        if yavg is not None:
            result["yavg"] = yavg
        return result
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    except Exception as exc:  # noqa: BLE001 - return a safe message to the caller
        return {"error": "handler_error", "detail": str(exc)[:300]}
    finally:
        for path in (source_path, target_path):
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        shutil.rmtree(workdir, ignore_errors=True)


runpod.serverless.start({"handler": handler})
