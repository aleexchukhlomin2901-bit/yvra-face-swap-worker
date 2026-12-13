"""RunPod Serverless: Face Swap в ВИДЕО, покадровый пайплайн (обход видео-писателя FaceFusion).

ffmpeg режет видео на кадры -> insightface inswapper_128 меняет лицо на каждом кадре
-> ffmpeg собирает видео (libx264, yuv420p). Так мы не зависим от глючной сборки видео в FaceFusion.

Вход (job["input"]):
  source_image  base64 / data: / http(s) — фото лица
  target_video  base64 / data: / http(s) — видео
  device        "cuda" (по умолчанию) | "cpu"
  probe_only    bool — вернуть только метаданные (без base64)
"""
import base64
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request

import cv2
import insightface
import runpod
from insightface.app import FaceAnalysis

MODEL_DIR = os.environ.get("MODEL_DIR", "/models")
DET_SIZE = int(os.environ.get("DET_SIZE", "1024"))
MAX_INPUT_BYTES = int(os.environ.get("MAX_INPUT_BYTES", str(60 * 1024 * 1024)))
JOB_TIMEOUT = int(os.environ.get("JOB_TIMEOUT_SECONDS", "900"))
HANDLER_VERSION = "framebyframe-1"

_ANALYSER = None
_SWAPPER = None
_PROVIDERS = []


def _init_models(prefer="cuda"):
    global _ANALYSER, _SWAPPER, _PROVIDERS
    if _ANALYSER is not None and _SWAPPER is not None:
        return
    import onnxruntime as ort
    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"]
    if prefer == "cuda" and "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    _PROVIDERS = providers
    analyser = FaceAnalysis(name="buffalo_l", root=MODEL_DIR, providers=providers)
    analyser.prepare(ctx_id=0, det_size=(DET_SIZE, DET_SIZE))
    swapper = insightface.model_zoo.get_model(
        os.path.join(MODEL_DIR, "inswapper_128.onnx"), providers=providers
    )
    _ANALYSER, _SWAPPER = analyser, swapper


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


def _probe_fps(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate", "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True, timeout=60,
    )
    raw = (out.stdout or "").strip().splitlines()
    try:
        value = raw[0]
        if "/" in value:
            num, den = value.split("/")
            fps = float(num) / float(den) if float(den) else 30.0
        else:
            fps = float(value)
        return fps if fps > 0 else 30.0
    except Exception:  # noqa: BLE001
        return 30.0


def _yavg(path):
    try:
        probe = subprocess.run(
            ["ffmpeg", "-hide_banner", "-i", path,
             "-vf", "crop=iw/2:ih:iw/4:0,signalstats,metadata=print:key=lavfi.signalstats.YAVG",
             "-frames:v", "5", "-f", "null", "-"],
            capture_output=True, text=True, timeout=120,
        )
        match = re.search(r"YAVG=([0-9.]+)", probe.stderr or "")
        return round(float(match.group(1)), 2) if match else None
    except Exception:  # noqa: BLE001
        return None


def _select_faces(faces, shape, mode, index):
    """Выбирает, какие лица менять. many/all — все; largest/smallest/center/index — одно."""
    faces = list(faces)
    if not faces:
        return []
    if mode in ("all", "many"):
        return faces
    area = lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])  # noqa: E731
    if mode == "smallest":
        return [min(faces, key=area)]
    if mode == "center":
        height, width = shape[:2]
        cx, cy = width / 2.0, height / 2.0

        def distance(f):
            fx = (f.bbox[0] + f.bbox[2]) / 2.0
            fy = (f.bbox[1] + f.bbox[3]) / 2.0
            return (fx - cx) ** 2 + (fy - cy) ** 2

        return [min(faces, key=distance)]
    if mode in ("index", "left", "right"):
        ordered = sorted(faces, key=lambda f: f.bbox[0])
        if mode == "right":
            ordered = ordered[::-1]
        if 0 <= index < len(ordered):
            return [ordered[index]]
        return [ordered[0]]
    # default: largest (самое близкое/крупное лицо)
    return [max(faces, key=area)]


def _face_center(face):
    return ((face.bbox[0] + face.bbox[2]) / 2.0, (face.bbox[1] + face.bbox[3]) / 2.0)


def _face_area(face):
    return max(1.0, (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))


def handler(job):
    job_input = job.get("input") or {}
    workdir = tempfile.mkdtemp(prefix="yvra_ff_")
    source_path = target_path = None
    try:
        _init_models((job_input.get("device") or "cuda").lower())
        target_mode = (job_input.get("target_mode") or "track").lower()
        target_index = int(job_input.get("target_index") or 0)
        source_path = _download_or_decode(job_input.get("source_image"), ".jpg")
        target_path = _download_or_decode(job_input.get("target_video"), ".mp4")

        src = cv2.imread(source_path)
        if src is None:
            return {"error": "bad_source_image", "handler_version": HANDLER_VERSION}
        src_faces = _ANALYSER.get(src)
        if not src_faces:
            return {"error": "no_face_in_source", "handler_version": HANDLER_VERSION}
        source_face = max(src_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

        fps = _probe_fps(target_path)
        frames_dir = os.path.join(workdir, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        extract = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", target_path,
             "-vsync", "0", os.path.join(frames_dir, "%06d.png")],
            capture_output=True, text=True, timeout=JOB_TIMEOUT,
        )
        if extract.returncode != 0:
            return {"error": "extract_failed", "detail": (extract.stderr or "")[-400:]}
        frames = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
        if not frames:
            return {"error": "no_frames", "handler_version": HANDLER_VERSION}

        swapped = 0
        tracked = None
        for name in frames:
            path = os.path.join(frames_dir, name)
            img = cv2.imread(path)
            if img is None:
                continue
            faces = list(_ANALYSER.get(img))
            chosen = None
            if faces:
                if target_mode == "track":
                    height, width = img.shape[:2]
                    diag = (width * width + height * height) ** 0.5
                    if tracked is None:
                        chosen = max(faces, key=_face_area)
                    else:
                        best, best_cost, best_dist = None, 1e9, 1e9
                        for face in faces:
                            cx, cy = _face_center(face)
                            area = _face_area(face)
                            dist = (((cx - tracked[0]) ** 2 + (cy - tracked[1]) ** 2) ** 0.5) / diag
                            size_diff = abs(area ** 0.5 - tracked[2] ** 0.5) / max(area ** 0.5, tracked[2] ** 0.5)
                            cost = dist + 0.5 * size_diff
                            if cost < best_cost:
                                best, best_cost, best_dist = face, cost, dist
                        if best is not None and best_dist <= 0.35:
                            chosen = best
                    if chosen is not None:
                        tracked = (*_face_center(chosen), _face_area(chosen))
                else:
                    selected = _select_faces(faces, img.shape, target_mode, target_index)
                    chosen = selected[0] if selected else None
            if chosen is not None:
                img = _SWAPPER.get(img, chosen, source_face, paste_back=True)
                swapped += 1
            cv2.imwrite(path, img)

        pattern = os.path.join(frames_dir, "%06d.png")
        output_path = os.path.join(workdir, "output.mp4")
        base_cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-framerate", str(fps), "-i", pattern, "-i", target_path,
                    "-map", "0:v:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-preset", "veryfast", "-crf", "20", "-shortest"]
        assemble = subprocess.run(
            base_cmd + ["-map", "1:a:0?", "-c:a", "aac", output_path],
            capture_output=True, text=True, timeout=JOB_TIMEOUT,
        )
        if assemble.returncode != 0:
            assemble = subprocess.run(base_cmd + ["-an", output_path],
                                      capture_output=True, text=True, timeout=JOB_TIMEOUT)
        if assemble.returncode != 0:
            return {"error": "assemble_failed", "detail": (assemble.stderr or "")[-400:]}

        with open(output_path, "rb") as handle:
            video_bytes = handle.read()
        yavg = _yavg(output_path)
        verdict = "OK" if (yavg is not None and yavg >= 40) else "BLACK_OR_EMPTY"
        meta = {"mime_type": "video/mp4", "size_bytes": len(video_bytes),
                "verdict": verdict, "swapped_faces": swapped, "frames": len(frames),
                "target_mode": target_mode, "providers": _PROVIDERS,
                "handler_version": HANDLER_VERSION}
        if yavg is not None:
            meta["yavg"] = yavg
        if job_input.get("probe_only"):
            return meta
        result = dict(meta)
        result["video_base64"] = base64.b64encode(video_bytes).decode("ascii")
        return result
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "handler_version": HANDLER_VERSION}
    except Exception as exc:  # noqa: BLE001
        return {"error": "handler_error", "detail": str(exc)[:300],
                "handler_version": HANDLER_VERSION}
    finally:
        for path in (source_path, target_path):
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        shutil.rmtree(workdir, ignore_errors=True)


runpod.serverless.start({"handler": handler})

