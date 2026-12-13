"""Скачивание моделей на этапе сборки образа.

- inswapper_128.onnx — модель замены лица (insightface).
- buffalo_l         — модель детекции/анализа лиц (insightface FaceAnalysis).

Кладём так, чтобы FaceAnalysis(root=MODEL_DIR, name="buffalo_l") их нашёл:
  {MODEL_DIR}/models/buffalo_l/*.onnx
  {MODEL_DIR}/inswapper_128.onnx
"""
import os
import urllib.request
import zipfile

MODEL_DIR = os.environ.get("MODEL_DIR", "/models")
INswapper_URL = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"


def download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print("already exists:", path)
        return
    print("downloading:", url)
    urllib.request.urlretrieve(url, path)
    print("saved:", path, os.path.getsize(path), "bytes")


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    download(INswapper_URL, os.path.join(MODEL_DIR, "inswapper_128.onnx"))

    models_dir = os.path.join(MODEL_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    buffalo_dir = os.path.join(models_dir, "buffalo_l")
    if not (os.path.isdir(buffalo_dir) and os.listdir(buffalo_dir)):
        zip_path = os.path.join(MODEL_DIR, "buffalo_l.zip")
        download(BUFFALO_URL, zip_path)
        os.makedirs(buffalo_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(buffalo_dir)
        os.remove(zip_path)
        print("extracted buffalo_l ->", buffalo_dir)
    else:
        print("buffalo_l already present")


if __name__ == "__main__":
    main()
