# YVRA — серверный обработчик Face Swap (RunPod Serverless)

Этот образ обрабатывает **видео**: принимает фото лица и видео, возвращает видео с заменой лица.

## Состав
- `handler.py` — обработчик (формат входа/выхода описан в шапке файла).
- `Dockerfile` — база CUDA 12.4 + FaceFusion + CUDA-ускорение + клиент RunPod.
- `requirements.txt` — Python-зависимости обработчика.

## Формат входа (job["input"])
```json
{
  "source_image": "<base64 или https-ссылка на фото>",
  "target_video": "<base64 или https-ссылка на видео>",
  "face_swapper_model": "inswapper_128"
}
```

## Формат выхода
```json
{ "video_base64": "...", "mime_type": "video/mp4" }
```

## Сборка (через GitHub Actions)
1. Загрузите проект в свой GitHub-репозиторий.
2. В репозитории: Settings → Secrets and variables → Actions → добавьте:
   - `DOCKERHUB_USERNAME` — ваш логин Docker Hub;
   - `DOCKERHUB_TOKEN` — токен доступа Docker Hub (не пароль).
3. Вкладка Actions → «Build Face Swap worker image» → Run workflow.
4. Через ~15–25 минут образ появится в Docker Hub: `<login>/yvra-face-swap:latest`.

## Важно
- Это экспериментальная реализация. При первой сборке нужно проверить, что образ собирается и обрабатывает короткое видео.
- Модель `inswapper_128` имеет Non-Commercial лицензию — только для личного теста, не для продажи.
- Модели FaceFusion скачиваются при первом запуске контейнера (это добавляет время холодного старта).
