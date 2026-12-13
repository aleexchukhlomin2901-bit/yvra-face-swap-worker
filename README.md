# YVRA Face Swap Worker (покадровый)

RunPod Serverless worker для замены лица в **видео**. Реализован **покадрово**, чтобы обойти глючный видео-писатель FaceFusion (он отдавал чёрное видео).

## Как работает

1. `ffmpeg` извлекает кадры из целевого видео (`-fps_mode passthrough`).
2. Детекция лица — `insightface` `buffalo_l`.
3. Замена лица на каждом кадре — `inswapper_128.onnx` (`paste_back=True`).
4. `ffmpeg` собирает видео обратно: `-c:v libx264 -pix_fmt yuv420p` (+ аудио из оригинала).
5. Само-проверка: `yavg` (средняя яркость). `< 40` = `BLACK_OR_EMPTY`, иначе `OK`.

## Вход (job["input"])

| Поле | Обязательно | Описание |
|---|---|---|
| `source_image` | да | фото лица: base64 / `data:` / http(s) |
| `target_video` | да | видео: base64 / `data:` / http(s) |
| `device` | нет | `cuda` (по умолчанию) или `cpu` |
| `target_mode` | нет | `track` (по умолчанию — следит за одним лицом), `largest`, `all`, `smallest`, `center`, `index`/`left`/`right` |
| `target_index` | нет | индекс лица слева-направо для режима `index` (по умолчанию 0) |
| `probe_only` | нет | `true` — вернуть только метаданные (без base64) |

## Выход

- `probe_only=true`: `{verdict, yavg, size_bytes, swapped_faces, frames, providers, handler_version}`
- иначе: те же поля + `video_base64` (MP4).

## Сборка

Собирается в GitHub Actions (`github-build/build.yml`) в GHCR:
- `ghcr.io/<owner>/yvra-face-swap:latest`
- `ghcr.io/<owner>/yvra-face-swap:v2`

## Модели

Скачиваются на этапе сборки (`download_models.py`): `inswapper_128.onnx` + `buffalo_l`.
Лицензия `inswapper_128` — Non-Commercial (см. `FACE_SWAP_IMPLEMENTATION.md`).

## Заметки

- GPU-провайдер берётся автоматически, при отсутствии CUDA — CPU.
- Если `no_face_in_source` — фото без лица; `extract_failed`/`assemble_failed` — проблема с ffmpeg/входным файлом.
