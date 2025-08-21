# TikTok Video Analysis Platform

### Overview

Backend service to upload TikTok videos and run asynchronous, multimodal analysis. It provides:
- **Video upload/management** (REST API)
- **Async AI analysis** with Celery (YOLO, BLIP, CLIP, Whisper, Demucs, Shazam, GPT-4o)
- **Result storage and retrieval** as JSON
- **Status tracking** for each video: `pending` → `processing` → `done/failed`

---

### Architecture
- **Backend**: Django + Django REST Framework
- **Queue**: Celery with Redis
- **DB**: PostgreSQL
- **GPU**: Optional via NVIDIA CUDA (CPU fallback supported)
- **Media**: ffmpeg, librosa, OpenCV, PIL
- **Deploy**: Docker/Docker Compose

---

## Services (Docker Compose)
The stack includes:
- `postgres`: PostgreSQL 15
- `redis`: Redis 7 (Celery broker/result backend)
- `celery`: Celery worker (uses `--pool=solo --concurrency=1`)
- `tiktok-analyzer`: Dev container with Jupyter. You will run Django server inside it.

Ports:
- 8000 → Django (you start it manually inside the container)
- 8888 → Jupyter Notebook

---

## Quick Start (Docker)
1) Build and start stack
```bash
docker compose up -d --build
```

2) Run DB migrations (first time)
```bash
docker compose exec tiktok-video-analyzer python manage.py migrate
```

3) Start Django server
```bash
docker compose exec tiktok-video-analyzer python manage.py runserver 0.0.0.0:8000
```

4) Verify API
```
http://localhost:8000/api/
```

Notes
- The Celery worker runs in the `celery` service automatically.
- GPU: Compose reserves 1 GPU for both `celery` and `tiktok-analyzer`. If you do not have a GPU, remove the `deploy.resources.reservations.devices` blocks or set `CUDA_VISIBLE_DEVICES=`.

---

## Environment Variables
You can provide variables via Docker Compose env entries or a `.env` file (loaded by settings).

Recommended `.env` (example):
```dotenv
# Django
DJANGO_SETTINGS_MODULE=tiktok_api.settings.development
SECRET_KEY=change-me
DEBUG=True
ALLOWED_HOSTS=*

# Database
POSTGRES_DB=tiktok_db
POSTGRES_USER=tiktok_user
POSTGRES_PASSWORD=tiktok_password
POSTGRES_HOST=postgres
POSTGRES_PORT=5432

# Celery / Redis
CELERY_BROKER_URL=redis://redis:6379/0
CELERY_RESULT_BACKEND=redis://redis:6379/0

# Feature extractor / OpenAI
OPENAI_API_KEY=your_openai_key

# Optional
CUDA_VISIBLE_DEVICES=0
YOLO_CONFIG_DIR=/tmp/ultralytics
```

Important
- Do not hardcode secrets in source code. Prefer environment variables.
- If a credential was accidentally committed earlier, rotate it and remove it from the repo history.

---

## Manual Setup (without Docker)
Prerequisites: Python 3.8+, ffmpeg, libsndfile, PostgreSQL, Redis

```bash
python -m venv .venv && . .venv/Scripts/activate  # Windows PowerShell
pip install --upgrade pip
pip install -r requirements.txt

# Configure your environment variables (see .env example above)

python manage.py migrate
celery -A tiktok_api worker --loglevel=info --pool=solo --concurrency=1
python manage.py runserver 0.0.0.0:8000
```

---

## API Endpoints

### Video (`/api/videos/`)
| Method | Endpoint             | Description                    |
|--------|----------------------|--------------------------------|
| POST   | `/api/videos/`       | Upload a new video (multipart) |
| GET    | `/api/videos/`       | List videos                    |
| GET    | `/api/videos/{id}/`  | Retrieve one video             |
| DELETE | `/api/videos/{id}/`  | Delete a video                 |

Example: Upload
```bash
curl -X POST http://localhost:8000/api/videos/ \
  -F "title=Test Video" \
  -F "file=@/path/to/video.mp4"
```

### Analysis Result (`/api/analysis/`)
| Method | Endpoint                       | Description                     |
|--------|--------------------------------|---------------------------------|
| GET    | `/api/analysis/`               | List analysis results           |
| GET    | `/api/analysis/{id}/`          | Retrieve one analysis result    |
| GET    | `/api/analysis/{id}/download/` | Download analysis result (JSON) |

---

## Analysis Workflow
1) Upload video → creates `Video(status=pending)`
2) `perform_create` enqueues `analyze_video_task(video_id)`
3) Celery updates status to `processing`, runs feature extraction and GPT-4o analysis
4) On success, creates `AnalysisResult` and sets video `status=done`; else `failed`

Key task: `tiktok_api/apps/analysis/tasks.py` → `analyze_video_task`

Result files (if enabled) are written under `media/analysis_results/{video_id}`.

---

## Configuration

Primary config lives in:
- Django settings: `tiktok_api/settings/base.py` (`TIKTOK_CONFIG`)
- YAML file: `tiktok_api/apps/analysis/feature_extractor/config/config.yml`

What you can tweak:
- Processing parallelism and batch sizes
- Audio/visual/multimodal feature flags
- Model names (YOLO/Whisper/BLIP/CLIP/GPT-4o) and thresholds
- Image compression settings for frame analysis
- Output formats and logging

Recommendation
- Keep secrets (like API keys) in env vars (e.g., `OPENAI_API_KEY`) rather than files checked into git.

---

## Data Models

### `Video`
- `title`: `CharField`
- `file`: `FileField` stored under `media/videos/`
- `duration`, `width`, `height`, `frame_rate`, `file_size`
- `uploaded_at`: `DateTime`
- `status`: `pending|processing|done|failed`

### `AnalysisResult`
- `video`: FK to `Video`
- `analysis_timestamp`: `DateTime`
- `analysis_type`: e.g., `batch_gpt4o`
- `audio_transcript`: text
- `analysis_result`: JSON (full payload)
- `summary`: JSON (optional)
- `created_at`: `DateTime`

---

## Troubleshooting
- Redis/Celery connection errors: ensure `redis` is running and `CELERY_BROKER_URL` matches `redis://redis:6379/0` in Docker.
- Django cannot connect to Postgres: verify `POSTGRES_*` envs and that `postgres` container is healthy.
- GPU not available: set `CUDA_VISIBLE_DEVICES=` or remove GPU reservations in Compose; the worker will run on CPU.
- ffmpeg errors: ensure `ffmpeg` is installed (Docker image already includes it).
- Large uploads: adjust web server/proxy and Django upload size limits in production.

---

## Security & Best Practices
- Do not commit API keys or secrets. Use environment variables and secret managers.
- Add authentication/permissions before exposing publicly.
- Validate and limit upload size; sanitize file names.
- Monitor application logs; review Celery and Django error traces.

---

## License
For research and internal use. Check third‑party model/API licenses (OpenAI, YOLO, BLIP, etc.) before commercial use.

## Contributing
Open issues or PRs for bug fixes and improvements.