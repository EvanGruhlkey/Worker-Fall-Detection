# External dependencies

Everything the project needs that the team did not write, with the version locked in
this release and where it is used. Versions come from `uv.lock` and
`ui/package-lock.json`. The "Checked against current docs" section was written from the
libraries' current documentation (fetched through Context7 on 2026-12-01).

## Tools to install

| Tool | Version | Why |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | any recent | Installs Python 3.12 and every locked Python package (`uv sync`) |
| [Node.js](https://nodejs.org) | 18 or newer | Builds and serves the dashboard (`npm install` in `ui/`) |

## Python packages (`pyproject.toml`)

| Package | Locked | Used for | Where |
|---|---|---|---|
| [ultralytics](https://docs.ultralytics.com) | 8.4.174 | YOLO26 weights and their ONNX export, the ByteTrack implementation, frame annotation, the alternative YOLO-Pose pipeline | `src/trackers/`, `src/detectors/yolo_pose.py`, `src/pose_estimators/rtmpose_pipeline.py` |
| [rtmlib](https://github.com/Tau-J/rtmlib) | 0.0.16 (pinned) | RTMPose pre- and post-processing | `src/pose_estimators/rtmpose_estimator.py` |
| [onnxruntime-directml](https://onnxruntime.ai/docs/install/) | 1.24.4 | Runs the detector and pose models on Windows (any DirectX 12 GPU, or CPU) | `src/pose_estimators/pose_runtime.py` |
| [onnxruntime](https://onnxruntime.ai/docs/install/) | 1.23.2 or 1.31.1 by platform | Same, on macOS and Linux (CPU) | same |
| [onnxruntime-gpu](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider) | 1.31.1 | Same, on NVIDIA with CUDA (optional group `cuda`) | same |
| [torch](https://docs.pytorch.org/docs/stable/) / torchvision | 2.14.1 / 0.29.1 (2.2.2 / 0.17.2 on Intel Macs; `+cu130` in group `gpu`) | Training and running the fall classifier; pose extraction scripts | `src/temporal/`, `scripts/` |
| [opencv-python](https://docs.opencv.org) | 4.11.0.86 | Reading cameras and video, drawing, image health checks | throughout `src/` |
| [lap](https://github.com/gatagat/lap) | 0.5.13 | Box-to-track assignment inside ByteTrack | used by ultralytics |
| numpy | 1.26.4 | Arrays; held below 2 for the Intel Mac build of torch | throughout |
| [fastapi](https://fastapi.tiangolo.com) | 0.146.0 | Backend HTTP API | `src/backend/` |
| [uvicorn](https://www.uvicorn.org) | 0.54.0 | Serves the backend | `run.py` |
| [python-multipart](https://fastapi.tiangolo.com/tutorial/request-files/) | 0.0.32 | Video upload (form data) | `src/backend/routers/jobs.py` |
| [sqlmodel](https://sqlmodel.tiangolo.com) | 0.0.48 (SQLAlchemy 2.1.5, Pydantic 2.14.1) | Database tables and queries | `src/backend/db.py`, routers |
| [psycopg](https://www.psycopg.org/psycopg3/docs/) | 3.3.6 | PostgreSQL driver | `src/backend/db.py`, `scripts/create_db.py` |
| [alembic](https://alembic.sqlalchemy.org) | 1.20.1 | Database schema migrations | `src/backend/migrations/`, `alembic.ini` |
| [boto3](https://boto3.amazonaws.com/v1/documentation/api/latest/index.html) | 1.43.123 | Uploading snapshots and clips to S3-compatible storage | `src/backend/storage.py` |
| [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | 0.6.0 | Bundled ffmpeg for encoding clips | `src/backend/media.py` |
| [matplotlib](https://matplotlib.org) | 3.11.2 | Signal plots and report charts | `src/temporal/`, `scripts/` |
| [pixeltable-pgserver](https://github.com/pixeltable/pixeltable-pgserver) | 0.7.1 | A throwaway PostgreSQL server for the tests | `tests/conftest.py` |
| pytest / httpx2 (dev) | 9.1.1 / 2.14.0 | Test runner and the API test client | `tests/` |

Dependency groups (`uv sync` installs `dev`, `runtime` and `cpu`):

| Group | Contents | Use it with |
|---|---|---|
| `runtime` (default) | `onnxruntime-directml` on Windows, `onnxruntime` elsewhere | `uv run ...` |
| `cuda` | `onnxruntime-gpu` | `uv run --no-group runtime --group cuda ...` |
| `cpu` (default) | CPU builds of torch and torchvision | `uv run ...` |
| `gpu` | torch 2.14.1 and torchvision 0.29.1 built for CUDA 13 | `uv run --no-group cpu --group gpu ...` |

## Dashboard packages (`ui/package.json`)

| Package | Locked | Used for |
|---|---|---|
| react, react-dom | 18.3.1 | The dashboard |
| [vite](https://vite.dev) | 5.4.21 | Dev server and build |
| @vitejs/plugin-react | 4.7.0 | React support in Vite |
| typescript | 5.9.3 | Type checking (`npm run build`) |

## Model files (`models/`)

| File | Source |
|---|---|
| `yolo26m.onnx`, `yolo26n.onnx` | Ultralytics YOLO26 weights exported to ONNX (command in `models/models.md`) |
| `yolo11n-pose.pt` | Ultralytics YOLO11 pose weights, for the alternative pipeline |
| `rtmpose-t.onnx` | RTMPose-t, 17 keypoints |
| `fall_gru_trial3.pt` (final), `fall_gru_trial2.pt`, `fall_gru.pt` | Trained by the team |

Ultralytics code and weights are licensed AGPL-3.0, with a separate enterprise license;
check this before any use outside coursework.

## Outside services

| Service | Used for | Needed to run? |
|---|---|---|
| [Supabase](https://supabase.com/docs) (PostgreSQL + S3-compatible storage) | Shared event database and media bucket | Yes for the shared setup; `FALL_DB_*` in `.env` points at a local PostgreSQL instead |
| OpenStreetMap | City name from the laptop's coordinates | No (`FALL_REVERSE_GEOCODE=0` turns it off) |
| yt-dlp, run through `uvx` | Downloading the YouTube test clips (`scripts/download_youtube.py`) | Only to rebuild the YouTube test |
| fal.ai (`fal_client`, not in `pyproject.toml`) | Generating the Trial 2 and 3 rig clips (`scripts/generate_videos_trial2.py`) | Only to generate new clips |

Datasets (CAUCAFall, CC BY 4.0; YouTube clips, no license) are listed in
[`DATA_SOURCES.md`](../../DATA_SOURCES.md).

## Checked against current docs

Context7 library IDs used: `/websites/ultralytics`, `/websites/onnxruntime_ai`,
`/tau-j/rtmlib`, `/llmstxt/astral_sh_uv_llms_txt`, `/websites/fastapi_tiangolo`,
`/websites/sqlmodel_tiangolo`, `/websites/alembic_sqlalchemy_en`, `/websites/pytorch`,
`/vitejs/vite`, `/websites/supabase_guides`.

**Matches the documented usage**

- **ONNX Runtime.** `load_session` passes providers in order of preference with
  `CPUExecutionProvider` last, which is the documented fallback pattern, and picks the
  device from `onnxruntime.get_available_providers()`.
- **uv.** `default-groups`, `conflicts` between groups, and the `explicit = true`
  PyTorch index with `tool.uv.sources` are the documented patterns; `--no-group` is the
  documented way to leave a default group out.
- **Ultralytics.** `models/models.md` exports with `model.export(format="onnx")`, and
  the YOLO-Pose pipeline tracks with `model.track(..., persist=True,
  tracker="bytetrack.yaml")`, both as documented.
- **FastAPI.** `UploadFile` needs `python-multipart`, which is declared.
- **PyTorch.** Checkpoints load with `torch.load(..., weights_only=True)`
  (`src/temporal/model.py`), the documented safe way to load a state dict.
- **Vite.** `server.proxy: { "/api": "http://127.0.0.1:8000" }` is the documented
  string shorthand.
- **Supabase.** `.env.example` asks for the Session pooler connection string and the
  S3 endpoint, region and access keys, as the Supabase guides describe.

**Things a future maintainer should know**

- **DirectML is in sustained engineering.** The ONNX Runtime install page says so and
  points new Windows projects at WinML. `onnxruntime-directml` 1.24.4 works for this
  release; it is the dependency most likely to need replacing.
- **Two separate CUDA requirements.** The ONNX Runtime install page lists
  `onnxruntime-gpu` as built for CUDA 12.x, while the `gpu` torch group uses the CUDA 13
  index (`cu130`). The groups are independent, so a machine needs the CUDA version of
  whichever group it uses.
- **rtmlib is used around its documented interface.** The documented constructor is
  `RTMPose(onnx_model, ..., backend="onnxruntime", device="cpu")`, and its devices are
  `cpu`, `cuda`, `rocm` and `mps`; DirectML is not one of them. To run on DirectML,
  `RTMPoseEstimator` skips the constructor and sets `session`, `model_input_size`,
  `mean`, `std`, `backend` and `to_openpose` itself (the mean and std equal the
  documented defaults). This depends on rtmlib's internals, which is why rtmlib is
  pinned to exactly 0.0.16.
- **ByteTrack is imported from inside Ultralytics.** The default pipeline uses
  `ultralytics.trackers.byte_tracker.BYTETracker` and `ultralytics.engine.results.Boxes`
  directly. The tracking guide documents only `model.track()`, so these imports can
  break on an Ultralytics upgrade; `uv.lock` holds 8.4.174.
- **The Vite proxy is for the dev server only.** A production build (`vite build`,
  output in `ui/dist/`) has no proxy and needs its own route to the backend.
- **The Vite docs describe a newer major version** than the locked 5.4.21 (they mention
  Rolldown). The `server.proxy` setting used here is the same.
- **Supabase S3 access keys bypass row-level security** and are server-side
  credentials. They belong only in `.env`, which is not versioned.
