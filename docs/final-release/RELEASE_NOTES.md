# Worker Fall Detection — Final Capstone Release (v1.0-final)

CSCE 482, Fall 2026. Sponsor: Oxy (Maksym Pryporov).
Team: Johnathan Miller, Evan Gruhlkey, Malcolm Troy, Allen Basil, Benjamin Aleman.

## What the final system does

- **Detects worker falls from video.** Each frame goes through a YOLO26m person detector, ByteTrack (a stable ID per worker) and RTMPose-t (12 body joints) at 12 frames per second. A small GRU classifier (`FallGRU`, about 37,000 parameters) scores each worker's last 2.5 s of motion, and an alert fires when the score stays at 0.995 or higher for 7 frames and the body has dropped quickly.
- **Runs as a dashboard with one command** (`uv run run.py`): a FastAPI backend and a React dashboard showing the live annotated camera feed, stat cards (active incidents, cameras online, uptime, camera health) and an event log. The user picks the camera from the dashboard.
- **Records every detected fall** in a shared PostgreSQL database (Supabase) with time, camera, location, confidence, a snapshot and a clip from 5 s before to 5 s after. A user opens an event, watches the clip, marks it resolved or a false alarm, and exports the log as CSV.
- **Analyzes recorded video and retrains from the command line.** A user uploads a video in the dashboard to check it for falls, or runs `src/fall_pipeline.py` for per-person signal plots. `scripts/` holds pose extraction, grouped cross-validation training, checkpoint scoring and report building. The final model is `models/fall_gru_trial3.pt`.

## What was evaluated

- **Held-out validation, scored once:** 28 rig clips kept out of all training and model choices. 12 of 18 falls caught (recall 66.7%), 0 false alarms in 6.1 minutes of normal work (precision 100%), F1 80.0%, per-window AUC 0.932. Report, charts, annotated videos and per-clip numbers: `reports/2026-11-25_validation/`.
- **Three training trials with grouped 5-fold cross-validation**, each clip scored by a model that never saw its scene. Trial 3 with the final alert rule: 31.3 of 42 rig falls caught (75%), 6.3 false alarms in 20.7 minutes. Write-ups: `reports/2026-11-05_trial1/`, `reports/2026-11-16_trial2/`, `reports/2026-11-19_trial3/`; every run's metrics: `runs/README.md`.
- **Real-world test on 30 falls found on YouTube** (home, doorbell and security cameras), never seen in training: 12 of 30 caught (40%), 1 false alarm in 13.2 minutes; 15 of the 18 misses were the person detector losing the faller. Report: `reports/2026-11-23_trial4/trial3_model_on_youtube/`. Functional coverage: 199 automated tests in `tests/` (`uv run pytest tests`).

## What was demonstrated publicly

- **The seven-stage pipeline on rig footage**, stage by stage, from raw video to the fall decision (the stage clips are in `docs/images/pipeline/` and the README).
- **The live dashboard**: camera feed with skeletons and worker IDs, a fall raising an event, and the event's snapshot and clip opened from the event log.
- **Final results**: the validation, cross-validation and YouTube numbers side by side (`reports/2026-11-25_validation/charts/4_three_test_sets.png`) with annotated videos of caught and missed falls.

## Known limitations and tradeoffs

- **The rig footage is AI-generated and the validation set is small.** No real rig CCTV was used; each of the 18 validation falls is worth about 6 percentage points. Forward trips that end on hands and knees are mostly missed (4 of the 6 validation misses), and on real footage the person detector loses the faller mid-fall.
- **Live use needs a GPU, and the trained classifier is opt-in in the dashboard.** YOLO26m runs at about 1 frame per second on a CPU (12 needed). The dashboard uses a rule-based detector unless `FALL_CLASSIFIER_PATH` in `.env` points at a checkpoint such as `models/fall_gru_trial3.pt`.

## Project scope

- **Not included:** the X-CLIP video verifier, Docker deployment, login or authentication, alerts outside the dashboard (sound, SMS, email), and a multi-camera dashboard view. Retraining on the YouTube clips (Trial 4) was skipped.
- **Not in the repository:** raw input videos (`data/input/`), the downloaded YouTube and CAUCAFall footage, and the team's Supabase connection settings. Labels, extracted poses, trained models, reports and run metrics are versioned. Data licenses: `DATA_SOURCES.md`.
