# Final GitHub Release: project record

The record for the CSCE 482 "Final GitHub Release – Archival & Project Record"
assignment. Released 2026-12-01 as tag `v1.0-final`.

| Assignment item | Where it is |
|---|---|
| 1. GitHub Release link | https://github.com/EvanGruhlkey/Worker-Fall-Detection/releases/tag/v1.0-final |
| 2. Release notes (10 to 14 bullets) | [RELEASE_NOTES.md](RELEASE_NOTES.md), 14 bullets; the same text is on the Release page |
| 3. Contribution snapshot | [CONTRIBUTIONS.md](CONTRIBUTIONS.md), `git shortlog -sne` |
| 4. ZIP archive | `Worker-Fall-Detection-v1.0-final.zip`, built from the tag, in the shared Drive folder `Final Deliverables/GitHub Zip` |

Also here: [DEPENDENCIES.md](DEPENDENCIES.md), every external library, model, service
and dataset, with locked versions and notes from the current documentation.

## How the release was made

```bash
git checkout main
git pull
git merge feature/modelTraining3
git push origin main

git tag -a v1.0-final -m "Capstone final release"
git push origin v1.0-final

gh release create v1.0-final \
  --title "v1.0-final: Capstone final release" \
  --notes-file docs/final-release/RELEASE_NOTES.md

git archive --format=zip --prefix=Worker-Fall-Detection-v1.0-final/ \
  -o ../Worker-Fall-Detection-v1.0-final.zip v1.0-final
```

The ZIP holds every versioned file at the tag (source, documentation, configuration,
models, labels, poses, reports) and no `.git` folder; the history stays on GitHub.

## Notes on this release

- **The user study is not in the release.** `origin/user-study` holds a standalone
  `user_study/` app (4 commits) that was not merged into `main`.
- **Older documentation was left as written** and disagrees with the final state in
  three places. The reports in `reports/` and the release notes are the final word.
  - `README.md` says "Expected: `109 passed`"; the suite has 199 tests.
  - `README.md` ends with "Incomplete: XClip and continue training temporal model"
    and calls the fall detector a placeholder; Trials 1 to 3 and the validation are
    done.
  - `docs/running-and-testing.md`, "What is not built yet", says the classifier is
    trained on synthetic skeletons only.
- **Tests on the machine that cut the release:** `uv run pytest tests` gave 196
  passed, 3 failed (Windows, DirectML). The three are backend video tests
  (`test_video_upload_end_to_end`, `test_detected_fall_creates_event_with_snapshot_and_clip`,
  `test_new_events_use_browser_location`), which stop with "The YOLO detector is
  exported at fixed image size 640". The team's reading is that this depends on the
  machine's device settings, so the release notes give the test count and no pass
  rate.
