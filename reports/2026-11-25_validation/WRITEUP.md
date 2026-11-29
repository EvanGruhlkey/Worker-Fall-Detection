# Worker Fall Detection: Final Report

*25 November 2026. This report covers the whole project: the system, the three training trials, the real-world test on falls found online, and the final validation result. Charts are in `charts/`, annotated validation videos in `videos/`, key frames in `stills/`, per-clip numbers in `data/`. Each trial has its own detailed write-up in `reports/2026-11-05_trial1/`, `reports/2026-11-16_trial2/` and `reports/2026-11-19_trial3/`; the real-world test is in `reports/2026-11-23_trial4/trial3_model_on_youtube/`.*

---

## 1. Summary

The system watches rig CCTV cameras and raises an alert when a worker falls. The final model, `models/fall_gru_trial3.pt`, was fixed together with its alert rule before the validation set was opened, then scored on it once.

**On the held-out validation set (18 falls, 10 clips of normal rig work), it caught 12 of 18 falls (67%) and raised no false alarms** in 6.1 minutes of footage without a fall. Caught falls were alerted a median 0.17 s after the worker hit the ground, all within 0.85 s.

| Test | What it is | Falls caught | False alarms |
|---|---|---|---|
| **Validation set** | 28 held-out rig clips, scored once | **12 of 18 (67%)** | **0 in 6.1 min** |
| Rig cross-validation (Trial 3) | 115 rig clips, each scored by a model that never saw it | 31.3 of 42 (75%) | 6.3 in 20.7 min |
| Real falls from YouTube | 30 home, doorbell and security-camera falls | 12 of 30 (40%) | 1 in 13.2 min |

![Figure 4](charts/4_three_test_sets.png)

*Figure 4. The final model and alert rule on all three test sets. None of these clips were in its training.*

**Sponsor statistics on the validation set:** recall 66.7%, precision 100%, F1 80.0%, accuracy 78.6% of clips (96.9% of 2.5 s windows), AUC 0.932. Section 5.4 explains each one and compares every test set and trial.

What the results say:

- **False alarms are under control on rig footage.** Ten normal-work clips, including a clip of workers kneeling, the situation that caused most false alarms in earlier trials, raised none.
- **The misses are a specific kind of fall.** Four of the six missed falls are trips and stumbles that end on hands and knees, and the model gave them almost no fall score. This is the clearest thing to fix next (section 6).
- **On real footage the person detector is the weak link.** On the YouTube falls, half of the falls were missed because the detector lost the person mid-fall; on the validation clips it tracked every faller throughout.

---

## 2. How the system works

1. **Pose extraction.** Every frame goes through a person detector (YOLO26m), a tracker that keeps each worker's ID across frames (ByteTrack), and a pose model (RTMPose-t) that finds the body joints. Video is processed at 12 frames per second.
2. **Fall classifier.** A small recurrent neural network (`FallGRU`: one GRU layer, 64 hidden units, about 37,000 parameters, trained from scratch) watches the last 2.5 s of each worker's joints and outputs a fall score from 0 to 1. It sees motion, not pixels: joint positions, speeds and accelerations, the shape of the person's box, hip height and torso angle.
3. **Alert rule.** An alert fires when a worker's score stays at 0.995 or higher for 7 frames in a row (0.58 s) and their body has dropped quickly (the fast-drop check). The same worker cannot trigger another alert for 30 s.

Because the classifier works on body joints, it does not depend on lighting, clothing or background, and no images need to be stored or sent anywhere.

---

## 3. How the model was built: Trials 1 to 3

Each trial was scored with grouped cross-validation: the clips are split into five groups by scene, and every clip is scored by a model trained without its group. Every setup was trained two or three times and the results averaged.

![Figure 5](charts/5_trial_progress.png)

*Figure 5. The same 21 rig falls and 5.8 minutes of footage, trial by trial, each with its own alert rule.*

| | Trial 1 (5 Nov) | Trial 2 (16 Nov) | Trial 3 (19 Nov) |
|---|---|---|---|
| Main change | First model; rig clips + CAUCAFall | Larger person detector (YOLO26m), mirrored copies, fast-drop check | 63 new normal-work clips (kneeling, crouching, lying) and 13 new falls |
| Falls caught, Trial 1's 21 rig falls | 13.5 | 20.3 | 20.0 |
| False alarms, same 5.8 min | 6.0 | 4.3 | 2.0 |
| All rig clips | 21 falls, 10 normal | 29 falls, 10 normal | 42 falls, 73 normal |

- **Trial 1** showed that most misses came from the person detector (YOLO26n) losing workers while they fell.
- **Trial 2** switched to YOLO26m, which sees the falling worker in 97% of fall frames instead of 73%, and catches went from 64% to 97% on the same falls.
- **Trial 3** targeted false alarms, which were all on workers deliberately low: kneeling, crouching, lying under pipework. Adding footage of exactly that halved them. Training tweaks on top (label smoothing, extra weight on low poses) made no difference beyond run-to-run noise.
- **Final alert rule.** After Trial 3, a stricter rule was chosen on saved scores: 0.995 held for 7 frames instead of 0.99 for 5. On the rig clips this cut false alarms by about 30% for one lost catch (31.3 of 42 caught, 6.3 false alarms in 20.7 min). The final model was then trained on all the data with this rule built in.

**Training data for the final model:** 115 AI-generated rig clips (42 falls, 73 normal work), 22 falls filmed by the team in a gym, and 88 clips from CAUCAFall, a public research dataset (CC BY 4.0).

---

## 4. Real-world test: falls found online

Our sponsor asked how the model does on real falls. The team collected 41 fall videos posted on YouTube; 30 were usable (the other 11 were too small or dark, staged, 6 frames per second, and so on). They are mostly homes, porches and driveways filmed by doorbell, security and phone cameras, many at night or with fisheye lenses.

- The final model, which never saw them, **caught 12 of 30 (40%)** with 1 false alarm (a man kneeling down to help someone who had fainted).
- **15 of the 18 misses were the person detector losing the faller**, so the classifier never got to judge the fall. Where the faller was tracked, the model usually reacted strongly.
- The videos belong to their uploaders, so they and their renders are kept out of git. Full details: `reports/2026-11-23_trial4/trial3_model_on_youtube/WRITEUP.md`.

A planned Trial 4 (retraining with these clips) was skipped: most misses were detector failures that retraining the classifier cannot fix, and using the validation set to choose between two models would have made its result less trustworthy.

---

## 5. Validation

### 5.1 The set

28 clips of 15 s each, prepared by the team and kept out of all training and model choices: 18 falls and 10 clips of normal work, with one worker, a small group or a large group in view.

| Falls (18) | Normal work (10) |
|---|---|
| Slips (4), trips (5), faints (3), losses of balance (3), collisions between two workers (2), a fall off a ladder (1) | Maintenance, note-taking, pipe work, walking, drilling, a meeting, a quality check, a checklist, kneeling, wiring |

Poses were extracted with the same pipeline and settings as training. Fall start (loss of balance) and end (body down) were set from frame sheets at 0.125 s spacing, and each faller's tracker ID was checked by eye. In both collisions, both workers are labeled as fallers. Labels: `data/labels/validation.csv`, a file no training script reads.

### 5.2 Scoring

The model and alert rule were fixed beforehand and the set was scored once with `scripts/score_checkpoint.py`, replaying each clip exactly as live detection runs. **A fall counts as caught if the faller gets an alert from 0.5 s before the fall starts to 1.5 s after impact.** Any other alert is a false alarm.

### 5.3 Results

![Figure 1](charts/1_validation_outcomes.png)

*Figure 1. What happened to each validation fall.*

![Figure 2](charts/2_every_fall.png)

*Figure 2. Every validation fall: when the alert fired, or why it did not.*

**Caught (12).** Every slip, the ladder fall, the side fall, two of three faints, one of the two collisions, and three trips including a fall down the last stair step and a worker carrying a pipe. Alerts fired from 0.25 s before impact to 0.83 s after.

**Missed (6).** The detector tracked the faller through every one of these falls, so all six are the classifier:

| Clip | Fall | Why it was missed |
|---|---|---|
| One worker: misstep | Misstep by a pipe skid, catches the rail, drops to hands and knees | Never scored as a fall (highest score 0.001) |
| One worker: trip forward | Trips on a hose, lurches onto hands and knees | Never scored as a fall (0.00002) |
| Large group: stumble | Staggers, then drops to hands and knees | Never scored as a fall during the fall; scored 0.9998 for 2 frames 3 s later, when he lay flat |
| One worker: twisted ankle | Ankle rolls, staggers for 1.3 s, goes down sideways | Never scored as a fall (0.0006) |
| Small group: fainting | Knees buckle, sits, falls back | Scored at the alert level for only 2 frames in a row (7 needed) |
| Small group: running into each other | Two workers collide and both fall | Scored at the alert level for 6 frames in a row, one short |

![Figure 3](charts/3_by_fall_type.png)

*Figure 3. Falls caught by kind of fall.*

**The pattern in the misses.** Three of the four falls the model ignored are forward stumbles that end on hands and knees, and the fourth is a slow stagger. A likely reason, not yet tested: Trial 3 added many normal-work clips of workers kneeling and crouching, which may have taught the model that ending up on all fours is normal work. That same data is what cut false alarms, so the two need balancing (section 6). Two similar forward falls were caught (the stair misstep and the trip over a beam), so the model does not ignore this kind of fall every time.

**False alarms: none.** In nine of the ten normal-work clips, nobody's fall score ever went above 0.0001. In the meeting clip, one worker scored 0.9999 for a single frame, which the 7-frame hold correctly ignored.

**The alert hold.** On the same scores, other holds would have given:

| Frames the score must stay at 0.995 or higher | 1 | 3 | 5 | **7 (final)** | 10 |
|---|---|---|---|---|---|
| Falls caught (of 18) | 13 | 12 | 12 | **12** | 11 |
| False alarms | 1 | 0 | 0 | **0** | 0 |

The final rule sits on a flat stretch: it lost nothing against a 3- or 5-frame hold here. (This table is for understanding only; the rule was not changed after seeing it.)

### 5.4 Sponsor statistics

The six statistics the sponsor asked for in every report. A fall detector makes decisions at two levels, so most are given at both:

Scored on the Trial 3 model on the 28 held-out validation clips. Alert rule: score of at least 0.995 held for 7 frames (0.58 s), fast-drop check 0.15.

| Statistic | Per alert (what a supervisor sees) | Per window (the classifier's raw output) |
|---|---|---|
| **Recall**: of all real falls, how many were detected | **66.7%** (12 of 18 falls) | 52.0% (293 of 563 fall windows) |
| **Precision**: of all fall alerts, how many were real falls | **100.0%** (12 of 12 alerts) | 99.0% (293 of 296 windows scored as falls) |
| **Accuracy**: share of all predictions that were correct | **78.6% (22 of 28 clips)** | 96.9% (8,548 of 8,821 windows) |
| **F1 score**: precision and recall in one number | **80.0%** | 68.2% |
| **AUC**: how well the model separates falls from non-falls (1.0 is perfect) | n/a (one alert rule) | **0.932** |

Per alert: 0 false alarms in 6.1 min of footage without a fall.

How to read it:

- **Per alert** is what a supervisor would see: a fall counts as found when the faller gets an alert from 0.5 s before the fall to 1.5 s after impact, and any other alert counts against precision. Accuracy needs correct "no fall" decisions, which exist only per clip: a clip counts as correct when every fall in it is caught and nothing else alerts (for a normal-work clip, no alert at all).
- **Per window** is the classifier on its own, before the alert rule. Every 1/12 s it scores the last 2.5 s of each tracked person; a window counts as a fall when it holds more than half of the labeled fall. There are no alerts at this level, so precision here is per window, not per alarm.
- **Per-window accuracy looks high because most windows show no fall.** 94% of these windows are not falls, so a model that never raised an alert would already score 94%. Recall, precision and F1 say more.
- **ROC curve and AUC** (figure below) use the per-window scores at every possible threshold. An AUC of 0.5 is random guessing and 1.0 is perfect. The curve starts with a straight stretch because many windows, falls and non-falls alike, score essentially 1.0, so no threshold can separate them; the alert rule, which needs the score held for several frames in a row, removes many of those non-fall windows.

![Figure S](charts/roc_curve.png)

*Figure S. ROC curve of the fall classifier, scored per window. Right: the left edge zoomed in, where the alert threshold (orange dot) sits.*

**Every test set and trial side by side** (Trials 1 to 3: cross-validation on the rig clips, each trial's own model and alert rule; validation and YouTube: the final Trial 3 model):

| Test | Recall (alerts) | Precision (alerts) | F1 (alerts) | Accuracy (clips) | Accuracy (windows) | AUC (windows) |
|---|---|---|---|---|---|---|
| Trial 1 | 64.3% | 69.2% | 66.7% | not kept | 97.2% | 0.930 |
| Trial 2 | 86.2% | 83.3% | 84.7% | not kept | 97.6% | 0.974 |
| Trial 3 | 74.6% | 79.7% | 77.0% | 85.2% | 98.3% | 0.978 |
| **Validation** | **66.7%** | **100.0%** | **80.0%** | **78.6%** | **96.9%** | **0.932** |
| YouTube | 40.0% | 85.7% | 54.5% | 36.7% | 96.2% | 0.960 |

- **Trial 2's recall is higher than Trial 3's on paper, but it is not the same test.** Trial 3 was scored on 13 more falls and 63 more normal-work clips, with a stricter alert rule chosen to cut false alarms. On the same 21 Trial 1 falls, the Trial 3 baseline caught 20.0 against Trial 2's 20.3, with half the false alarms (Trial 3 report, section 1).
- **Validation precision is 100% because the set had no false alarm,** a small sample: 6.1 minutes of normal work. Across rig cross-validation, about 1 alert in 5 was false.
- **YouTube AUC is high while recall is low.** When the detector keeps the person, the classifier separates falls well (AUC 0.960); most YouTube misses came from the detector losing the person, and those falls have few or no windows to score.
- **Validation AUC is among the lowest (0.932).** The forward falls onto hands and knees scored near 0 throughout, which pulls the curve down (section 5.3).

![Figure 6](charts/6_roc_all_tests.png)

*Figure 6. ROC curves of every trial and test set, zoomed in to the left edge.*

Recompute (a few minutes, nothing is retrained): `uv run --no-sync scripts/sponsor_stats.py`

### 5.5 Every clip

Videos show skeletons and boxes for every tracked worker, each worker's fall score, the labeled fall (grey band on the timeline), and alerts (green banner: correct; red: false alarm). Paths are relative to this folder.

| Clip | Outcome | Alert after impact | Video |
|---|---|---|---|
| One worker: faint | Caught | +0.17 s | `videos/caught/val_individual_faint.mp4` |
| One worker: pipe | Caught | +0.25 s | `videos/caught/val_individual_pipe.mp4` |
| One worker: side fall | Caught | +0.17 s | `videos/caught/val_individual_sidefall.mp4` |
| One worker: slip back | Caught | +0.58 s | `videos/caught/val_individual_slipback.mp4` |
| One worker: staircase | Caught | +0.83 s | `videos/caught/val_individual_staircase.mp4` |
| Large group: carrying | Caught | -0.25 s | `videos/caught/val_largegroup_carrying.mp4` |
| Large group: ladder | Caught | +0.17 s | `videos/caught/val_largegroup_ladder.mp4` |
| Small group: collision | Caught | +0.00 s | `videos/caught/val_smallgroup_collision.mp4` |
| Small group: knee buckle | Caught | +0.17 s | `videos/caught/val_smallgroup_kneebuckle.mp4` |
| Small group: obstacle | Caught | +0.50 s | `videos/caught/val_smallgroup_obstacle.mp4` |
| Small group: pipe | Caught | +0.50 s | `videos/caught/val_smallgroup_pipe.mp4` |
| Small group: slip forward | Caught | -0.25 s | `videos/caught/val_smallgroup_slipforward.mp4` |
| Small group: fainting | Missed: score too brief | | `videos/missed_score_too_brief/val_smallgroup_fainting.mp4` |
| Small group: running into each other | Missed: score too brief | | `videos/missed_score_too_brief/val_smallgroup_runningintoeachother.mp4` |
| One worker: misstep | Missed: never scored as a fall | | `videos/missed_never_scored_as_fall/val_individual_misstep.mp4` |
| One worker: trip forward | Missed: never scored as a fall | | `videos/missed_never_scored_as_fall/val_individual_tripforward.mp4` |
| One worker: twisted ankle | Missed: never scored as a fall | | `videos/missed_never_scored_as_fall/val_individual_twistedankle.mp4` |
| Large group: stumble | Missed: never scored as a fall | | `videos/missed_never_scored_as_fall/val_largegroup_stumble.mp4` |
| 10 normal-work clips | No false alarms | | `videos/normal_work/` |

---

## 6. How far to trust this, and what to do next

**How far to trust it**

- **This is the honest number.** The model, alert rule and labels were all fixed before the validation set was scored, and it was scored once.
- **It is a small set.** Each fall is worth about 6 percentage points, so 67% could plausibly be anywhere from about 45% to 85%. Zero false alarms in 6 minutes is encouraging but says little about the rate over a full shift.
- **The rig footage is AI-generated** (the validation clips share the 15 s, 24 fps format of the generated training clips). Real rig cameras may be harder, as the YouTube test suggests, mainly for the person detector.
- **One reviewer set the fall times** from frame sheets. Judgment calls are noted in the label sheet.

**Recommended next steps**

1. **Fix forward falls onto hands and knees.** Add training falls of this kind (trips and stumbles that end on all fours) so the model learns to tell them from deliberate kneeling. Check that kneeling false alarms do not come back.
2. **Improve tracking during falls** for real cameras: lower the detector's confidence threshold during fast motion, keep a lost worker's track alive through the fall, or try a larger detector input size.
3. **Test on real rig CCTV**, with full shifts of normal work, to measure false alarms per hour where it matters.
4. **A new validation set** will be needed for any retrained model, since this one has now been used.

---

## 7. Files

- `charts/`: Figures 1 to 6, and `roc_curve.png` (Figure S).
- `data/sponsor_stats.json`, `data/sponsor_stats.md`: the sponsor statistics; `data/sponsor_stats_all.md`: every test set side by side. Made by `scripts/sponsor_stats.py` (the same script writes them into the Trial 1 to 3 and YouTube reports).
- `videos/`, `stills/`: annotated video and key frame of every validation clip.
- `data/per_clip.csv`: outcome, timing, tracking and highest score of every clip; `data/summary.json`: totals and the alert-hold table; `data/validation_scores.json`: the one-time scoring output.
- Labels: `data/labels/validation.csv`, manifest `data/labels/manifest_validation.json`.
- Rebuild the videos and charts (about 10 minutes; same scores every time):

```
uv run --no-sync scripts/build_validation_report.py
```
