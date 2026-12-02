"""Rendered videos, stills, charts and data for the final model on the validation set.

    uv run --no-sync scripts/build_validation_report.py

Scores every clip in data/labels/manifest_validation.json once with the final
model and its stored alert rule (the same replay as scripts/score_checkpoint.py),
then writes, under reports/2026-11-25_validation/:

- videos/<outcome>/  one annotated MP4 per clip (same renderer as the trial reports)
- stills/            the alert frame of each caught fall, the impact frame of each miss
- charts/            PNG charts for the write-up, including the trial-by-trial and
                     test-set comparisons (numbers from the earlier reports)
- data/per_clip.csv, data/summary.json

Misses are grouped as in build_youtube_report.py: detector lost the person,
score too brief (reached the threshold, too few frames in a row), or never
scored as a fall (tracked, but stayed below the threshold).
"""

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import build_trial_report as trial_report  # noqa: E402
from build_trial_report import BLUE, GREY, GRID, INK, INK2, INK3, ORANGE  # noqa: E402
from build_youtube_report import CATCH_AFTER, EARLY, _fig, _style, _title, classify  # noqa: E402
from temporal.dataset import load_clips  # noqa: E402
from temporal.detector import drop_duplicate_people  # noqa: E402
from temporal.evaluate import alerts_for, clip_outcome, score_clip, summarize  # noqa: E402
from temporal.model import load_checkpoint  # noqa: E402

SHEET = ROOT / "data" / "labels" / "validation.csv"
OUTCOMES = {  # key: (folder, label, colour)
    "caught": ("caught", "Caught", BLUE),
    "brief": ("missed_score_too_brief", "Missed: score too brief", ORANGE),
    "low": ("missed_never_scored_as_fall", "Missed: never scored as a fall", ORANGE),
    "lost": ("missed_detector_lost_person", "Missed: detector lost the person", GREY),
    "normal": ("normal_work", "Normal work", GREY),
}
FALL_TYPES = {"slip": "Slip", "trip": "Trip", "loss_of_balance": "Loss of balance", "faint": "Faint",
              "fall_from_height": "Fall from height", "collision": "Collision"}

# Earlier results (from the trial write-ups and the YouTube report).
TRIALS = [  # name, caught of Trial 1's 21 rig falls, false alarms in the same 5.8 min
    ("Trial 1", 13.5, 6.0), ("Trial 2", 20.3, 4.3), ("Trial 3", 20.0, 2.0)]
RIG_FINAL_RULE = (31.3, 42)  # Trial 3 cross-validation, final alert rule (gate sweep, run t3-thr)
YOUTUBE = (12, 30)


def title_of(name):
    """'val_smallgroup_kneebuckle' -> 'Small group: kneebuckle' (readable enough for charts)."""
    size, _, what = name[len("val_"):].partition("_")
    size = {"individual": "One worker", "smallgroup": "Small group", "largegroup": "Large group"}.get(size, size)
    return f"{size}: {what.replace('_', ' ')}"


def chart_outcomes(rows, path, rule):
    falls = [r for r in rows if r["has_fall"]]
    order = [k for k in ("caught", "lost", "brief", "low") if any(r["outcome"] == k for r in falls)]
    counts = [sum(r["outcome"] == k for r in falls) for k in order]
    fig, ax = _fig(8, 3.0)
    y = np.arange(len(order))[::-1]
    ax.barh(y, counts, height=0.55, color=[OUTCOMES[k][2] for k in order], edgecolor="white", linewidth=2)
    for yi, n in zip(y, counts):
        ax.text(n + 0.2, yi, f"{n}", va="center", fontsize=10, color=INK, fontweight="bold")
    ax.set_yticks(y, [OUTCOMES[k][1] for k in order], color=INK, fontsize=10)
    ax.set_xlim(0, len(falls) + 1)
    ax.set_xlabel(f"falls (of {len(falls)})", color=INK2, fontsize=9)
    ax.xaxis.get_major_locator().set_params(integer=True)
    _style(ax)
    normal = [r for r in rows if not r["has_fall"]]
    fa = sum(r["false_alerts"] for r in rows)
    _title(fig, f"Validation: {counts[0]} of {len(falls)} falls caught, {fa} false alarms",
           f"Final model, scored once. {len(normal)} normal-work clips raised {fa} false alarms. Alert rule: {rule}.")
    fig.subplots_adjust(left=0.32, right=0.97, top=0.72, bottom=0.2)
    fig.savefig(path)


def chart_falls(rows, path):
    """Every fall: alert time if caught, or why it was missed."""
    falls = sorted((r for r in rows if r["has_fall"]),
                   key=lambda r: (r["outcome"] != "caught", r["alert_delay_s"] if r["alert_delay_s"] is not None else 0))
    h = 1.0 + 0.3 * len(falls)
    fig, ax = _fig(8, h)
    y = np.arange(len(falls))[::-1]
    ax.axvspan(-EARLY, CATCH_AFTER, color="#f1f3f5", zorder=0)
    ax.axvline(0, color=INK3, linewidth=1)
    for yi, r in zip(y, falls):
        if r["outcome"] == "caught":
            ax.scatter(r["alert_delay_s"], yi, s=55, color=BLUE, edgecolors="white", linewidths=1.5, zorder=3)
        else:
            ax.text(-EARLY + 0.03, yi, OUTCOMES[r["outcome"]][1], va="center", fontsize=8.5, color=ORANGE,
                    fontweight="bold")
    ax.set_yticks(y, [f"{title_of(r['clip'])} ({FALL_TYPES.get(r['fall_type'], r['fall_type']).lower()})"
                      for r in falls], fontsize=8.5, color=INK)
    ax.set_xlim(-EARLY - 0.05, CATCH_AFTER + 0.05)
    ax.set_ylim(-0.7, len(falls) - 0.3)
    ax.set_xlabel("alert time relative to impact (s)", color=INK2, fontsize=9)
    _style(ax)
    caught = [r["alert_delay_s"] for r in falls if r["outcome"] == "caught"]
    _title(fig, f"Caught falls alerted a median {np.median(caught):+.2f} s after impact",
           "One row per validation fall. Shaded: the window in which an alert counts as caught.")
    fig.subplots_adjust(left=0.42, right=0.97, top=1 - 0.8 / h - 0.03, bottom=0.55 / h + 0.03)
    fig.savefig(path)


def chart_by_type(rows, path):
    falls = [r for r in rows if r["has_fall"]]
    types = sorted({r["fall_type"] for r in falls}, key=lambda t: -sum(r["fall_type"] == t for r in falls))
    fig, ax = _fig(8, 3.4)
    y = np.arange(len(types))[::-1]
    for yi, t in zip(y, types):
        n = sum(r["fall_type"] == t for r in falls)
        c = sum(r["fall_type"] == t and r["outcome"] == "caught" for r in falls)
        ax.barh(yi, n, height=0.55, color=GRID)
        ax.barh(yi, c, height=0.55, color=BLUE)
        ax.text(n + 0.15, yi, f"{c} of {n}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, [FALL_TYPES.get(t, t) for t in types], color=INK, fontsize=10)
    ax.set_xlabel("falls (blue: caught, grey: missed)", color=INK2, fontsize=9)
    ax.set_xlim(0, max(sum(r["fall_type"] == t for r in falls) for t in types) + 1.5)
    ax.xaxis.get_major_locator().set_params(integer=True)
    _style(ax)
    _title(fig, "Trips and stumbles onto hands and knees are the weak spot",
           "Validation falls by kind. One to five falls per kind, so these are examples, not rates.")
    fig.subplots_adjust(left=0.22, right=0.97, top=0.74, bottom=0.17)
    fig.savefig(path)


def chart_trials(path):
    """Trial by trial on the same 21 rig falls and 5.8 min of footage: two panels, one measure each."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8, 3.4), dpi=150, facecolor="white")
    names = [t[0] for t in TRIALS]
    x = np.arange(len(names))
    for i, (key, label, values, fmt, top) in enumerate([
            ("caught", "falls caught (of 21)", [t[1] for t in TRIALS], "{:g}", 21),
            ("fa", "false alarms (5.8 min)", [t[2] for t in TRIALS], "{:g}", 7)]):
        ax = fig.add_subplot(1, 2, i + 1)
        ax.bar(x, values, width=0.55, color=[GREY, GREY, BLUE], edgecolor="white", linewidth=2)
        for xi, v in zip(x, values):
            ax.text(xi, v + top * 0.02, fmt.format(v), ha="center", fontsize=10, color=INK, fontweight="bold")
        ax.set_xticks(x, names, fontsize=9.5, color=INK)
        ax.set_ylim(0, top * 1.12)
        ax.set_ylabel(label, color=INK2, fontsize=9)
        _style(ax, "y")
    _title(fig, "Each trial caught more falls or raised fewer false alarms on the same rig clips",
           "Cross-validation on Trial 1's 21 rig falls (each clip scored by a model that never saw it), "
           "averaged over training runs, with each trial's own alert rule.")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.74, bottom=0.12, wspace=0.3)
    fig.savefig(path)


def chart_test_sets(validation, path):
    labels = ["Rig clips\n(Trial 3 cross-validation)", "Validation set\n(held out, scored once)",
              "Real falls from YouTube\n(home and doorbell cameras)"]
    pairs = [RIG_FINAL_RULE, validation, YOUTUBE]
    rates = [c / n * 100 for c, n in pairs]
    fig, ax = _fig(8, 3.3)
    y = np.arange(3)[::-1]
    ax.barh(y, rates, height=0.5, color=[GREY, BLUE, GREY], edgecolor="white", linewidth=2)
    for yi, rate, (c, n) in zip(y, rates, pairs):
        ax.text(rate + 1, yi, f"{rate:.0f}%  ({c:g} of {n})", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, labels, fontsize=9.5, color=INK)
    ax.set_xlim(0, 112)
    ax.set_xlabel("falls caught (%), final model and alert rule", color=INK2, fontsize=9)
    _style(ax)
    _title(fig, "The final model on three test sets",
           "Same model and alert rule throughout (0.995 held for 7 frames). None of the clips were in its training.")
    fig.subplots_adjust(left=0.3, right=0.97, top=0.76, bottom=0.17)
    fig.savefig(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "fall_gru_trial3.pt")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "labels" / "manifest_validation.json")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "2026-11-25_validation")
    parser.add_argument("--charts-only", action="store_true")
    args = parser.parse_args(argv)

    model, meta = load_checkpoint(args.checkpoint)
    threshold, debounce = float(meta["threshold"]), int(meta.get("debounce", 5))
    min_drop, max_gap, window = float(meta.get("min_drop", 0.0)), int(meta.get("max_gap", 5)), int(meta["window_size"])
    rule = f"{threshold:g} held for {debounce} frames ({debounce / 12:.2f} s), fast-drop check {min_drop:g}"
    clips, _ = load_clips(args.manifest)
    if meta.get("merge_duplicates"):
        clips = [replace(c, frames=[drop_duplicate_people(f) for f in c.frames]) for c in clips]
    sheet = {r["clip_id"]: r for r in csv.DictReader(open(SHEET, encoding="utf-8"))}
    trial_report.find_video = lambda name: ROOT / "data" / "input" / sheet[name]["folder"] / sheet[name]["file"]
    for sub in ("charts", "stills", "data", *(f"videos/{v[0]}" for v in OUTCOMES.values())):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    print(f"Scoring {len(clips)} clips with {args.checkpoint.name} ({rule})")
    scored = [score_clip(model, clip, window, max_gap) for clip in clips]
    rows = []
    for number, scores in enumerate(scored, 1):
        clip = scores.clip
        label = sheet[clip.name]
        alerts = alerts_for(scores, threshold, debounce, min_drop=min_drop)
        outcome = clip_outcome(scores, alerts)
        row = {"clip": clip.name, "title": title_of(clip.name), "file": label["file"],
               "has_fall": bool(clip.has_fall), "fall_type": label["fall_type"], "action": label["action"],
               "fall_start_s": None, "fall_end_s": None, "outcome": "normal", "alert_delay_s": outcome["delay"],
               "faller_scored_share": None, "longest_run_at_threshold": None,
               "highest_score": outcome["peak_faller"] if clip.has_fall else outcome["peak_others"],
               "false_alerts": outcome["false_alerts"], "late_alerts": outcome["late"],
               "faller_track_ids": label["faller_track_id"]}
        if clip.has_fall:
            key, coverage, longest = classify(scores, outcome, threshold, debounce)
            row.update(outcome=key, fall_start_s=clip.fall_seconds[0][0], fall_end_s=clip.fall_seconds[0][1],
                       faller_scored_share=round(coverage, 3), longest_run_at_threshold=longest)
        row["outcome_label"] = OUTCOMES[row["outcome"]][1]
        if not args.charts_only:
            key = row["outcome"]
            if key == "caught":
                status = f"CAUGHT: alert {outcome['delay']:+.2f} s after impact"
                still = [next(a.time for a in alerts if a.is_faller)]
            elif key == "normal":
                status = f"NORMAL WORK: {outcome['false_alerts']} false alarm(s)"
                still = [a.time for a in alerts][:1]
            else:
                status = f"MISSED ({OUTCOMES[key][1][8:]})"
                still = [clip.fall_seconds[0][1]]
            kind = FALL_TYPES.get(label["fall_type"], label["action"].replace("_", " "))
            subtitle = f"{status}  |  {kind}  |  validation set, final model (fall_gru_trial3.pt), scored once"
            video = args.out / "videos" / OUTCOMES[key][0] / f"{clip.name}.mp4"
            stills = trial_report.render_clip(clip, scores, alerts, threshold, video, row["title"], subtitle,
                                              args.out / "stills", still)
            row["video"] = str(video.relative_to(args.out)).replace("\\", "/")
            row["still"] = str(stills[0].relative_to(args.out)).replace("\\", "/") if stills else ""
            print(f"  [{number}/{len(scored)}] {clip.name}: {row['outcome_label']}", flush=True)
        rows.append(row)

    order = list(OUTCOMES)
    rows.sort(key=lambda r: (order.index(r["outcome"]), r["clip"]))
    with open(args.out / "data" / "per_clip.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize([clip_outcome(s, alerts_for(s, threshold, debounce, min_drop=min_drop)) for s in scored])
    holds = {d: {k: v for k, v in summarize([clip_outcome(s, alerts_for(s, threshold, d, min_drop=min_drop))
                                             for s in scored]).items() if k in ("caught", "false_alerts")}
             for d in (1, 3, 5, 7, 10)}
    (args.out / "data" / "summary.json").write_text(json.dumps(
        {"checkpoint": args.checkpoint.name, "alert_rule": rule, "summary": summary,
         "by_outcome": {k: sum(r["outcome"] == k for r in rows) for k in OUTCOMES},
         "alert_hold_frames": holds}, indent=2) + "\n", encoding="utf-8")

    chart_outcomes(rows, args.out / "charts" / "1_validation_outcomes.png", rule)
    chart_falls(rows, args.out / "charts" / "2_every_fall.png")
    chart_by_type(rows, args.out / "charts" / "3_by_fall_type.png")
    chart_test_sets((summary["caught"], summary["falls"]), args.out / "charts" / "4_three_test_sets.png")
    chart_trials(args.out / "charts" / "5_trial_progress.png")
    print(f"Caught {summary['caught']}/{summary['falls']}, {summary['false_alerts']} false alerts; wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
