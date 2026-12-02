"""The sponsor's statistics for every report: recall, precision, accuracy, F1, ROC curve and AUC.

    uv run --no-sync scripts/sponsor_stats.py                    # every report
    uv run --no-sync scripts/sponsor_stats.py --only validation  # one report

Nothing is trained or tuned: every number comes from scores the reports already
used (Trials 1-3) or from re-running the fixed Trial 3 model (validation and
YouTube; the same model and alert rule as their reports, so the alert results
match those reports exactly; the script checks this).

Two levels, because a fall detector makes two kinds of decision:

- Per alert (what a supervisor sees). A fall counts as found when the faller
  gets an alert from 0.5 s before the fall to 1.5 s after impact; any other
  alert is false. Recall = falls caught / falls; precision = alerts that caught
  a fall / all alerts; F1 combines the two. Accuracy needs a count of correct
  "no fall" decisions, which only exists per clip: a clip is correct when every
  fall in it is caught and nothing else alerts (a normal clip: no alert at all).
  For Trials 1 and 2 the per-clip results of each training run were not kept, so
  their clip accuracy is left out.
- Per window (the classifier itself). Every 1/12 s the model scores each
  tracked person's last 2.5 s. A window is a fall when it holds more than half
  of the labeled fall; windows on the faller holding only part of the fall are
  left out, and on fall clips only the faller's windows count (the same windows
  cross-validation scored). Precision, recall, F1 and accuracy at the alert
  threshold, and the ROC curve and AUC over all thresholds.

The headline per-alert numbers of Trials 1-3 are averages over the run's
training seeds (as in each report). Per-window numbers at the threshold use all
seeds too. The ROC curves of Trials 1 and 2 come from the report's example run
(seed 0, saved in data/scores_seed0.json), because only that run's scores were
saved; Trial 3's come from all three seeds (runs/2026-11-19_t3-thr/scores.pkl.gz).

Writes into each report: data/sponsor_stats.json, data/sponsor_stats.md (the
table) and charts/roc_curve.png; plus charts/6_roc_all_tests.png and
data/sponsor_stats_all.md (every report side by side) into the validation report.
"""

import argparse
import gzip
import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_trial_report import BLUE, GREY, GRID, INK, INK2, ORANGE  # noqa: E402
from build_youtube_report import _fig, _style, _title  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from temporal.dataset import fall_overlap, load_clips  # noqa: E402
from temporal.detector import drop_duplicate_people  # noqa: E402
from temporal.evaluate import ClipScores, alerts_for, clip_outcome, score_clip, summarize  # noqa: E402
from temporal.model import load_checkpoint  # noqa: E402

MANIFEST = ROOT / "data" / "labels" / "manifest.json"
CHECKPOINT = ROOT / "models" / "fall_gru_trial3.pt"
REPORTS = {
    "trial1": {"label": "Trial 1", "folder": "reports/2026-11-05_trial1", "run": "runs/2026-11-05_plus-cauca",
               "what": "cross-validation on the rig clips (best setup: plus-cauca)"},
    "trial2": {"label": "Trial 2", "folder": "reports/2026-11-16_trial2", "run": "runs/2026-11-16_t2-best",
               "what": "cross-validation on the rig clips (best setup: t2-best)"},
    "trial3": {"label": "Trial 3", "folder": "reports/2026-11-19_trial3", "run": "runs/2026-11-19_t3-thr",
               "threshold": 0.995, "debounce": 7,
               "what": "cross-validation on the rig clips (final rule: 0.995 held for 7 frames)"},
    "youtube": {"label": "YouTube", "folder": "reports/2026-11-23_trial4/trial3_model_on_youtube",
                "manifest": "data/labels/manifest_youtube.json",
                "expect": "reports/2026-11-23_trial4/data/trial3_model_on_youtube.json",
                "what": "the Trial 3 model on 30 real falls found online (no normal clips)"},
    "validation": {"label": "Validation", "folder": "reports/2026-11-25_validation",
                   "manifest": "data/labels/manifest_validation.json",
                   "expect": "reports/2026-11-25_validation/data/validation_scores.json",
                   "what": "the Trial 3 model on the 28 held-out validation clips"},
}


# Numbers


def window_points(clip, probabilities, faller, window_size, ignore_partial=True):
    """(labels, scores) of every scored window in a clip, as cross-validation counts them."""
    labels, scores = [], []
    for index, probs in enumerate(probabilities):
        overlap = fall_overlap(index, window_size, clip.fall_intervals) if clip.has_fall else 0.0
        if ignore_partial and 0.0 < overlap <= 0.5:
            continue
        for track_id, p in probs.items():
            if clip.has_fall and track_id not in faller[index]:
                continue
            labels.append(int(overlap > 0.5))
            scores.append(p)
    return labels, scores


def roc(labels, scores):
    """False- and true-positive rates over every threshold, and the area under the curve."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    scores, labels = scores[order], labels[order]
    last = np.r_[np.nonzero(np.diff(scores))[0], len(scores) - 1]  # end of each run of equal scores
    tp = np.cumsum(labels)[last]
    fp = (last + 1) - tp
    tpr = np.r_[0.0, tp / labels.sum()]
    fpr = np.r_[0.0, fp / (len(labels) - labels.sum())]
    return fpr, tpr, float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def confusion_at(labels, scores, threshold):
    labels, predicted = np.asarray(labels) >= 0.5, np.asarray(scores) >= threshold
    return {"tp": int(np.sum(predicted & labels)), "fp": int(np.sum(predicted & ~labels)),
            "fn": int(np.sum(~predicted & labels)), "tn": int(np.sum(~predicted & ~labels))}


def _f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision and recall else 0.0


def window_stats(c):
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    total = sum(c.values())
    return {"recall": recall, "precision": precision, "f1": _f1(precision, recall),
            "accuracy": (c["tp"] + c["tn"]) / total, "windows": total, "fall_windows": c["tp"] + c["fn"],
            "confusion": c}


def alert_stats(caught, falls, false_alerts, late):
    alerts = caught + false_alerts + late
    recall = caught / falls if falls else None
    precision = caught / alerts if alerts else None
    return {"recall": recall, "precision": precision, "f1": _f1(precision, recall), "caught": caught,
            "falls": falls, "false_alerts": false_alerts, "late_alerts": late, "alerts": alerts}


def clip_correct(o):
    return (o["caught"] == o["falls"] and o["false_alerts"] == 0 and o["late"] == 0) if o["has_fall"] \
        else o["false_alerts"] == 0


# Sources


def from_cv_run(spec, clips_by_name):
    """Trials 1-2: headline numbers from metrics.json, ROC from the report's seed-0 scores."""
    metrics = json.loads((ROOT / spec["run"] / "metrics.json").read_text(encoding="utf-8"))
    cfg = metrics["config"]
    chosen = metrics["at_chosen_threshold"]
    threshold = metrics["chosen_threshold"]
    seed0 = json.loads((ROOT / spec["folder"] / "data" / "scores_seed0.json").read_text(encoding="utf-8"))
    labels, scores, mismatched = [], [], []
    for name, saved in seed0["clips"].items():
        clip = clips_by_name[name]
        if len(clip.times) != len(saved["times"]):
            mismatched.append(name)
            continue
        probs = [{int(k): v for k, v in p.items()} for p in saved["probabilities"]]
        faller = [set(ids) for ids in saved["faller_ids"]]
        lab, sc = window_points(clip, probs, faller, cfg["window_size"], cfg["ignore_partial"])
        labels += lab
        scores += sc
    if mismatched:
        raise SystemExit(f"{spec['label']}: frame counts changed since the report for {mismatched}")
    fpr, tpr, auc = roc(labels, scores)
    seed0_window = window_stats(confusion_at(labels, scores, threshold))
    return {
        "rule": {"threshold": threshold, "debounce": cfg["debounce"], "min_drop": cfg.get("min_drop", 0.0)},
        "seeds": len(cfg["seeds"]),
        "alert": alert_stats(chosen["caught"], chosen["falls"], chosen["false_alerts"], chosen["late"]),
        "clip_accuracy": None,
        "window": window_stats(chosen["window"]["confusion"]),
        "auc": auc, "roc_source": "the report's example run (seed 0)",
        "roc_run_window_at_threshold": seed0_window,
        "non_fall_minutes": chosen["non_fall_minutes"],
    }, (fpr, tpr)


def from_saved_scores(spec, clips_by_name):
    """Trial 3: every seed's per-frame scores, replayed with the final alert rule."""
    run = ROOT / spec["run"]
    with gzip.open(run / "scores.pkl.gz", "rb") as handle:
        saved = pickle.load(handle)
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    cfg, mcfg = saved["config"], metrics["config"]
    threshold, debounce = spec["threshold"], spec["debounce"]
    per_seed, labels, scores = [], [], []
    for seed in saved["seeds"]:
        outs = []
        for (s, name), value in saved["scores"].items():
            if s != seed:
                continue
            clip = clips_by_name[name]
            if mcfg.get("merge_duplicates"):
                clip = replace(clip, frames=[drop_duplicate_people(f) for f in clip.frames])
            cs = ClipScores(clip, **value)
            alerts = alerts_for(cs, threshold, debounce, cfg["cooldown"], cfg["min_drop"])
            outs.append(clip_outcome(cs, alerts, cfg["catch_after"]))
            lab, sc = window_points(clip, cs.probabilities, cs.faller, mcfg["window_size"], mcfg["ignore_partial"])
            labels += lab
            scores += sc
        per_seed.append(outs)
    sums = [summarize(outs) for outs in per_seed]
    mean = {k: float(np.mean([s[k] for s in sums])) for k in ("caught", "false_alerts", "late", "non_fall_minutes")}
    accuracy = float(np.mean([np.mean([clip_correct(o) for o in outs]) for outs in per_seed]))
    window = window_stats(confusion_at(labels, scores, threshold))
    check = next((p for p in metrics["threshold_sweep"] if p["threshold"] == threshold), None)
    if check and check["window"]["confusion"] != window["confusion"]:
        print(f"  note: rebuilt windows {window['confusion']} vs training run {check['window']['confusion']}")
    fpr, tpr, auc = roc(labels, scores)
    return {
        "rule": {"threshold": threshold, "debounce": debounce, "min_drop": cfg["min_drop"]},
        "seeds": len(saved["seeds"]),
        "alert": alert_stats(mean["caught"], sums[0]["falls"], mean["false_alerts"], mean["late"]),
        "clip_accuracy": {"accuracy": accuracy, "clips": len(per_seed[0])},
        "window": window, "auc": auc, "roc_source": f"all {len(saved['seeds'])} training seeds",
        "non_fall_minutes": mean["non_fall_minutes"],
    }, (fpr, tpr)


def from_checkpoint(spec):
    """Validation and YouTube: re-run the fixed Trial 3 model, exactly as score_checkpoint.py does."""
    model, meta = load_checkpoint(CHECKPOINT)
    threshold, debounce = float(meta["threshold"]), int(meta.get("debounce", 5))
    min_drop, max_gap, window = float(meta.get("min_drop", 0.0)), int(meta.get("max_gap", 5)), int(meta["window_size"])
    clips, _ = load_clips(ROOT / spec["manifest"])
    if meta.get("merge_duplicates"):
        clips = [replace(c, frames=[drop_duplicate_people(f) for f in c.frames]) for c in clips]
    scored = [score_clip(model, clip, window, max_gap) for clip in clips]
    outs = [clip_outcome(s, alerts_for(s, threshold, debounce, min_drop=min_drop)) for s in scored]
    expected = json.loads((ROOT / spec["expect"]).read_text(encoding="utf-8"))["clips"]
    keys = ("caught", "false_alerts", "late")
    if [[o[k] for k in keys] for o in outs] != [[o[k] for k in keys] for o in expected]:
        raise SystemExit(f"{spec['label']}: alert results differ from the report's saved scores")
    labels, scores = [], []
    for s in scored:
        lab, sc = window_points(s.clip, s.probabilities, s.faller, window)
        labels += lab
        scores += sc
    total = summarize(outs)
    fpr, tpr, auc = roc(labels, scores)
    return {
        "rule": {"threshold": threshold, "debounce": debounce, "min_drop": min_drop},
        "seeds": 1,
        "alert": alert_stats(total["caught"], total["falls"], total["false_alerts"], total["late"]),
        "clip_accuracy": {"accuracy": float(np.mean([clip_correct(o) for o in outs])), "clips": len(outs),
                          "correct": int(sum(clip_correct(o) for o in outs))},
        "window": window_stats(confusion_at(labels, scores, threshold)), "auc": auc,
        "roc_source": "the Trial 3 model (models/fall_gru_trial3.pt)",
        "non_fall_minutes": total["non_fall_minutes"],
    }, (fpr, tpr)


# Output


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _num(x):
    return f"{x:.1f}".rstrip("0").rstrip(".") if isinstance(x, float) else f"{x}"


def table_md(spec, stats):
    a, w = stats["alert"], stats["window"]
    ca = stats["clip_accuracy"]
    if ca is None:
        clip_acc = "not kept (see note)"
    elif "correct" in ca:
        clip_acc = f"{_pct(ca['accuracy'])} ({ca['correct']} of {ca['clips']} clips)"
    else:
        clip_acc = f"{_pct(ca['accuracy'])} (of {ca['clips']} clips, mean of {stats['seeds']} seeds)"
    c = w["confusion"]
    rule = stats["rule"]
    seeds = f", mean of {stats['seeds']} training seeds" if stats["seeds"] > 1 else ""
    lines = [
        f"Scored on {spec['what']}. Alert rule: score of at least {rule['threshold']:g} held for "
        f"{rule['debounce']} frames ({rule['debounce'] / 12:.2f} s), " + (f"fast-drop check {rule['min_drop']:g}." if rule['min_drop'] else "no fast-drop check."),
        "",
        "| Statistic | Per alert (what a supervisor sees) | Per window (the classifier's raw output) |",
        "|---|---|---|",
        f"| **Recall**: of all real falls, how many were detected | **{_pct(a['recall'])}** "
        f"({_num(a['caught'])} of {a['falls']} falls) | {_pct(w['recall'])} "
        f"({c['tp']:,} of {w['fall_windows']:,} fall windows) |",
        f"| **Precision**: of all fall alerts, how many were real falls | **{_pct(a['precision'])}** "
        f"({_num(a['caught'])} of {_num(a['alerts'])} alerts) | {_pct(w['precision'])} "
        f"({c['tp']:,} of {c['tp'] + c['fp']:,} windows scored as falls) |",
        f"| **Accuracy**: share of all predictions that were correct | **{clip_acc}** | {_pct(w['accuracy'])} "
        f"({c['tp'] + c['tn']:,} of {w['windows']:,} windows) |",
        f"| **F1 score**: precision and recall in one number | **{_pct(a['f1'])}** | {_pct(w['f1'])} |",
        f"| **AUC**: how well the model separates falls from non-falls (1.0 is perfect) | n/a (one alert rule) | "
        f"**{stats['auc']:.3f}** |",
        "",
        f"Per alert{seeds}: {_num(a['false_alerts'])} false alarms in {stats['non_fall_minutes']:.1f} min of "
        "footage without a fall" + (f", plus {_num(a['late_alerts'])} late alert(s) on the faller (counted against "
                                    "precision)" if a["late_alerts"] else "") + ".",
    ]
    return "\n".join(lines) + "\n"


def chart_roc(spec, stats, curve, path):
    fpr, tpr = curve
    w = stats.get("roc_run_window_at_threshold", stats["window"])["confusion"]  # the curve's own run
    point = (w["fp"] / (w["fp"] + w["tn"]), w["tp"] / (w["tp"] + w["fn"]))
    fig = Figure(figsize=(9, 4.4), dpi=150, facecolor="white")
    axes = fig.subplots(1, 2)
    for ax, limit in zip(axes, (1.0, 0.05)):
        ax.plot([0, limit], [0, limit], color=GREY, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.plot(fpr, tpr, color=BLUE, linewidth=2, zorder=2)
        ax.scatter([point[0]], [point[1]], s=70, color=ORANGE, edgecolors="white", linewidths=2, zorder=3)
        ax.set_xlim(0, limit)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("false-positive rate (share of non-fall windows scored as falls)", color=INK2, fontsize=8.5)
        _style(ax, grid_axis="both")
    axes[0].set_ylabel("true-positive rate (share of fall windows caught)", color=INK2, fontsize=8.5)
    axes[0].text(0.62, 0.55, "random guessing", color=INK2, fontsize=8, rotation=0)
    axes[0].text(0.35, 0.12, f"AUC {stats['auc']:.3f}", color=INK, fontsize=11, fontweight="bold")
    axes[1].set_title("zoomed in: false-positive rate up to 5%", color=INK2, fontsize=9, loc="left")
    axes[1].annotate(f"alert threshold {stats['rule']['threshold']:g}", point, xytext=(10, -22),
                     textcoords="offset points", fontsize=8.5, color=INK)
    _title(fig, f"{spec['label']}: ROC curve of the fall classifier",
           f"Each point is one threshold. Up and to the left is better. Scored per 2.5 s window, "
           f"{stats['window']['windows']:,} windows at the threshold; curve from {stats['roc_source']}.")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.14, wspace=0.22)
    fig.savefig(path)


def chart_all(results, path):
    order = [("trial1", GREY, (0, (1, 2))), ("trial2", GREY, (0, (5, 2))), ("trial3", GREY, "-"),
             ("validation", BLUE, "-"), ("youtube", ORANGE, "-")]
    fig, ax = _fig(8, 4.8)
    for key, colour, style in order:
        if key not in results:
            continue
        stats, (fpr, tpr) = results[key]
        ax.plot(fpr, tpr, color=colour, linewidth=2, linestyle=style,
                label=f"{REPORTS[key]['label']} (AUC {stats['auc']:.3f})")
    ax.set_xlim(0, 0.1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("false-positive rate (share of non-fall windows scored as falls), up to 10%",
                  color=INK2, fontsize=9)
    ax.set_ylabel("true-positive rate", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    _style(ax, grid_axis="both")
    _title(fig, "The classifier separates falls well on every test set",
           "ROC curves, zoomed in to the left edge where the alert threshold sits. Trials 1-3 are "
           "cross-validation on the rig clips; validation and YouTube are the final Trial 3 model.")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.8, bottom=0.12)
    fig.savefig(path)


def comparison_md(results):
    rows = ["| Test | Recall (alerts) | Precision (alerts) | F1 (alerts) | Accuracy (clips) | "
            "Accuracy (windows) | AUC (windows) |", "|---|---|---|---|---|---|---|"]
    for key in ("trial1", "trial2", "trial3", "validation", "youtube"):
        if key not in results:
            continue
        s, _ = results[key]
        a, ca = s["alert"], s["clip_accuracy"]
        rows.append(f"| {REPORTS[key]['label']} | {_pct(a['recall'])} | {_pct(a['precision'])} | {_pct(a['f1'])} | "
                    f"{_pct(ca['accuracy']) if ca else 'not kept'} | {_pct(s['window']['accuracy'])} | "
                    f"{s['auc']:.3f} |")
    return "\n".join(rows) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=sorted(REPORTS), action="append")
    args = parser.parse_args(argv)
    keys = args.only or list(REPORTS)
    clips_by_name = None
    results = {}
    for key in keys:
        spec = REPORTS[key]
        print(f"{spec['label']}...", flush=True)
        if "manifest" in spec:
            stats, curve = from_checkpoint(spec)
        else:
            if clips_by_name is None:
                clips_by_name = {c.name: c for c in load_clips(MANIFEST)[0]}
            stats, curve = (from_saved_scores if "threshold" in spec else from_cv_run)(spec, clips_by_name)
        folder = ROOT / spec["folder"]
        (folder / "data").mkdir(parents=True, exist_ok=True)
        (folder / "charts").mkdir(parents=True, exist_ok=True)
        (folder / "data" / "sponsor_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        (folder / "data" / "sponsor_stats.md").write_text(table_md(spec, stats), encoding="utf-8")
        chart_roc(spec, stats, curve, folder / "charts" / "roc_curve.png")
        a = stats["alert"]
        print(f"  alerts: recall {_pct(a['recall'])}, precision {_pct(a['precision'])}, F1 {_pct(a['f1'])}; "
              f"clip accuracy {_pct(stats['clip_accuracy']['accuracy']) if stats['clip_accuracy'] else 'n/a'}; "
              f"windows: accuracy {_pct(stats['window']['accuracy'])}, F1 {_pct(stats['window']['f1'])}, "
              f"AUC {stats['auc']:.4f}")
        results[key] = (stats, curve)
    if len(results) == len(REPORTS):
        out = ROOT / REPORTS["validation"]["folder"]
        chart_all(results, out / "charts" / "6_roc_all_tests.png")
        (out / "data" / "sponsor_stats_all.md").write_text(comparison_md(results), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
