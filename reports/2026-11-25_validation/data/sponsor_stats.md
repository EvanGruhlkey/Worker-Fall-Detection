Scored on the Trial 3 model on the 28 held-out validation clips. Alert rule: score of at least 0.995 held for 7 frames (0.58 s), fast-drop check 0.15.

| Statistic | Per alert (what a supervisor sees) | Per window (the classifier's raw output) |
|---|---|---|
| **Recall**: of all real falls, how many were detected | **66.7%** (12 of 18 falls) | 52.0% (293 of 563 fall windows) |
| **Precision**: of all fall alerts, how many were real falls | **100.0%** (12 of 12 alerts) | 99.0% (293 of 296 windows scored as falls) |
| **Accuracy**: share of all predictions that were correct | **78.6% (22 of 28 clips)** | 96.9% (8,548 of 8,821 windows) |
| **F1 score**: precision and recall in one number | **80.0%** | 68.2% |
| **AUC**: how well the model separates falls from non-falls (1.0 is perfect) | n/a (one alert rule) | **0.932** |

Per alert: 0 false alarms in 6.1 min of footage without a fall.
