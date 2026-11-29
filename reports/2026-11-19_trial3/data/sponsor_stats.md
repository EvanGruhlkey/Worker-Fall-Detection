Scored on cross-validation on the rig clips (final rule: 0.995 held for 7 frames). Alert rule: score of at least 0.995 held for 7 frames (0.58 s), fast-drop check 0.15.

| Statistic | Per alert (what a supervisor sees) | Per window (the classifier's raw output) |
|---|---|---|
| **Recall**: of all real falls, how many were detected | **74.6%** (31.3 of 42 falls) | 75.5% (2,479 of 3,282 fall windows) |
| **Precision**: of all fall alerts, how many were real falls | **79.7%** (31.3 of 39.3 alerts) | 82.1% (2,479 of 3,020 windows scored as falls) |
| **Accuracy**: share of all predictions that were correct | **85.2% (of 115 clips, mean of 3 seeds)** | 98.3% (76,521 of 77,865 windows) |
| **F1 score**: precision and recall in one number | **77.0%** | 78.7% |
| **AUC**: how well the model separates falls from non-falls (1.0 is perfect) | n/a (one alert rule) | **0.978** |

Per alert, mean of 3 training seeds: 6.3 false alarms in 20.7 min of footage without a fall, plus 1.7 late alert(s) on the faller (counted against precision).
