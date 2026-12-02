Scored on cross-validation on the rig clips (best setup: t2-best). Alert rule: score of at least 0.99 held for 5 frames (0.42 s), fast-drop check 0.15.

| Statistic | Per alert (what a supervisor sees) | Per window (the classifier's raw output) |
|---|---|---|
| **Recall**: of all real falls, how many were detected | **86.2%** (25 of 29 falls) | 83.5% (1,876 of 2,247 fall windows) |
| **Precision**: of all fall alerts, how many were real falls | **83.3%** (25 of 30 alerts) | 85.2% (1,876 of 2,202 windows scored as falls) |
| **Accuracy**: share of all predictions that were correct | **not kept (see note)** | 97.6% (28,622 of 29,319 windows) |
| **F1 score**: precision and recall in one number | **84.7%** | 84.3% |
| **AUC**: how well the model separates falls from non-falls (1.0 is perfect) | n/a (one alert rule) | **0.974** |

Per alert, mean of 3 training seeds: 4.3 false alarms in 6.8 min of footage without a fall, plus 0.7 late alert(s) on the faller (counted against precision).
