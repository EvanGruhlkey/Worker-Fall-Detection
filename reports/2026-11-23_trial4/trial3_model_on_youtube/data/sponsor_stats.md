Scored on the Trial 3 model on 30 real falls found online (no normal clips). Alert rule: score of at least 0.995 held for 7 frames (0.58 s), fast-drop check 0.15.

| Statistic | Per alert (what a supervisor sees) | Per window (the classifier's raw output) |
|---|---|---|
| **Recall**: of all real falls, how many were detected | **40.0%** (12 of 30 falls) | 63.9% (274 of 429 fall windows) |
| **Precision**: of all fall alerts, how many were real falls | **85.7%** (12 of 14 alerts) | 99.6% (274 of 275 windows scored as falls) |
| **Accuracy**: share of all predictions that were correct | **36.7% (11 of 30 clips)** | 96.2% (3,898 of 4,054 windows) |
| **F1 score**: precision and recall in one number | **54.5%** | 77.8% |
| **AUC**: how well the model separates falls from non-falls (1.0 is perfect) | n/a (one alert rule) | **0.960** |

Per alert: 1 false alarms in 13.2 min of footage without a fall, plus 1 late alert(s) on the faller (counted against precision).
