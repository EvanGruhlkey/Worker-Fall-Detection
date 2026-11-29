Scored on cross-validation on the rig clips (best setup: plus-cauca). Alert rule: score of at least 0.99 held for 5 frames (0.42 s), no fast-drop check.

| Statistic | Per alert (what a supervisor sees) | Per window (the classifier's raw output) |
|---|---|---|
| **Recall**: of all real falls, how many were detected | **64.3%** (13.5 of 21 falls) | 70.8% (613 of 866 fall windows) |
| **Precision**: of all fall alerts, how many were real falls | **69.2%** (13.5 of 19.5 alerts) | 73.5% (613 of 834 windows scored as falls) |
| **Accuracy**: share of all predictions that were correct | **not kept (see note)** | 97.2% (16,224 of 16,698 windows) |
| **F1 score**: precision and recall in one number | **66.7%** | 72.1% |
| **AUC**: how well the model separates falls from non-falls (1.0 is perfect) | n/a (one alert rule) | **0.930** |

Per alert, mean of 2 training seeds: 6 false alarms in 5.8 min of footage without a fall.
