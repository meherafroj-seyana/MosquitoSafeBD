| Model | Metric | Score |
| --- | --- | --- |
| Outbreak LogReg | ROC-AUC / F1 (test) | 0.983 / 0.881 |
| Symptom LogReg (real Kaggle data) | Recall (5-fold CV) | 0.959 ± 0.016 |
| Blood-test LogReg (real Kaggle data) | Recall (5-fold CV) | 0.976 ± 0.017 |
| Low-platelet LogReg (real Kaggle data) | Recall (5-fold CV) | 0.817 ± 0.042 |
| KNN resistance (k = 15) | Accuracy (5-fold CV) | 0.784 |
| K-Means (k = 3) | Silhouette | 0.498 |
| A* vs Dijkstra | Mean nodes expanded | 15.4 vs 21.5 (same cost, 100% optimal) |
| CSP strict → + relaxed | Patients assigned | 85.6% → 99.6% |
| Spray: enumeration vs greedy | Mean risk covered | 21.5 vs 23.0 |

### Outbreak prediction (80/20 split)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.947 | 0.875 | 0.887 | 0.881 | 0.983 |
| Linear Regression (cases > 50) | 0.889 | 0.671 | 0.983 | 0.797 | 0.980 |
| Always 'no outbreak' baseline | 0.779 | 0.000 | 0.000 | 0.000 | 0.500 |

Linear Regression on case counts: MAE 18.78, RMSE 34.13.

### Symptom checker (1,000 real Kaggle patients, stratified 5-fold CV)
| Model | Recall | Precision | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.959 ± 0.016 | 0.972 ± 0.010 | 0.965 ± 0.007 | 0.994 ± 0.003 |
| KNN (k = 15) | 0.948 ± 0.013 | 0.971 ± 0.013 | 0.959 ± 0.011 | 0.991 ± 0.005 |

### Leakage check (Logistic Regression, 5-fold CV)
| Features | Accuracy | Recall | ROC-AUC |
| --- | --- | --- | --- |
| Symptoms only (app, citizen) | 0.963 ± 0.007 | 0.959 ± 0.016 | 0.994 ± 0.003 |
| Symptoms + platelets (app, platelet count only) | 0.976 ± 0.007 | 0.978 ± 0.019 | 0.998 ± 0.001 |
| Symptoms + platelets + WBC (app, blood test) | 0.979 ± 0.005 | 0.976 ± 0.017 | 0.998 ± 0.001 |
| Symptoms + NS1/IgM/IgG (leakage, not used) | 0.999 ± 0.002 | 0.998 ± 0.004 | 1.000 ± 0.000 |
| NS1 alone (leakage, not used) | 0.986 ± 0.006 | 0.974 ± 0.011 | 0.987 ± 0.005 |

NS1 / IgM / IgG are the lab tests the label comes from, so they are kept out of every model.
Low-platelet model (platelets < 100,000 from symptoms): recall 0.817 ± 0.042, ROC-AUC 0.832 ± 0.031.

### Resistance model (5-fold CV)
KNN k = 15 (used in the app): accuracy 0.784, F1 0.730; k = 5: accuracy 0.769; best k = 13; Logistic Regression: accuracy 0.799, F1 0.751.

### Patient routing (all start/goal pairs)
| Algorithm | Mean travel time (min) | Mean nodes expanded | Optimal routes |
| --- | --- | --- | --- |
| A* | 26.67 | 15.4 | 100.0% |
| Dijkstra | 26.67 | 21.5 | 100.0% |
| BFS | 31.53 | 21.5 | 30.6% |

### Spray planner (36 start wards × 10 budgets, depth limit 8)
Path enumeration covers more risk in 41.7% of cases, ties in 16.1%, and greedy wins in 42.2% (large budgets, where the depth limit binds).

Depth-limit trade-off at budget 300 min (greedy: 39.58):

| Max depth | Mean risk covered | Mean runtime (ms) | Paths checked |
| --- | --- | --- | --- |
| 6 | 20.56 | 0.69 | 573 |
| 8 | 26.17 | 3.44 | 2,760 |
| 10 | 31.86 | 15.06 | 12,044 |
| 12 | 36.69 | 61.66 | 48,427 |

### System response time (mean / p95 over 100 calls)
| Call | Mean (ms) | p95 (ms) |
| --- | --- | --- |
| symptom_check | 5.15 | 6.52 |
| zone_outbreak | 3.96 | 7.86 |
| insecticide | 2.96 | 5.28 |
| hospital_route (reads CSV + CSP + A*) | 2.61 | 4.43 |
| spray_route (budget 120) | 3.59 | 4.73 |
