# Results

Real output from running `python main.py` locally (scikit-learn/XGBoost, fixed random seed 42). Re-running may give slightly different numbers with different library versions.

```text
Dataset shape: (178, 13)
| Model               |   Accuracy |   Precision (weighted) |   Recall (weighted) |   F1 (weighted) |
|:--------------------|-----------:|-----------------------:|--------------------:|----------------:|
| Random Forest       |     1.0000 |                 1.0000 |              1.0000 |          1.0000 |
| XGBoost             |     1.0000 |                 1.0000 |              1.0000 |          1.0000 |
| Logistic Regression |     0.9722 |                 0.9741 |              0.9722 |          0.9720 |
| MLP Neural Network  |     0.9722 |                 0.9741 |              0.9722 |          0.9720 |

Best model by accuracy: Random Forest

Classification report (best model):
              precision    recall  f1-score   support

     class_0       1.00      1.00      1.00        12
     class_1       1.00      1.00      1.00        14
     class_2       1.00      1.00      1.00        10

    accuracy                           1.00        36
   macro avg       1.00      1.00      1.00        36
weighted avg       1.00      1.00      1.00        36

Confusion matrix (best model):
[[12  0  0]
 [ 0 14  0]
 [ 0  0 10]]
```
