
# Week 2 - Task 04
## Evaluation and Tuning

### Objective
To evaluate classification models, tune hyperparameters,
compare regression performance and select the best model.

### Classification Models
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost

### Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC-AUC

### Hyperparameter Tuning
- GridSearchCV - Random Forest
- RandomizedSearchCV - XGBoost
- RandomizedSearchCV iterations: 15

### Regression Evaluation
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R2)
- Mean baseline comparison

### Final Evaluation
The best classification model was selected
using validation ROC-AUC and evaluated on the
separate test dataset.

### Files
- task04.py
- classification_results.csv
- roc_curve.png
