# Data guide

## Quick start (model training)

Run from the repository root:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from src.preprocessing import get_data, make_pipeline, get_cv

X_train, X_test, y_train, y_test = get_data()
model = make_pipeline(LogisticRegression(max_iter=5000))
scores = cross_val_score(model, X_train, y_train, cv=get_cv(), scoring="recall")
print(scores.mean())
```

- `1` = malignant, `0` = benign.
- Do not scale the data yourself; `make_pipeline` does it.
- In `GridSearchCV`, prefix parameters with `model__`, for example `{"model__C": [0.1, 1, 10]}`.
- Tune and choose models with cross-validation on the training set. Use the test set once, at the end.

## Dataset

Breast Cancer Wisconsin (Diagnostic), loaded from scikit-learn: 569 samples (357 benign, 212 malignant), 30 numeric features.

Ten cell nucleus properties (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), each as `mean_*`, `*_error` and `worst_*`.

## Preprocessing decisions

- Stratified 80/20 split with `random_state=42`.
- Standardisation inside the pipeline, to prevent leakage.
- All 30 features kept. Several are highly correlated (radius, perimeter, area), so read individual coefficients and importances with care.
- Outliers kept: they may be real clinical cases, often malignant ones.

## Data ethics

- The dataset is public and contains no names or other direct patient identifiers.
- It is a small, historical sample from Wisconsin, so results may not generalise to Kenyan patients.
- A false negative (missed cancer) is the most serious error, so malignant recall is the main metric.
- This is an educational prototype. It does not replace a clinician or a biopsy.
