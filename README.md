# Machine Learning projects

Two regression projects from the Machine Learning course of my MSc in Computer Science. Each was a Kaggle-style competition
with a hidden test set. The focus was on **careful validation**, **data understanding** and **explaining why** a model works,
not only on the leaderboard score.

| Project | Problem | Key ideas | Best result |
|---|---|---|---|
| [**Three-body trajectory prediction**](three-body-trajectory-prediction/) | Predict the positions of 3 bodies under gravity at time *t* from their initial positions (1.3M rows, 6 targets) | Trajectory-level stratified split · 7 → 3 features from physical invariants · physics-inspired feature `1/r²` · memory-aware polynomial regression · kNN | RMSE 1.366 → **0.991** |
| [**Survival prediction with censored data**](censored-survival-prediction/) | Predict patient survival time with right-censoring, missing values and unlabeled data (340 patients) | Censored MSE · repeated CV with paired comparisons · imputation vs native-NaN models · CatBoost AFT · missing-data PCA using unlabeled data · gradient descent on the cMSE · nested CV | cMSE 18.0 → **10.55** |

<p align="center">
  <img src="three-body-trajectory-prediction/figures/task1_2_3_vs_task4.png" width="45%" alt="Predicted vs true positions for the four three-body models">
  &nbsp;
  <img src="censored-survival-prediction/figures/task3_y_vs_yhat.png" width="50%" alt="Predicted vs true survival time, censored and uncensored patients">
</p>

## Repository structure

```
.
├── three-body-trajectory-prediction/
│   ├── three_body_regression.ipynb
│   ├── figures/
│   └── data/                  # put the competition CSVs here (not included)
├── censored-survival-prediction/
│   ├── survival_censored_regression.ipynb
│   ├── figures/
│   └── data/
└── requirements.txt
```

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Each notebook reads its data from `./data` (see the `data/README.md` in each folder) and writes figures and submission
files to `./outputs`. They also run on Google Colab, where they mount Google Drive instead.
The notebooks are saved with their outputs, so they can be read on GitHub without running anything.
Both notebooks run end to end in a few minutes on a laptop CPU and reproduce the saved results exactly with the pinned versions.
`scikit-learn` is pinned to 1.6.1: the degree-11/14 polynomial regressions in the three-body notebook are
ill-conditioned (terms up to t¹⁴), and newer versions return a different least-squares solution (val RMSE ≈ 1.16 instead of 1.13).

In the three-body notebook, the slow, memory-heavy hyperparameter searches are behind `RUN_EXPERIMENTS = False`;
their results are recorded in the comments and in the saved outputs.

## Notes

- The competition data is not redistributed.
- Stack: Python, NumPy, pandas, scikit-learn, CatBoost, matplotlib/seaborn.
