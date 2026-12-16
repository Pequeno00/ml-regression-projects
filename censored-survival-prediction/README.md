# Survival-time prediction with censored data

Predict the survival time of patients from 7 clinical features (`Age, Sex, Stage, GeneticRisk, ProteinLevel, EnzymeLevel, TumorBurden`).

📓 **Notebook:** [`survival_censored_regression.ipynb`](survival_censored_regression.ipynb)

## What makes it hard

- **Right-censoring**: for 115 of the 204 labelled patients we only know they survived *at least* `SurvivalTime`.
- **Missing values**: \~20% missing in `Stage`, `ProteinLevel`, `EnzymeLevel` and `TumorBurden`, partly in correlated patterns.
- **Unlabelled data**: 136 of the 340 patients have no target at all.
- **Very small dataset**: only 89 patients have an exact survival time.

The metric is the **censored MSE**. Uncensored patients get the usual squared error; censored patients are only penalised when the
prediction falls *below* the known lower bound:

```
cMSE = mean( (1−c)·(y−ŷ)²  +  c·max(0, y−ŷ)² )
```

## Validation

With so few patients, a single hold-out split is unreliable: the validation MSE ranged from 4.2 to 25.1 across 100 random splits.
Every model is therefore scored with **5-fold CV repeated 10 times on the same 50 folds**, so models can be compared fold by fold
(paired comparison). Imputers and other transformations are always fit inside the training fold only.
Hyperparameters chosen in Task 4 use **nested CV**, so that the reported scores are not optimistic.

## Approach and results

| Step | Model | cMSE (mean ± std, 50 folds) |
|---|---|---|
| Baseline | Linear regression, 3 complete features, uncensored patients only | 18.03 ± 3.74 |
| Non-linear | kNN, k = 30 | 16.49 ± 3.30 |
| Imputation | Linear regression + IterativeImputer, **trained with censored patients** | 11.25 ± 2.05 |
| Native NaN + censoring | **CatBoost with AFT loss** (censored labels as intervals `[y, +∞)`) | 11.07 ± 2.21 |
| Semi-supervised | Missing-data PCA fit on labelled + unlabelled patients, linear regression on PC scores | 10.85 ± 1.90 |
| Custom loss | Gradient descent minimising the **cMSE directly**, on PC scores | 10.74 ± 2.10 |
| + feature transform | Same, with log of the skewed `ProteinLevel`/`EnzymeLevel` | **10.55 ± 2.22** |

![cMSE distribution over the 50 folds](figures/task3_cmse_boxplot.png)

## Takeaways

- **The biggest gain (18 → 11) came from using the censored patients in training**, not from the choice of model or imputer.
  Training only on patients who died teaches the model that survival times are short. Using the censoring bound as the target
  is biased low, but under the cMSE over-predicting a censored patient costs nothing.
- The choice of imputer barely mattered (11.25–11.61). Neither did adding a missing-value indicator.
- Survival-specific losses (CatBoost AFT, gradient descent on the cMSE) helped, but they were sensitive to tuning:
  the AFT model went from 11.1 to 19.0 when trained for too many iterations.
- Differences between the best models (\~0.5) are smaller than the fold-to-fold variation (\~2). Paired comparisons over the same
  folds are what tell a consistent improvement apart from noise.

![Missing-value correlation](figures/missing_data_heatmap.png)
