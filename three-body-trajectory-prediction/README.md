# Three-body trajectory prediction

Three bodies with equal mass start at rest and move under their mutual gravity. Given the **initial positions** and a time **t**,
predict the `(x, y)` position of each body at time *t* (6 targets), without simulating the physics.

📓 **Notebook:** [`three_body_regression.ipynb`](three_body_regression.ipynb)

## Data

5000 simulated trajectories × 257 time steps (t ∈ [0, 10]), \~1.3M rows. Metric: RMSE over the 6 coordinates.

## Approach

**1. Cleaning and splitting**
- 947 trajectories end in a collision, after which the rows are all zeros; these rows are cut (−15% of the data).
- Each row becomes `(t, initial positions) → positions at t`.
- The split is done **by trajectory** (70/20/10), stratified by "had a collision". Consecutive rows of the same
  trajectory are almost identical, so a row-level split would leak information between train and validation.

**2. Baseline and polynomial regression**
- Linear regression → polynomial regression. Degree 5 on 7 features already gives 791 columns, so the degree was
  selected on random subsamples of the training set.

**3. Feature selection and engineering**
- The initial conditions follow fixed rules: body 1 always starts at (1, 0), and the centre of mass is at the origin
  (`x0_3 = −1 − x0_2`, `y0_3 = −y0_2`). This was checked on both train and test.
  So **7 features reduce to 3** (`t, x0_2, y0_2`) with the same predictions.
- With fewer inputs, the polynomial degree could go from 5 to 14. To stay under the RAM limit, the training sample was
  scaled so that rows × columns stayed constant. A higher degree on 24% of the rows beat degree 8 on all of them.
- Physics-inspired features were added: pairwise distances, `1/r`, `1/r²`, initial energy and triangle-shape ratios. Only
  `1/r₁₃²` helped inside the polynomial, since the force (and so the early motion, ∝ t²/r²) depends on it.

**4. Non-parametric model (kNN)**
- kNN on `(t, x0_2, y0_2)` with distance weighting (k = 30), selected on the validation set.
- kNN does not need the `1/r²` feature, because it already approximates any function of the inputs locally.

## Results

| Model | RMSE val | RMSE test (local) |
|---|---|---|
| Linear regression, 7 features | 1.404 | 1.366 |
| Polynomial, degree 5 | 1.263 | 1.251 |
| Polynomial, degree 11, 3 features + `1/r₁₃²` | 1.127 | 1.121 |
| **kNN, k = 30, distance-weighted** | **1.029** | **0.991** |

![Predicted vs true position for each coordinate and model](figures/task1_2_3_vs_task4.png)

The parametric models shrink towards the centre and miss large excursions. kNN follows the diagonal even for extreme
positions, because it copies real neighbouring trajectories. It also makes the largest individual errors in chaotic regions
(close encounters between two bodies), where neighbouring trajectories diverge.
