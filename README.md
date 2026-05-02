# Nordeus Data Science Challenge — Predicting Clan Success

Solution for the **Nordeus Job Fair 2026 Data Science Challenge**: predicting which
Association (clan) wins a weekend tournament match in Top Eleven, using historical
member statistics and match data.

---

## Project Structure

```
.
├── data/                                        # not tracked in git
│   ├── member_stats_training.csv
│   ├── clan_matches_training.csv
│   ├── member_stats_test.csv
│   ├── clan_matches_test.csv
│   ├── match_features_agg_training.csv          # produced by 02
│   ├── match_features_agg_test.csv              # produced by 02
│   ├── match_features_matchup_training.csv      # produced by 03
│   ├── match_features_matchup_test.csv          # produced by 03
│   ├── match_features_regression_training.csv   # produced by 06
│   ├── match_features_regression_test.csv       # produced by 06
│   └── models.joblib                            # produced by 04
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering_aggregated.ipynb
│   ├── 03_feature_engineering_matchup.ipynb
│   ├── 04_modeling.ipynb
│   ├── 05_advisor.ipynb
│   ├── 06_regression_fe.ipynb
│   └── 07_regression_modeling.ipynb
├── src/
│   ├── preprocessing.py  # preprocess_member_stats
│   └── features.py       # aggregate_clan_features, build_match_features
├── clan_winner_predictions.csv                  # final submission file
└── requirements.txt
```

---

## Notebooks

### 1. Exploratory Data Analysis
**File:** `01_eda.ipynb`

- Data quality checks: no missing values, no duplicate rows, all clans have exactly 6 members.
- Univariate and bivariate distributions for all member-level features.
- Target variable (`clan_winner`) is perfectly balanced (~50/50).
- Key cleaning decisions:
  - 1 negative `avg_stars_top_11_players` value → replaced with clan median.
  - `clan_multiplier == 0` (~0.79% of players) → flagged as `is_new_player` (zero points contribution).
  - Extreme outliers in `training_count_last_28_days` → capped at 99th percentile and flagged as `is_suspicious_trainer`.

### 2. Feature Engineering — Aggregated Features
**File:** `02_feature_engineering_aggregated.ipynb`

Aggregates member-level stats to one row per clan:
- Mean / std for all numerical features.
- Min / max for key features: stars, multiplier, training count, training bonus, cohort age.
- Payment segment: ordinal-encoded, aggregated as mean + max.
- Boolean flags (payer, new player, suspicious trainer): count per clan.
- Derived features: `star_gap_top11_vs_mean`, `scoring_potential` (total multiplier × avg stars).

For each match, computes **delta features** (clan\_1 − clan\_2) for every aggregated column.
Training p99 is computed once and reused on the test set to avoid data leakage.

### 3. Feature Engineering — 1v1 Matchup Features
**File:** `03_feature_engineering_matchup.ipynb`

Domain-aware alternative: sorts members by strength (stars) and creates rank-specific
features (rank\_1 through rank\_6) that directly mirror the tournament pairing logic.
Also adds **weighted matchup features** (stars advantage × mean multiplier at each rank)
to capture that winning a high-multiplier slot matters more than winning a low-multiplier one.

> Evaluated during modeling but excluded from the final ensemble — the meta-model
> assigned it near-zero weight, meaning the aggregated features already capture this signal.

### 4. Modeling — Binary Classification (Final Model)
**File:** `04_modeling.ipynb`

Three gradient boosting classifiers trained on the aggregated feature set:

| Model | CV Accuracy | Holdout Accuracy |
|---|---|---|
| XGBoost | 0.5885 | 0.5902 |
| LightGBM | 0.5883 | 0.5875 |
| CatBoost | 0.5867 | 0.5865 |
| **Stacked (meta: Logistic Regression)** | — | **0.5891** |

Hyperparameters tuned via `GridSearchCV` (3-fold, 72 candidates per model).
Final models are retrained on the full training set and used to generate predictions.
Trained artifacts are persisted to `data/models.joblib` for the advisor notebook.

### 5. Smart Clan Advisor (Bonus Task)
**File:** `05_advisor.ipynb`

A counterfactual advisory system that tells a clan manager **exactly what to change**
and **who should change it** to improve their tournament win rate.

**How it works:**
1. For each candidate intervention (e.g., "boost the least-active member's login days"),
   the advisor modifies the relevant member-level rows.
2. Re-aggregates to clan-level features using the same pipeline as notebook 02.
3. Predicts the new win probability **against a representative opponent** using the trained ensemble.
4. Reports the Δ win probability vs. the unmodified baseline.

**Opponent calibration:** instead of a fixed population median, recommendations are computed
against the average of the clan's last 5 real opponents (`get_representative_opponent(clan_id, n=5)`).
This ensures advice is calibrated to the clan's actual competitive tier — a strong clan's opponents
are systematically stronger than the median, and a weak clan's are weaker. In this dataset each
clan plays exactly one match, so that single opponent serves as the stand-in for the 5-match average.
Falls back to the population median for clans with no match history.

**Actionable interventions tested:**
| Intervention | Description |
|---|---|
| `boost_weakest_activity` | Bring the least-active member to full activity (28 / 7 days) |
| `boost_all_activity` | Bring all members to full activity |
| `boost_weakest_training` | Bring the least-trained member up to the clan median |
| `boost_all_training_30pct` | Increase training count by 30% for all members |
| `boost_training_bonus_plus2` | Increase avg training bonus by +2 for all members |
| `improve_weakest_player_stars` | Bring the weakest player's star rating up to the clan median |
| `improve_all_top3_plus1` | Improve top-3 player quality by +1 star for all members |

**Non-actionable features deliberately excluded:** `clan_multiplier` (prior-season league rank),
`cohort_day` (account age), `is_payer_lifetime`, country/platform.

**Example outputs** (baseline reflects the actual historical opponent, not a median):

*Weak clan (bottom 0th percentile by scoring potential):*
- Opponent: clan_7601 (weaker than median → baseline 51%)
- Best intervention: `boost_training_bonus_plus2` → **60.8%** (+9.7 pp)

*Median clan (50th percentile):*
- Opponent: clan_23448 (near-equal strength → baseline 50%)
- Best intervention: `boost_training_bonus_plus2` → **59.7%** (+9.3 pp)

*Strong clan (top 100th percentile):*
- Opponent: clan_352 (stronger than median → baseline 37%)
- Best intervention: `boost_training_bonus_plus2` → **45.0%** (+7.9 pp); all other interventions < 0.1 pp

### 6. Feature Engineering — Regression Approach
**File:** `06_regression_fe.ipynb`

Focused feature set for predicting `points_margin = clan_1_points − clan_2_points`
instead of the binary winner. Only features with a direct mechanical link to match points
are included (14 clan-level aggregates + 4 derived → 18 delta features), dropping
payment data, cohort age, and other indirect signals.

Key finding: every delta feature correlates ~24% more strongly with `points_margin`
than with the binary target (mean |corr| 0.125 vs 0.101). Top predictors:
`delta_training_bonus` (0.226), `delta_active28_min` (0.210), `delta_stars11_min` (0.195).

### 7. Modeling — Regression Approach
**File:** `07_regression_modeling.ipynb`

XGBoost, LightGBM, and CatBoost regressors trained to predict `points_margin`;
winner derived as `sign(predicted_margin) > 0 → clan_1 wins`. A LogisticRegression
meta-model is stacked on out-of-fold margin predictions.

| Model | Holdout Accuracy |
|---|---|
| Ridge (linear baseline) | 0.5741 |
| XGBoost Regressor | 0.5768 |
| LightGBM Regressor | 0.5793 |
| CatBoost Regressor | 0.5768 |
| Stacked (meta: Logistic Regression) | 0.5774 |
| **Binary stacked (notebook 04)** | **0.5891** |

**Conclusion:** the regression approach underperforms by ~1.2 pp. Optimal tree depth
remained at 2 for all regressors — the decision boundary is shallow regardless of
target type, so the richer continuous signal does not add usable complexity. The
stronger raw correlation with `points_margin` does not translate to better winner
prediction because the margin is noise-dominated for small differences (σ = 36 points).
The binary stacked ensemble from notebook 04 remains the final submission.

---

## Requirements

```bash
pip install -r requirements.txt
```
