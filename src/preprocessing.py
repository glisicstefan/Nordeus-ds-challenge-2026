import numpy as np
import pandas as pd


def preprocess_member_stats(member_stats: pd.DataFrame, training_p99: float | None = None):
    """
    Clean and enrich raw member-level data.

    Steps:
    - Replace any negative star values with the clan median (dropping the row would
      break the fixed 6-member clan structure).
    - Flag players with clan_multiplier == 0 as new players (no prior league season,
      so they contribute 0 points to the clan's tournament score).
    - Flag and cap extreme outliers in training_count_last_28_days at the 99th
      percentile (computed from training data, passed in to avoid data leakage on test).
    - Ordinal-encode dynamic_payment_segment so gradient boosters can use it directly.

    Parameters
    ----------
    member_stats : pd.DataFrame
        Raw member-level rows.
    training_p99 : float, optional
        99th-percentile cap for training_count_last_28_days.  Must be supplied when
        processing the test set so the same threshold is used.  When None it is
        computed from the supplied DataFrame (training-data use case).

    Returns
    -------
    df : pd.DataFrame
        Cleaned and enriched copy of the input.
    training_p99 : float
        The threshold that was used (for passing to subsequent test-set calls).
    """
    df = member_stats.copy()

    for col in ["avg_stars_top_11_players", "avg_stars_top_3_players"]:
        negative_mask = df[col] < 0
        if negative_mask.sum() > 0:
            clan_median = df.groupby("clan_id")[col].transform("median")
            df.loc[negative_mask, col] = clan_median[negative_mask]

    df["is_new_player"] = (df["clan_multiplier"] == 0).astype(int)

    if training_p99 is None:
        training_p99 = df["training_count_last_28_days"].quantile(0.99)
    df["is_suspicious_trainer"] = (df["training_count_last_28_days"] > training_p99).astype(int)
    df["training_count_last_28_days"] = df["training_count_last_28_days"].clip(upper=training_p99)

    payment_order = {
        "Negative":    0,
        "0) NonPayer": 1,
        "1) ExPayer":  2,
        "2) Minnow":   3,
        "3) Dolphin":  4,
        "4) Whale":    5,
    }
    df["payment_segment_encoded"] = df["dynamic_payment_segment"].map(payment_order)

    return df, training_p99
