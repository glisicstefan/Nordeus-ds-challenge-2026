import numpy as np
import pandas as pd


def aggregate_clan_features(member_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate member-level features to one row per clan.

    Aggregation strategy
    --------------------
    - Most numerical features: mean + std
    - Key features (stars, multiplier, training, bonus, cohort): also min + max
    - clan_multiplier: sum instead of mean (used in scoring_potential)
    - Boolean flags (payer, suspicious, new_player): sum = count of members with the flag
    - Payment segment (ordinal): mean + max

    Derived features added after aggregation
    -----------------------------------------
    - star_gap_top11_vs_mean  : best member's stars minus clan average (top-heaviness)
    - scoring_potential       : total multiplier × average stars (expected points ceiling)

    Parameters
    ----------
    member_stats : pd.DataFrame
        Preprocessed member-level data (output of preprocess_member_stats).

    Returns
    -------
    pd.DataFrame
        One row per clan_id with all aggregated and derived features.
    """
    num_cols = member_stats.select_dtypes(include=[np.number]).columns.tolist()

    special_cols = {
        "clan_multiplier",
        "training_count_last_28_days",
        "payment_segment_encoded",
        "is_payer_lifetime",
        "is_suspicious_trainer",
        "is_new_player",
    }
    base_num_cols = [c for c in num_cols if c not in special_cols]

    agg_dict: dict = {col: ["mean", "std"] for col in base_num_cols}

    for col in ["clan_multiplier", "training_count_last_28_days",
                "avg_stars_top_11_players", "avg_training_bonus", "cohort_day"]:
        agg_dict[col] = ["sum", "std", "min", "max"] if col == "clan_multiplier" \
            else ["mean", "std", "min", "max"]

    agg_dict["payment_segment_encoded"] = ["mean", "max"]
    agg_dict["is_payer_lifetime"]        = "sum"
    agg_dict["is_suspicious_trainer"]   = "sum"
    agg_dict["is_new_player"]           = "sum"

    clan_features = member_stats.groupby("clan_id").agg(agg_dict)
    clan_features.columns = ["_".join(col).strip("_") for col in clan_features.columns.values]
    clan_features = clan_features.reset_index()

    nan_count = clan_features.isnull().sum().sum()
    if nan_count > 0:
        clan_features = clan_features.fillna(0)

    clan_features["star_gap_top11_vs_mean"] = (
        clan_features["avg_stars_top_11_players_max"]
        - clan_features["avg_stars_top_11_players_mean"]
    )
    clan_features["scoring_potential"] = (
        clan_features["clan_multiplier_sum"]
        * clan_features["avg_stars_top_11_players_mean"]
    )

    return clan_features


def build_match_features(
    clan_matches: pd.DataFrame,
    clan_features: pd.DataFrame,
    is_training: bool = True,
) -> pd.DataFrame:
    """
    Build a match-level feature matrix by merging clan-level features and
    computing delta features (clan_1 - clan_2) for every aggregated column.

    Parameters
    ----------
    clan_matches : pd.DataFrame
        Match table with at minimum clan_1_id and clan_2_id columns.
        If is_training=True, must also contain clan_winner, clan_1_points,
        clan_2_points.
    clan_features : pd.DataFrame
        One-row-per-clan aggregated features (output of aggregate_clan_features).
    is_training : bool
        When True, drops the post-match point columns (data leakage prevention)
        and keeps clan_winner as the target column.

    Returns
    -------
    pd.DataFrame
        One row per match.  Contains delta_* features for each aggregated column.
        Raw _c1 / _c2 absolute values are dropped (only deltas are kept).
    """
    feature_cols = [c for c in clan_features.columns if c != "clan_id"]

    match_data = clan_matches.merge(
        clan_features, left_on="clan_1_id", right_on="clan_id"
    ).drop(columns="clan_id")

    match_data = match_data.merge(
        clan_features, left_on="clan_2_id", right_on="clan_id",
        suffixes=("_c1", "_c2"),
    ).drop(columns="clan_id")

    for col in feature_cols:
        c1, c2 = f"{col}_c1", f"{col}_c2"
        if c1 in match_data.columns and c2 in match_data.columns:
            match_data[f"delta_{col}"] = match_data[c1] - match_data[c2]

    drop_cols = ["clan_1_id", "clan_2_id"]
    drop_cols += [c for c in match_data.columns if c.endswith("_c1") or c.endswith("_c2")]
    if is_training:
        drop_cols += ["clan_1_points", "clan_2_points"]

    return match_data.drop(columns=[c for c in drop_cols if c in match_data.columns])
