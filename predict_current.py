"""
predict_current.py — Live leaderboard for an ongoing season.

Usage:
    python predict_current.py                          # defaults to data/season18_dataset.csv
    python predict_current.py data/season18_dataset.csv
"""

import pickle
import sys

import pandas as pd

from features import build_features

MODEL_PATH = "model.pkl"
DEFAULT_CSV = "data/season18_dataset.csv"
SCORE_MAP = {"WIN": 3, "HIGH": 2, "SAFE": 1, "BTM": -1, "ELIM": -2}


def load_current_season(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"queen_name", "season", "episode", "placement"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    if "score" not in df.columns:
        df["score"] = df["placement"].map(SCORE_MAP)
    if "running_score" not in df.columns:
        df = df.sort_values(["queen_name", "episode"])
        df["running_score"] = df.groupby("queen_name")["score"].cumsum()
    if "is_winner" not in df.columns:
        df["is_winner"] = 0

    return df


def get_probabilities(model_data: dict, df: pd.DataFrame) -> pd.Series:
    featured = build_features(df)
    X = featured[model_data["features"]]
    featured = featured.copy()
    featured["win_probability"] = model_data["model"].predict_proba(X)[:, 1]
    return featured.set_index(["queen_name", "episode"])["win_probability"]


def build_results(df: pd.DataFrame, all_probs: pd.Series) -> pd.DataFrame:
    df_sorted = df.sort_values(["queen_name", "episode"])

    # Latest and second-to-last episode per queen (for weekly change)
    df_sorted["_ep_rank"] = (
        df_sorted.groupby("queen_name")["episode"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    latest = df_sorted[df_sorted["_ep_rank"] == 1].drop(columns="_ep_rank")
    previous = df_sorted[df_sorted["_ep_rank"] == 2].drop(columns="_ep_rank")

    records = []
    for _, row in latest.iterrows():
        curr = all_probs.get((row["queen_name"], row["episode"]), float("nan"))
        prev_rows = previous[previous["queen_name"] == row["queen_name"]]
        if not prev_rows.empty:
            prev_ep = int(prev_rows.iloc[0]["episode"])
            prev = all_probs.get((row["queen_name"], prev_ep), float("nan"))
            change = curr - prev
        else:
            change = float("nan")
        records.append({
            "queen_name": row["queen_name"],
            "episode": row["episode"],
            "placement": row["placement"],
            "win_probability": curr,
            "change": change,
        })

    return (
        pd.DataFrame(records)
        .sort_values("win_probability", ascending=False)
        .reset_index(drop=True)
    )


def print_leaderboard(results: pd.DataFrame, path: str) -> None:
    latest_ep = int(results["episode"].max())
    season = pd.read_csv(path)["season"].iloc[0] if "season" in pd.read_csv(path).columns else "?"

    active = results[results["placement"] != "ELIM"]
    eliminated = results[results["placement"] == "ELIM"]

    print(f"\nSeason {season} — Live Leaderboard (through Episode {latest_ep})")
    print("─" * 58)
    print(f"  {'Rank':<5} {'Queen':<24} {'Probability':>11}  {'Change':>9}")
    print("─" * 58)

    for rank, row in enumerate(active.itertuples(), start=1):
        if pd.isna(row.change):
            change_str = "    (new)"
        else:
            sign = "+" if row.change >= 0 else ""
            arrow = "↑" if row.change > 0.001 else ("↓" if row.change < -0.001 else "→")
            change_str = f"{sign}{row.change:.1%} {arrow}"
        print(f"  {rank:<5} {row.queen_name:<24} {row.win_probability:>10.1%}  {change_str:>9}")

    print("─" * 58)

    if not eliminated.empty:
        print(f"  Eliminated: {', '.join(eliminated['queen_name'].tolist())}")

    print(f"\n  Still competing : {len(active)}")
    print(f"  Eliminated      : {len(eliminated)}")
    print(f"  Episodes aired  : {latest_ep}")


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CSV

    with open(MODEL_PATH, "rb") as f:
        model_data = pickle.load(f)

    df = load_current_season(csv_path)
    all_probs = get_probabilities(model_data, df)
    results = build_results(df, all_probs)
    print_leaderboard(results, csv_path)


if __name__ == "__main__":
    main()
