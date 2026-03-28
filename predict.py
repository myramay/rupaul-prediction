import pickle
import sys

import pandas as pd

from features import build_features

DATA_PATH = "data/drag_race_combined_dataset.csv"
MODEL_PATH = "model.pkl"


def load_model(path: str = MODEL_PATH) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(model_data: dict, df: pd.DataFrame, season: int = None) -> pd.DataFrame:
    """
    Generate win-probability rankings for the latest episode of each queen.

    Parameters
    ----------
    model_data : dict loaded from model.pkl
    df         : raw episode dataframe
    season     : if provided, restrict predictions to that season

    Returns
    -------
    DataFrame with queen_name, season, win_probability ranked descending.
    """
    df = build_features(df)

    if season is not None:
        df = df[df["season"] == season]

    # Use each queen's most recent episode as the prediction row
    latest = (
        df.sort_values("episode")
        .groupby(["season", "queen_name"], sort=False)
        .tail(1)
        .copy()
    )

    X = latest[model_data["features"]]
    latest["win_probability"] = model_data["model"].predict_proba(X)[:, 1]

    result = (
        latest[["queen_name", "season", "win_probability"]]
        .sort_values(["season", "win_probability"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return result


if __name__ == "__main__":
    # Optionally pass a season number as a CLI argument: python predict.py 17
    season_filter = int(sys.argv[1]) if len(sys.argv) > 1 else None

    model_data = load_model()
    df = pd.read_csv(DATA_PATH)

    result = predict(model_data, df, season=season_filter)

    header = (
        f"Season {season_filter} " if season_filter else "All seasons "
    ) + "— Win Probability Rankings"
    print(f"\n{header}")
    print("-" * 50)
    for _, row in result.iterrows():
        print(
            f"  {row['queen_name']:<28} S{int(row['season'])}  "
            f"{row['win_probability']:.1%}"
        )
