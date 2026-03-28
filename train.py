import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLS, build_features

DATA_PATH = "data/drag_race_combined_dataset.csv"
MODEL_PATH = "model.pkl"


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Validate critical fields
    required = ["queen_name", "season", "episode", "placement", "score", "is_winner"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df[required].isnull().any().any():
        raise ValueError("Null values found in critical columns.")

    df["season"] = df["season"].astype(int)
    df["episode"] = df["episode"].astype(int)
    df["score"] = df["score"].astype(int)
    df["is_winner"] = df["is_winner"].astype(int)
    return df


def episode_weights(df: pd.DataFrame) -> pd.Series:
    """
    Assign each row a weight proportional to how late in the season it falls.
    Episode 1 → low weight; finale → weight 1.0.
    This makes the model prioritise late-game trajectories over early ones.
    """
    season_max = df.groupby("season")["episode"].transform("max")
    return df["episode"] / season_max


def train(df: pd.DataFrame):
    df = build_features(df)

    X = df[FEATURE_COLS]
    y = df["is_winner"]
    w = episode_weights(df)

    # --- Baseline: Logistic Regression ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_scaled, y, sample_weight=w)

    # --- Improved: Random Forest ---
    rf = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42
    )
    rf.fit(X, y, sample_weight=w)

    return lr, scaler, rf


if __name__ == "__main__":
    df = load_data()
    lr, scaler, rf = train(df)

    # Save the Random Forest model (better generalisation) along with metadata
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": rf, "features": FEATURE_COLS}, f)

    print("Model trained and saved to model.pkl")

    # Feature importance from the Random Forest
    importances = (
        pd.Series(rf.feature_importances_, index=FEATURE_COLS)
        .sort_values(ascending=False)
    )
    print("\nFeature importances (Random Forest):")
    for feat, imp in importances.items():
        print(f"  {feat:<22} {imp:.4f}")
