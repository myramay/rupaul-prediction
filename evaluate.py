import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from features import FEATURE_COLS, build_features

DATA_PATH = "data/drag_race_combined_dataset.csv"


def evaluate(train_seasons: list, test_seasons: list, path: str = DATA_PATH):
    """
    Train on train_seasons, evaluate on test_seasons.

    Metrics reported:
      - Accuracy
      - ROC-AUC
      - Ranking quality: did the actual winner rank in the top 3 per season?
    """
    df = pd.read_csv(path)
    df = build_features(df)

    train_df = df[df["season"].isin(train_seasons)]
    test_df = df[df["season"].isin(test_seasons)]

    X_train = train_df[FEATURE_COLS]
    y_train = train_df["is_winner"]
    X_test = test_df[FEATURE_COLS]
    y_test = test_df["is_winner"]

    model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"Train seasons : {train_seasons}")
    print(f"Test seasons  : {test_seasons}")
    print(f"\nAccuracy : {acc:.3f}")
    print(f"ROC-AUC  : {auc:.3f}")

    # Ranking quality — evaluated on each queen's final episode
    print("\nPer-season ranking (latest episode per queen):")
    print("-" * 55)

    latest = (
        test_df.sort_values("episode")
        .groupby(["season", "queen_name"], sort=False)
        .tail(1)
        .copy()
    )
    latest["win_probability"] = model.predict_proba(latest[FEATURE_COLS])[:, 1]

    all_correct = True
    for season in sorted(test_seasons):
        season_df = (
            latest[latest["season"] == season]
            .sort_values("win_probability", ascending=False)
            .reset_index(drop=True)
        )
        actual_winners = set(
            season_df[season_df["is_winner"] == 1]["queen_name"].tolist()
        )
        top3 = set(season_df.head(3)["queen_name"].tolist())
        winner_in_top3 = bool(actual_winners & top3)
        all_correct = all_correct and winner_in_top3

        print(f"\nSeason {season}  (winner in top 3: {winner_in_top3})")
        for rank, row in season_df.iterrows():
            marker = " ← WINNER" if row["queen_name"] in actual_winners else ""
            print(
                f"  {rank + 1}. {row['queen_name']:<28} "
                f"{row['win_probability']:.1%}{marker}"
            )

    print("\n" + "-" * 55)
    print(f"All winners ranked top 3: {all_correct}")

    return acc, auc


if __name__ == "__main__":
    # Train on all available historical seasons, test on the latest
    evaluate(train_seasons=[13, 14, 15, 16], test_seasons=[17])
