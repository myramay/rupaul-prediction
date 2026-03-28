import pandas as pd

FEATURE_COLS = [
    'total_wins',
    'total_bottoms',
    'win_rate',
    'bottom_rate',
    'episodes_survived',
    'rolling_avg_score',   # avg score over last 3 episodes
    'recent_wins',         # win count over last 3 episodes
    'recent_trend',
    'consistency_score',
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features to the episode-level dataframe.

    All features are computed using only data up to the current episode
    (cumulative/expanding/rolling), so there is no data leakage.

    Parameters
    ----------
    df : DataFrame with columns queen_name, season, episode, placement, score, is_winner

    Returns
    -------
    DataFrame with FEATURE_COLS added, sorted by season / queen_name / episode.
    """
    df = df.sort_values(['season', 'queen_name', 'episode']).copy()

    grp = df.groupby(['season', 'queen_name'], sort=False)

    # Cumulative win and bottom counts (no leakage: cumsum shifts naturally)
    df['total_wins'] = grp['placement'].transform(lambda x: x.eq('WIN').cumsum())
    df['total_bottoms'] = grp['placement'].transform(lambda x: x.eq('BTM').cumsum())

    # How many episodes this queen has appeared in up to this point
    df['episodes_survived'] = grp.cumcount() + 1

    df['win_rate'] = df['total_wins'] / df['episodes_survived']
    df['bottom_rate'] = df['total_bottoms'] / df['episodes_survived']

    # Rolling average score over the last 3 episodes
    df['rolling_avg_score'] = grp['score'].transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )

    # Win count over the last 3 episodes
    df['recent_wins'] = grp['placement'].transform(
        lambda x: x.eq('WIN').rolling(3, min_periods=1).sum()
    )

    # Score difference from the previous episode (momentum)
    df['recent_trend'] = grp['score'].transform(lambda x: x.diff().fillna(0))

    # Expanding standard deviation of scores (consistency; 0 when only 1 episode)
    df['consistency_score'] = grp['score'].transform(
        lambda x: x.expanding().std().fillna(0)
    )

    return df
