# Drag Race Winner Predictor

A command-line ML pipeline that predicts RuPaul's Drag Race season winners from episode-by-episode performance data.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Train the model on historical seasons (13–17)
python train.py

# Predict win probabilities across all historical seasons
python predict.py

# Predict for a specific season
python predict.py 16

# Live leaderboard for an ongoing season
python predict_current.py                            # uses data/season18_dataset.csv
python predict_current.py data/season18_dataset.csv  # explicit path

# Evaluate cross-season accuracy (train S13–16, test S17)
python evaluate.py
```

## Data

| File | Description |
|---|---|
| `data/drag_race_combined_dataset.csv` | Historical data, Seasons 13–17 |
| `data/season18_dataset.csv` | Current season data (update weekly) |

**CSV schema:** `queen_name, season, episode, placement, score, running_score, is_winner`

**Placement values:** `WIN` · `HIGH` · `SAFE` · `BTM` · `ELIM`

## Project structure

```
drag-race-ai/
├── data/
│   ├── drag_race_combined_dataset.csv
│   └── season18_dataset.csv
├── features.py        # feature engineering
├── train.py           # model training
├── predict.py         # historical season predictions
├── predict_current.py # live season leaderboard
├── evaluate.py        # cross-season evaluation
├── model.pkl          # saved trained model
└── requirements.txt
```

## Updating live predictions

Add new episode rows to `data/season18_dataset.csv` as episodes air, then re-run:

```bash
python predict_current.py
```
