# Wine Classification

Classify wines by cultivar from chemical analysis measurements.

Part of a bachelor-level machine learning projects collection by **Muhammad Bilal**.

## Dataset

Wine dataset (`sklearn.datasets.load_wine`): 178 wines, 13 chemical features (alcohol, malic acid, ash, flavonoids, etc.), 3 cultivars.

## Models

- Logistic Regression
- Random Forest
- XGBoost
- MLP Neural Network

## Approach

- Train/test split (80/20) with a fixed random seed, so results are reproducible.
- Feature scaling (`StandardScaler`) for linear models and neural networks, which need it; tree-based models (Random Forest, XGBoost) use the original features.
- All models are evaluated on the same held-out test set for a fair comparison.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

## Results

Real results from an actual local run of `main.py` are in [`results.md`](results.md). Best model by accuracy: Random Forest. Run `python main.py` to reproduce them.

## Project structure

```
.
├── main.py            # training and evaluation code
├── requirements.txt   # Python dependencies
├── results.md         # real run output (where included)
└── README.md
```

## Author

Muhammad Bilal ([@muhammadbilal1010](https://github.com/muhammadbilal1010))
