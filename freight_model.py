"""Freight rate prediction pipeline.

    python freight_model.py            # validate, fit, predict, run score.py
    python freight_model.py --fast     # skip the monthly walk-forward folds

The idea in four lines
----------------------
1. Predict log(rate per mile), then multiply back by distance.
2. A small linear model explains how the price level moves over time (market index,
   yearly trend, climb towards the end of each quarter). Linear, so it can extrapolate.
3. LightGBM explains what is left: distance, equipment, weight, geography.
4. Validate only on loads that are later than the training loads, like the real task.

Results go to ./outputs (metrics.json, holdout predictions, figures).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
SEED = 42

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
WEIGHT_CAP = 47_500.0
DISTANCE_EDGES = [250, 500, 750, 1000, 1500, 2000, 2500]
OUTLIER_LOW, OUTLIER_HIGH = 0.4, 2.5  # allowed ratio to the typical rate/mile
TREND_START = pd.Timestamp("2025-01-01")
HOLDOUT_START = pd.Timestamp("2025-09-01")

# What the load is (handled by the trees).
LOAD_FEATURES = [
    "distance", "log_distance", "inv_distance", "haversine", "circuity",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "d_lat", "d_lon", "bearing_sin", "bearing_cos",
    "weight", "weight_missing", "weight_was_negative", "weight_at_cap",
]
# When the load moves (handled by the linear time model).
TIME_FEATURES = ["log_market", "trend_years", "quarter_end_ramp"]

# quote_signal is deliberately in neither list. Its correlation with the rate flips sign
# between months, and in Nov-Dec its usual structure is gone, so nothing learned from it
# would carry over. One comparison model uses it to show the effect.

TE_GROUPS = {"pickup": ["pickup"], "delivery": ["delivery"], "lane": ["pickup", "delivery"]}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------------------
# 1. Load and audit
# ---------------------------------------------------------------------------


def find_file(*names: str) -> Path:
    """Look in ./data and the project root, accepting - or _ spellings."""
    for name in names:
        for base in (ROOT / "data", ROOT):
            if (base / name).is_file():
                return base / name
    raise FileNotFoundError(f"None of {names} found in {ROOT / 'data'} or {ROOT}")


def load_raw():
    paths = {
        "train": find_file("train_test.csv", "train-test.csv"),
        "validation": find_file("validation.csv"),
        "template": find_file("validation_predictions_template.csv", "validation-predictions-template.csv"),
        "december": find_file("december_chart_inputs.csv", "december-chart-inputs.csv"),
    }
    train = pd.read_csv(paths["train"], parse_dates=["date"])
    valid = pd.read_csv(paths["validation"], parse_dates=["date"])
    december = pd.read_csv(paths["december"])  # dates stay as text so the file format is kept
    return train, valid, december, paths


def data_quality_report(df: pd.DataFrame) -> dict:
    report = {
        "rows": len(df),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "duplicate_load_id": int(df["load_id"].duplicated().sum()),
        "duplicate_feature_rows": int(df.drop(columns="load_id").duplicated().sum()),
        "missing_weight": int(df["weight"].isna().sum()),
        "missing_market_index": int(df["market_index"].isna().sum()),
        "negative_weight": int((df["weight"] < 0).sum()),
        "weight_at_cap": int((df["weight"].abs() >= WEIGHT_CAP).sum()),
        "n_cities": int(pd.concat([df["pickup"], df["delivery"]]).nunique()),
        "n_lanes": int(df.groupby(["pickup", "delivery"]).ngroups),
    }
    if "posted_rate" in df:
        report["rate_outliers"] = int(flag_rate_outliers(df).sum())
    return report


# ---------------------------------------------------------------------------
# 2. Clean and build features
# ---------------------------------------------------------------------------


def build_market_daily(*frames: pd.DataFrame) -> pd.Series:
    """Average market_index per day. Uses features only, never rates."""
    both = pd.concat([f[["date", "market_index"]] for f in frames])
    return both.groupby("date")["market_index"].mean()


def clean(df: pd.DataFrame, market_daily: pd.Series) -> pd.DataFrame:
    out = df.copy()
    # Negative weights have normal magnitudes, so they are sign errors.
    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight"] = out["weight"].abs()
    out["weight_missing"] = out["weight"].isna().astype(int)  # NaN is kept; LightGBM handles it
    out["weight_at_cap"] = (out["weight"] >= WEIGHT_CAP).astype(int)
    # market_index barely varies within a day, so the day's average is a good fill.
    out["market_index"] = out["market_index"].fillna(out["date"].map(market_daily))
    return out


def haversine(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Straight-line distance in miles between two points on the globe."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # Load features.
    out["log_distance"] = np.log(out["distance"])
    out["inv_distance"] = 1.0 / out["distance"]  # a fixed cost per load, spread over the miles
    out["haversine"] = haversine(out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"])
    out["circuity"] = out["distance"] / out["haversine"].clip(lower=1.0)
    out["d_lat"] = out["delivery_lat"] - out["pickup_lat"]
    out["d_lon"] = out["delivery_lon"] - out["pickup_lon"]
    bearing = np.arctan2(out["d_lat"], out["d_lon"])
    out["bearing_sin"], out["bearing_cos"] = np.sin(bearing), np.cos(bearing)
    # Time features.
    date = out["date"].dt
    out["log_market"] = np.log(out["market_index"])
    out["trend_years"] = (out["date"] - TREND_START).dt.days / 365.0
    # 0 in normal months; rises from ~0 to 1 through March, June, September and December.
    out["quarter_end_ramp"] = np.where(date.month % 3 == 0, date.day / date.days_in_month, 0.0)
    return out


def prepare(df: pd.DataFrame, market_daily: pd.Series) -> pd.DataFrame:
    return add_features(clean(df, market_daily))


# ---------------------------------------------------------------------------
# 3. Target helpers
# ---------------------------------------------------------------------------


def load_type_keys(df: pd.DataFrame) -> list[np.ndarray]:
    """Group loads by equipment and distance band."""
    return [df["equipment"].to_numpy(), np.digitize(df["distance"], DISTANCE_EDGES)]


def flag_rate_outliers(df: pd.DataFrame) -> pd.Series:
    """Rate/mile far from the median for the same equipment and distance band."""
    rpm = df["posted_rate"] / df["distance"]
    ratio = rpm / rpm.groupby(load_type_keys(df)).transform("median")
    return (ratio < OUTLIER_LOW) | (ratio > OUTLIER_HIGH)


def log_rpm(df: pd.DataFrame) -> pd.Series:
    return np.log(df["posted_rate"] / df["distance"])


def remove_load_type(df: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Subtract the equipment x distance-band median, so loads of any type are comparable."""
    return y - y.groupby(load_type_keys(df)).transform("median")


class TargetEncoder:
    """Average price premium of each pickup city, delivery city and lane.

    * Smoothed: (sum + 20 * overall mean) / (count + 20), so rare lanes stay near the mean.
    * Out-of-fold on training rows: no row helps compute its own feature (no leakage).
    * Cities and lanes never seen in training get the overall mean.
    """

    def __init__(self, smoothing: float = 20.0, n_splits: int = 5):
        self.smoothing, self.n_splits = smoothing, n_splits
        self.columns = [f"te_{name}" for name in TE_GROUPS]

    @staticmethod
    def _key(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        return df[cols[0]].to_numpy() if len(cols) == 1 else (df[cols[0]] + "|" + df[cols[1]]).to_numpy()

    def _learn(self, df: pd.DataFrame, target: pd.Series) -> dict:
        mean = float(target.mean())
        tables = {"mean": mean}
        for name, cols in TE_GROUPS.items():
            g = target.groupby(self._key(df, cols)).agg(["sum", "count"])
            tables[name] = (g["sum"] + self.smoothing * mean) / (g["count"] + self.smoothing)
        return tables

    def _apply(self, df: pd.DataFrame, tables: dict) -> pd.DataFrame:
        out = {f"te_{name}": pd.Series(self._key(df, cols)).map(tables[name]).fillna(tables["mean"]).to_numpy()
               for name, cols in TE_GROUPS.items()}
        return pd.DataFrame(out, index=df.index)

    def fit_transform(self, df: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
        encoded = np.zeros((len(df), len(self.columns)))
        for fit_rows, other_rows in KFold(self.n_splits, shuffle=True, random_state=SEED).split(df):
            tables = self._learn(df.iloc[fit_rows], target.iloc[fit_rows])
            encoded[other_rows] = self._apply(df.iloc[other_rows], tables).to_numpy()
        self.tables_ = self._learn(df, target)  # used later for new loads
        return pd.DataFrame(encoded, index=df.index, columns=self.columns)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._apply(df, self.tables_)


def build_matrix(df: pd.DataFrame, encoded: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    X = pd.concat([df[features], encoded], axis=1)
    X["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)
    return X


# ---------------------------------------------------------------------------
# 4. Models. Each has fit(df) and predict(df) -> dollars
# ---------------------------------------------------------------------------


class MedianBaseline:
    """Median rate/mile for the equipment and distance band, times distance."""

    def fit(self, df: pd.DataFrame) -> "MedianBaseline":
        self.table_ = (df["posted_rate"] / df["distance"]).groupby(load_type_keys(df)).median()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays(load_type_keys(df))
        return self.table_.reindex(keys).to_numpy() * df["distance"].to_numpy()


class RidgeModel:
    """Linear model on all load and time features."""

    def fit(self, df: pd.DataFrame) -> "RidgeModel":
        y = log_rpm(df)
        self.encoder_ = TargetEncoder()
        X = self._matrix(df, self.encoder_.fit_transform(df, remove_load_type(df, y)))
        numeric = [c for c in X.columns if c != "equipment"]
        self.model_ = make_pipeline(
            ColumnTransformer([
                ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
                ("cat", OneHotEncoder(), ["equipment"]),
            ]),
            Ridge(alpha=1.0),
        ).fit(X, y)
        return self

    @staticmethod
    def _matrix(df: pd.DataFrame, encoded: pd.DataFrame) -> pd.DataFrame:
        return build_matrix(df, encoded, LOAD_FEATURES + TIME_FEATURES)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self._matrix(df, self.encoder_.transform(df))
        return np.exp(self.model_.predict(X)) * df["distance"].to_numpy()


LGBM_PARAMS = dict(
    n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=SEED, verbose=-1,
)


class LightGBMModel:
    """LightGBM on log(rate per mile), optionally on top of a linear time model.

    time_model=True (the final model):
        log(rate/mile) = linear(market, trend, quarter-end ramp) + trees(load features)
        Trees predict averages of past loads, so alone they cannot continue a trend.
    time_model=False (comparison): the trees only get the market index as a time signal.
    """

    def __init__(self, time_model: bool = True, extra: tuple[str, ...] = ()):
        self.time_model = time_model
        self.features = LOAD_FEATURES + list(extra) + ([] if time_model else ["log_market"])

    def _time_effect(self, df: pd.DataFrame) -> np.ndarray:
        return self.time_.predict(df[TIME_FEATURES]) if self.time_model else np.zeros(len(df))

    def fit(self, df: pd.DataFrame) -> "LightGBMModel":
        y = log_rpm(df)
        if self.time_model:
            self.time_ = LinearRegression().fit(df[TIME_FEATURES], remove_load_type(df, y))
        y = y - self._time_effect(df)  # what is left for the trees to explain
        self.encoder_ = TargetEncoder()
        encoded = self.encoder_.fit_transform(df, remove_load_type(df, y))
        self.model_ = lgb.LGBMRegressor(**LGBM_PARAMS).fit(build_matrix(df, encoded, self.features), y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = build_matrix(df, self.encoder_.transform(df), self.features)
        return np.exp(self.model_.predict(X) + self._time_effect(df)) * df["distance"].to_numpy()


MODELS = {
    "median_baseline": lambda: MedianBaseline(),
    "lightgbm_plain": lambda: LightGBMModel(time_model=False),
    "lightgbm_quote_signal": lambda: LightGBMModel(time_model=True, extra=("quote_signal",)),
    "ridge_time": lambda: RidgeModel(),
    "lightgbm_time": lambda: LightGBMModel(time_model=True),
}
# lightgbm_quote_signal is a comparison only: quote_signal cannot be trusted in Nov-Dec.
CANDIDATES = ["lightgbm_plain", "ridge_time", "lightgbm_time"]


# ---------------------------------------------------------------------------
# 5. Validation
# ---------------------------------------------------------------------------


def regression_metrics(actual, predicted) -> dict:
    y, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    err = p - y
    return {
        "n": len(y),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "mape_pct": float((np.abs(err) / y).mean() * 100),
        "r2": float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        "bias_pct": float(err.mean() / y.mean() * 100),
    }


def evaluate_split(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Fit on clean training loads; score on clean test loads and on all test loads."""
    train = train[~flag_rate_outliers(train)]
    ok = ~flag_rate_outliers(test).to_numpy()
    actual = test["posted_rate"].to_numpy()
    results, preds = {}, pd.DataFrame(index=test.index)
    for name, make_model in MODELS.items():
        pred = make_model().fit(train).predict(test)
        preds[name] = pred
        results[name] = {"clean": regression_metrics(actual[ok], pred[ok]), "all": regression_metrics(actual, pred)}
        log(f"    {name:<22} MAE ${results[name]['clean']['mae']:6.1f}   bias {results[name]['clean']['bias_pct']:+.2f}%")
    return results, preds


def run_validation(train: pd.DataFrame, fast: bool = False) -> tuple[dict, pd.DataFrame]:
    results = {}

    log("Holdout: train Jan-Aug, test Sep-Oct")
    past, future = train[train["date"] < HOLDOUT_START], train[train["date"] >= HOLDOUT_START]
    results["holdout"], preds = evaluate_split(past, future)
    holdout = future[["load_id", "date", "pickup", "delivery", "equipment", "distance", "posted_rate"]].join(preds)
    holdout["is_outlier"] = flag_rate_outliers(future).astype(int)

    if not fast:
        results["walk_forward"] = {}
        for month in range(4, 11):
            log(f"Walk-forward: train on months before {month}, test month {month}")
            results["walk_forward"][f"2025-{month:02d}"], _ = evaluate_split(
                train[train["date"].dt.month < month], train[train["date"].dt.month == month])

    cities = np.array(sorted(set(train["pickup"]) | set(train["delivery"])))
    held_out = np.random.default_rng(SEED).choice(cities, size=8, replace=False)
    touches = train["pickup"].isin(held_out) | train["delivery"].isin(held_out)
    log(f"Unseen cities: {', '.join(held_out)}")
    results["unseen_cities"], _ = evaluate_split(past[~touches[past.index]], future[touches[future.index]])
    results["unseen_cities_held_out"] = held_out.tolist()
    return results, holdout


def select_model(results: dict) -> str:
    """Lowest average MAE over the walk-forward months (the holdout in --fast mode)."""
    folds = list(results.get("walk_forward", {"holdout": results["holdout"]}).values())
    return min(CANDIDATES, key=lambda name: np.mean([fold[name]["clean"]["mae"] for fold in folds]))


# ---------------------------------------------------------------------------
# 6. December chart
# ---------------------------------------------------------------------------


def december_features(december: pd.DataFrame, market_daily: pd.Series, *frames: pd.DataFrame) -> pd.DataFrame:
    """The chart file has no coordinates or market_index, so look them up."""
    parts = [f[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
             for f in frames for side in ("pickup", "delivery")]
    coords = pd.concat(parts).groupby("city").first()
    out = december.drop(columns="predicted_rate").copy()
    out["date"] = pd.to_datetime(out["date"])
    for side in ("pickup", "delivery"):
        out[f"{side}_lat"] = out[side].map(coords["lat"])
        out[f"{side}_lon"] = out[side].map(coords["lon"])
    out["market_index"] = out["date"].map(market_daily)
    return prepare(out, market_daily)


# ---------------------------------------------------------------------------
# 7. Figures
# ---------------------------------------------------------------------------

TEAL, ORANGE, RED, GREY = "#064A56", "#D9751E", "#C0392B", "#8A9BA0"


def make_figures(train: pd.DataFrame, holdout: pd.DataFrame, results: dict, chosen: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    bad = flag_rate_outliers(train)
    good = train[~bad]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"{name}.png", dpi=160)
        plt.close(fig)

    # Price level over time, after removing load type, next to the fitted time model.
    level = remove_load_type(good, log_rpm(good))
    fitted = LinearRegression().fit(good[TIME_FEATURES], level).predict(good[TIME_FEATURES])
    daily = pd.DataFrame({"actual": level, "fit": fitted}).groupby(good["date"]).mean() * 100
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.plot(daily.index, daily["actual"], color=GREY, lw=1, label="Actual daily level")
    ax.plot(daily.index, daily["fit"], color=TEAL, lw=1.8, label="Market + trend + quarter-end ramp")
    for month in (3, 6, 9):
        ax.axvspan(pd.Timestamp(2025, month, 1), pd.Timestamp(2025, month + 1, 1), color=ORANGE, alpha=0.12, lw=0)
    ax.set_ylabel("Rate/mile vs typical (%)")
    ax.set_title("Price level over time (last month of each quarter shaded)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "price_level")

    # quote_signal: correlation with the rate, month by month.
    by_month = pd.DataFrame({"level": level, "quote": good["quote_signal"]}).groupby(good["date"].dt.month)
    corr = by_month.apply(lambda g: g["level"].corr(g["quote"]))
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.bar(corr.index, corr, color=[TEAL if c > 0 else RED for c in corr])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(1, 11), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"])
    ax.set_ylabel("Correlation with rate")
    ax.set_title("quote_signal changes direction between months", loc="left", fontsize=11)
    save(fig, "quote_signal")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.scatter(good["distance"], good["posted_rate"], s=2, alpha=0.15, color=TEAL, label="Kept")
    ax.scatter(train.loc[bad, "distance"], train.loc[bad, "posted_rate"], s=7, color=RED, label=f"Flagged ({bad.sum()})")
    ax.set(xscale="log", yscale="log", xlabel="Distance (miles)", ylabel="Posted rate ($)")
    ax.set_title("Rate vs distance, with flagged outliers", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "outliers")

    ok = holdout[holdout["is_outlier"] == 0]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.scatter(ok["posted_rate"], ok[chosen], s=2, alpha=0.25, color=TEAL)
    top = ok["posted_rate"].max()
    ax.plot([0, top], [0, top], color=RED, lw=1)
    ax.set(xlabel="Actual rate ($)", ylabel="Predicted rate ($)")
    ax.set_title("Sep-Oct holdout, final model", loc="left", fontsize=11)
    save(fig, "holdout")

    if "walk_forward" in results:
        table = pd.DataFrame({m: {k: fold[m]["clean"]["mae"] for k, fold in results["walk_forward"].items()}
                              for m in ["median_baseline"] + CANDIDATES})
        fig, ax = plt.subplots(figsize=(7.5, 3.5))
        for name, color in zip(table, [GREY, ORANGE, RED, TEAL]):
            ax.plot(table.index, table[name], marker="o", color=color, label=name)
        ax.set_ylim(bottom=0)
        ax.set(ylabel="MAE ($)", xlabel="Test month (trained on all earlier months)")
        ax.set_title("Walk-forward error", loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        save(fig, "walk_forward")


# ---------------------------------------------------------------------------
# 8. Run everything
# ---------------------------------------------------------------------------


def run(fast: bool = False, score: bool = True) -> dict:
    OUT_DIR.mkdir(exist_ok=True)
    train_raw, valid_raw, december_raw, paths = load_raw()
    market_daily = build_market_daily(train_raw, valid_raw)
    train, valid = prepare(train_raw, market_daily), prepare(valid_raw, market_daily)
    log(f"Loaded {len(train):,} labeled loads and {len(valid):,} loads to predict")

    results, holdout = run_validation(train, fast)
    holdout.to_csv(OUT_DIR / "holdout_predictions.csv", index=False)
    chosen = select_model(results)
    log(f"Chosen model: {chosen}. Refitting on all clean Jan-Oct loads")
    final = MODELS[chosen]().fit(train[~flag_rate_outliers(train)])

    # Submission file, in template order.
    submission = pd.read_csv(paths["template"])
    predicted = pd.Series(final.predict(valid), index=valid["load_id"])
    submission["predicted_rate"] = submission["load_id"].map(predicted).round(2)
    if submission["predicted_rate"].isna().any() or (submission["predicted_rate"] <= 0).any():
        raise ValueError("Missing or non-positive predictions")
    submission_path = ROOT / "validation_predictions.csv"
    submission.to_csv(submission_path, index=False)

    # December chart file, filled in place.
    december = december_raw.copy()
    december["predicted_rate"] = final.predict(
        december_features(december_raw, market_daily, train_raw, valid_raw)).round(2)
    december.to_csv(paths["december"], index=False)

    seen = set(train["pickup"]) | set(train["delivery"])
    new_city = ~valid["pickup"].isin(seen) | ~valid["delivery"].isin(seen)
    summary = {
        "data_quality": {"train": data_quality_report(train_raw), "validation": data_quality_report(valid_raw)},
        "new_cities": sorted((set(valid["pickup"]) | set(valid["delivery"])) - seen),
        "loads_touching_new_city": int(new_city.sum()),
        "validation": results,
        "chosen_model": chosen,
        "time_coefficients": dict(zip(TIME_FEATURES, final.time_.coef_.tolist())) if hasattr(final, "time_") else None,
        "december_predicted_rate": december["predicted_rate"].tolist(),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    make_figures(train, holdout, results, chosen)
    log("Wrote validation_predictions.csv, the December file and outputs/")

    if score:
        subprocess.run([sys.executable, str(ROOT / "score.py"), "--predictions", str(submission_path),
                        "--december-predictions", str(paths["december"]),
                        "--output-dir", str(ROOT / "scorer_results")], check=True)
    return summary


if __name__ == "__main__":
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description="Train, validate and predict freight rates.")
    parser.add_argument("--fast", action="store_true", help="skip the walk-forward folds")
    parser.add_argument("--no-score", action="store_true", help="do not run score.py")
    args = parser.parse_args()
    run(fast=args.fast, score=not args.no_score)
