"""CPU-hour (runtime) prediction for OPC jobs.

Gradient-boosted trees (scikit-learn's HistGradientBoostingRegressor, the
same histogram-GBDT family as LightGBM) on log(CPU-hours). The P10-P90 band
comes from split-conformal calibration: residuals on a held-out calibration
slice set the band, so its coverage is honest rather than assumed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from .config import PredictionNoise
from .demand import Job

FEATURES = ["is_L22", "layers", "die_area_mm2", "pattern_density", "is_advanced"]


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "is_L22": (df["node"] == "L22").astype(int),
        "layers": df["layers"].astype(float),
        "die_area_mm2": df["die_area_mm2"].astype(float),
        "pattern_density": df["pattern_density"].astype(float),
        "is_advanced": (df["recipe"] == "advanced").astype(int),
    })[FEATURES]


def _gbdt(seed: int = 0) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0, random_state=seed)


@dataclass
class RuntimeModel:
    p50: HistGradientBoostingRegressor
    log_q10: float            # 10th percentile of calibration log-residuals
    log_q90: float            # 90th percentile of calibration log-residuals
    per_layer_baseline: dict  # node -> mean CPU-hours per layer (the "rule of thumb")

    @classmethod
    def fit(cls, hist: pd.DataFrame, seed: int = 0, calib_share: float = 0.2) -> "RuntimeModel":
        rng = np.random.default_rng(seed)
        calib = rng.random(len(hist)) < calib_share
        train, cal = hist[~calib], hist[calib]
        p50 = _gbdt(seed).fit(featurize(train), np.log(train["true_work"].to_numpy()))
        resid = np.log(cal["true_work"].to_numpy()) - p50.predict(featurize(cal))
        per_layer = (train["true_work"] / train["layers"]).groupby(train["node"]).mean().to_dict()
        return cls(p50, float(np.quantile(resid, 0.10)), float(np.quantile(resid, 0.90)), per_layer)

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        mu = self.p50.predict(featurize(df))
        out = pd.DataFrame({
            "p10": np.exp(mu + self.log_q10),
            "p50": np.exp(mu),
            "p90": np.exp(mu + self.log_q90),
        }, index=df.index)
        out["rule_of_thumb"] = df["layers"].to_numpy() * df["node"].map(self.per_layer_baseline).to_numpy()
        return out

    def evaluate(self, test: pd.DataFrame) -> dict:
        pred = self.predict_frame(test)
        y = test["true_work"].to_numpy()

        def mape(p):
            return float(np.mean(np.abs(p - y) / y))

        importance = permutation_importance(
            self.p50, featurize(test), np.log(y), n_repeats=5, random_state=0)
        return {
            "n_test": int(len(test)),
            "mape_model": mape(pred["p50"].to_numpy()),
            "mape_rule_of_thumb": mape(pred["rule_of_thumb"].to_numpy()),
            "median_ape_model": float(np.median(np.abs(pred["p50"] - y) / y)),
            "p10_p90_coverage": float(np.mean((y >= pred["p10"]) & (y <= pred["p90"]))),
            "feature_importance": dict(zip(FEATURES, map(float, importance.importances_mean))),
        }

    # ------------------------------------------------------------ jobs

    def annotate(self, jobs: list[Job], noise: PredictionNoise | None = None, seed: int = 0) -> list[Job]:
        """Set pred_work / pred_p90 on each job according to `noise.mode`."""
        noise = noise or PredictionNoise()
        if not jobs:
            return jobs
        df = pd.DataFrame([j.features for j in jobs])
        pred = self.predict_frame(df)
        rng = np.random.default_rng(seed)
        for j, (_, row) in zip(jobs, pred.iterrows()):
            if noise.mode == "model":
                j.pred_work, j.pred_p90 = float(row["p50"]), float(row["p90"])
            elif noise.mode == "oracle":
                j.pred_work = j.pred_p90 = j.true_work
            elif noise.mode == "uniform":
                eps = rng.uniform(-noise.level, noise.level)
                j.pred_work = j.true_work * (1 + eps)
                j.pred_p90 = j.pred_work * float(row["p90"] / row["p50"])
            elif noise.mode == "rule_of_thumb":
                j.pred_work = float(row["rule_of_thumb"])
                j.pred_p90 = j.pred_work * 1.3
            else:
                raise ValueError(noise.mode)
        return jobs
