"""Strong non-trivial GBDT baseline using Scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_sample_weight


@dataclass
class GBDTConfig:
    implementation: str = "hist_gbdt"  # 'hist_gbdt' or 'gbdt'
    max_iter: int = 250
    learning_rate: float = 0.05
    max_depth: int = 6
    min_samples_leaf: int = 20
    l2_regularization: float = 1.0
    class_weight: Optional[str] = "balanced"
    random_state: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GBDTBaseline:
    """Gradient Boosted Decision Tree pipeline with median imputation and scaling."""

    def __init__(self, config: Optional[GBDTConfig] = None) -> None:
        self.config = config or GBDTConfig()
        self.pipeline = self._build_pipeline()

    def _build_pipeline(self) -> Pipeline:
        c = self.config
        if c.implementation == "hist_gbdt":
            clf = HistGradientBoostingClassifier(
                max_iter=c.max_iter,
                learning_rate=c.learning_rate,
                max_depth=c.max_depth,
                min_samples_leaf=c.min_samples_leaf,
                l2_regularization=c.l2_regularization,
                class_weight=c.class_weight,
                random_state=c.random_state,
                early_stopping=False,
            )
        elif c.implementation == "gbdt":
            clf = GradientBoostingClassifier(
                n_estimators=c.max_iter,
                learning_rate=c.learning_rate,
                max_depth=c.max_depth,
                min_samples_leaf=c.min_samples_leaf,
                random_state=c.random_state,
            )
        else:
            raise ValueError(f"Unknown GBDT implementation: {c.implementation}")
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                ("clf", clf),
            ]
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GBDTBaseline":
        if self.config.implementation == "gbdt" and self.config.class_weight == "balanced":
            sw = compute_sample_weight("balanced", y)
            self.pipeline.fit(X, y, clf__sample_weight=sw)
        else:
            self.pipeline.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"config": self.config.to_dict(), "pipeline": self.pipeline}, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "GBDTBaseline":
        obj = joblib.load(path)
        inst = cls(GBDTConfig(**obj["config"]))
        inst.pipeline = obj["pipeline"]
        return inst
