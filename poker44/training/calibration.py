"""Calibrated chunk-classifier wrapper used inside saved miner bundles.

The trained joblib bundle that ships with this miner may include a Platt
(sigmoid) calibration layer fitted on top of the underlying voting
classifier. The wrapper class below is the unpickle target for those
bundles, which is why it lives in :mod:`poker44.training` rather than
directly inside ``neurons/miner.py``: pickled objects must reference an
importable module path, never ``__main__``.

Renaming this class or any of its public attribute names will break
existing artifacts, so they are kept stable on purpose.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattCalibratedClassifier:
    """Sigmoid calibration wrapper around a fitted binary classifier.

    The wrapper exposes the small subset of the scikit-learn estimator
    interface the miner actually invokes at inference time: ``classes_``,
    ``predict_proba`` and ``predict``. ``decision_function`` on the base
    classifier is converted into a calibrated probability via the fitted
    :class:`~sklearn.linear_model.LogisticRegression` calibrator.
    """

    def __init__(self, base_clf: Any, calibrator: LogisticRegression) -> None:
        self.base_clf = base_clf
        self.calibrator = calibrator
        self.classes_ = np.asarray(getattr(base_clf, "classes_", [0, 1]))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.base_clf.decision_function(X)
        if scores.ndim > 1:
            scores = scores[:, 1]
        return self.calibrator.predict_proba(scores.reshape(-1, 1))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)
