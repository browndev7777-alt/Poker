"""Poker44 chunk-level bot detection miner.

This entrypoint loads a trained chunk classifier (saved with
``scripts/miner/training/train_model.py``) and routes ``DetectionSynapse``
requests through it. When no trained bundle is available the module
falls back to a small interpretable heuristic so the miner keeps
serving traffic regardless of artifact state.

Tuneable inference knobs (read from the environment at startup):

``POKER44_RISK_TEMPERATURE``
    Logit temperature applied to raw ``P(bot)``. Defaults to ``1.0``
    (no-op). Values above ``1.0`` soften scores toward ``0.5``; values
    below sharpen them.

``POKER44_BOT_THRESHOLD``
    Threshold used to derive the boolean ``synapse.predictions`` from
    ``synapse.risk_scores``. Validators score on ``risk_scores``, so
    this only affects the boolean fallback prediction. Defaults to
    ``0.5`` and is clamped strictly inside ``(0, 1)``.

``POKER44_CHUNK_MODEL_PATH``
    Optional override for the joblib bundle path. If unset, the
    miner looks for ``scripts/miner/training/artifacts/chunk_model.joblib``
    relative to the repository root.
"""


import os
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Tuple

import bittensor as bt

from poker44.base.miner import BaseMinerNeuron
from poker44.training import calibration as poker44_calibration  # noqa: F401 -- joblib pickle types
from poker44.training.features import FEATURE_VERSION, featurize_chunk
from poker44.training.risk_postprocess import temperature_scale_probability
from poker44.utils.model_manifest import (
    build_local_model_manifest,
    evaluate_manifest_compliance,
    manifest_digest,
)
from poker44.validator.synapse import DetectionSynapse

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None  # type: ignore[assignment]


_MEANINGFUL_ACTION_TYPES = ("call", "check", "bet", "raise", "fold")


class Miner(BaseMinerNeuron):
    """Trained-ensemble chunk-risk miner with a heuristic safety net."""

    @staticmethod
    def _env_float(name: str, default: float) -> float:
        """Parse a float from ``os.environ`` with a fallback on errors / empties."""
        raw_value = os.getenv(name)
        if raw_value is None or raw_value == "":
            return default
        try:
            return float(raw_value)
        except ValueError:
            return default

    @staticmethod
    def _manifest_implementation_files(repo_root: Path) -> list[Path]:
        """Files hashed into ``implementation_sha256`` for traceability.

        The set covers everything that materially shapes a prediction
        request response: the miner entrypoint plus the feature/calibration/
        post-processing helpers it imports from :mod:`poker44.training`.
        """
        entry_path = Path(__file__).resolve()
        helper_paths = (
            repo_root / "poker44" / "training" / "features.py",
            repo_root / "poker44" / "training" / "calibration.py",
            repo_root / "poker44" / "training" / "risk_postprocess.py",
        )
        collected = [entry_path]
        for path in helper_paths:
            if path.is_file():
                collected.append(path.resolve())
        return collected

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)
        repo_root = Path(__file__).resolve().parents[1]

        self._ml_bundle: Optional[dict[str, Any]] = None
        self._risk_temperature = Miner._env_float("POKER44_RISK_TEMPERATURE", 1.0)

        configured_threshold = Miner._env_float("POKER44_BOT_THRESHOLD", 0.5)
        self._bot_threshold = max(1e-6, min(1.0 - 1e-6, configured_threshold))

        default_bundle_path = (
            repo_root / "scripts" / "miner" / "training" / "artifacts" / "chunk_model.joblib"
        )
        bundle_path = Path(
            os.getenv("POKER44_CHUNK_MODEL_PATH", str(default_bundle_path))
        )
        if joblib is not None and bundle_path.is_file():
            try:
                bundle = joblib.load(bundle_path)
                if bundle.get("feature_version") == FEATURE_VERSION:
                    self._ml_bundle = bundle
                    bt.logging.info(
                        f"Loaded chunk classifier | path={bundle_path} "
                        f"feature_version={FEATURE_VERSION} "
                        f"train_samples={bundle.get('train_samples')} "
                        f"calibrated={bundle.get('calibrated', False)} "
                        f"classifier={type(bundle['classifier']).__name__} "
                        f"risk_temperature={self._risk_temperature} "
                        f"bot_threshold={self._bot_threshold}"
                    )
                else:
                    bt.logging.warning(
                        "Chunk model feature_version mismatch; using heuristic. "
                        f"bundle={bundle.get('feature_version')} code={FEATURE_VERSION}"
                    )
            except Exception as exc:  # pragma: no cover
                bt.logging.warning(
                    f"Could not load chunk model from {bundle_path}: {exc}"
                )

        heuristic_defaults = {
            "model_name": "poker44-reference-heuristic",
            "model_version": "1",
            "framework": "python-heuristic",
            "license": "MIT",
            "repo_url": "https://github.com/Poker44/Poker44-subnet",
            "notes": "Reference heuristic miner shipped with the Poker44 subnet.",
            "open_source": True,
            "inference_mode": "remote",
            "training_data_statement": (
                "Reference heuristic miner. No training step. Uses only runtime chunk features."
            ),
            "training_data_sources": ["none"],
            "private_data_attestation": (
                "This reference miner does not train on validator-only evaluation data."
            ),
        }
        ml_defaults = {
            "model_name": "poker44-bd-premium",
            "model_version": "1.0",
            "framework": "scikit-learn voting ensemble (RF + HGBM) with optional Platt calibration",
            # The repo URL/commit are intentionally left blank in the
            # defaults so they are filled in from the runtime environment
            # (``POKER44_MODEL_REPO_URL`` / ``POKER44_MODEL_REPO_COMMIT``)
            # which ``run_miner.sh`` populates from the active git remote.
            "repo_url": "",
            "repo_commit": "",
            "notes": (
                "Trained chunk classifier (VotingClassifier ensemble of RandomForest + "
                "HistGradientBoosting) with optional Platt calibration. Inference applies "
                "logit-temperature scaling on top of predict_proba."
            ),
            "training_data_statement": (
                "Trained on synthetic Poker44 hand corpora (synthetic_prepared.jsonl) and "
                "optional sanitized training_prepared.jsonl exports. No validator evaluation "
                "payloads used at training time."
            ),
            "training_data_sources": [
                "synthetic_poker44_training",
                "synthetic_prepared.jsonl",
                "optional_training_prepared.jsonl",
            ],
            "private_data_attestation": (
                "Does not use validator evaluation payloads for training."
            ),
        }
        merged_defaults = {
            **heuristic_defaults,
            **(ml_defaults if self._ml_bundle else {}),
        }

        bt.logging.info(
            "🤖 Poker44 Miner started | mode="
            + ("trained_ensemble" if self._ml_bundle else "heuristic_fallback")
        )
        impl_files = Miner._manifest_implementation_files(repo_root)
        self.model_manifest = build_local_model_manifest(
            repo_root=repo_root,
            implementation_files=impl_files,
            defaults=merged_defaults,
        )
        self.manifest_compliance = evaluate_manifest_compliance(self.model_manifest)
        self.manifest_digest = manifest_digest(self.model_manifest)
        self._log_manifest_startup(repo_root)

        bt.logging.info(f"Axon created: {self.axon}")

    def _log_manifest_startup(self, repo_root: Path) -> None:
        bt.logging.info("Open-sourced miner manifest standard active for this miner.")
        bt.logging.info(
            f"Miner transparency status: {self.manifest_compliance['status']} "
            f"(missing_fields={self.manifest_compliance['missing_fields']})"
        )
        bt.logging.info(
            f"Manifest summary | model={self.model_manifest.get('model_name', '')} "
            f"version={self.model_manifest.get('model_version', '')} "
            f"repo={self.model_manifest.get('repo_url', '')} "
            f"commit={self.model_manifest.get('repo_commit', '')} "
            f"open_source={self.model_manifest.get('open_source')}"
        )
        bt.logging.info(
            f"Manifest digest={self.manifest_digest} "
            f"inference_mode={self.model_manifest.get('inference_mode', '')}"
        )
        bt.logging.info(
            "Miner prep docs available | "
            f"miner_doc={repo_root / 'docs' / 'miner.md'} "
            f"anti_leakage_doc={repo_root / 'docs' / 'anti-leakage.md'}"
        )

    async def forward(self, synapse: DetectionSynapse) -> DetectionSynapse:
        """Score every chunk in ``synapse.chunks`` and attach the manifest.

        Each entry in ``synapse.risk_scores`` is a value in ``[0, 1]``
        produced either by the loaded trained ensemble or by the
        interpretable fallback. ``synapse.predictions`` is the boolean
        thresholded view used by miner-side tooling; validators score
        on the continuous ``risk_scores`` directly.
        """
        chunks = synapse.chunks or []
        if self._ml_bundle is not None:
            chunk_scores = [self._trained_ensemble_risk(c) for c in chunks]
            inference_mode = "trained_ensemble"
        else:
            chunk_scores = [self._heuristic_chunk_risk(c) for c in chunks]
            inference_mode = "heuristic"

        synapse.risk_scores = chunk_scores
        threshold = self._bot_threshold
        synapse.predictions = [bool(float(s) >= threshold) for s in chunk_scores]
        synapse.model_manifest = dict(self.model_manifest)

        bt.logging.info(f"Miner Predictions ({inference_mode}): {synapse.predictions}")
        bt.logging.info(f"Scored {len(chunks)} chunks ({inference_mode}).")
        return synapse

    @staticmethod
    def _clamp01(value: float) -> float:
        return max(0.0, min(1.0, value))

    @classmethod
    def _score_hand(cls, hand: dict) -> float:
        """Interpretable per-hand bot-risk score in ``[0, 1]``.

        Used by the heuristic fallback. The weights are chosen to roughly
        track the baselines that ship with the upstream Poker44 reference
        miner so the heuristic remains a stable safety net even when the
        trained classifier is unavailable.
        """
        actions = hand.get("actions") or []
        players = hand.get("players") or []
        streets = hand.get("streets") or []
        outcome = hand.get("outcome") or {}

        action_counts = Counter(
            action.get("action_type") for action in actions
        )
        meaningful_total = max(
            1,
            sum(
                action_counts.get(kind, 0)
                for kind in _MEANINGFUL_ACTION_TYPES
            ),
        )

        call_share = action_counts.get("call", 0) / meaningful_total
        check_share = action_counts.get("check", 0) / meaningful_total
        fold_share = action_counts.get("fold", 0) / meaningful_total
        raise_share = action_counts.get("raise", 0) / meaningful_total
        street_depth = len(streets) / 3.0
        showdown_indicator = 1.0 if outcome.get("showdown") else 0.0

        player_count_signal = 0.0
        if players:
            player_count_signal = (6 - min(len(players), 6)) / 4.0

        risk = 0.0
        risk += 0.32 * street_depth
        risk += 0.22 * showdown_indicator
        risk += 0.18 * cls._clamp01(call_share / 0.35)
        risk += 0.12 * cls._clamp01(check_share / 0.30)
        risk += 0.08 * cls._clamp01(player_count_signal)
        risk -= 0.18 * cls._clamp01(fold_share / 0.55)
        risk -= 0.10 * cls._clamp01(raise_share / 0.20)

        return cls._clamp01(risk)

    def _chunk_classifier(self) -> Any:
        """Return the sklearn estimator pulled from the loaded joblib bundle."""
        assert self._ml_bundle is not None
        return self._ml_bundle["classifier"]

    def _trained_ensemble_risk(self, chunk: list[dict]) -> float:
        """Featurize a chunk and return the temperature-scaled ``P(bot)``."""
        if not chunk:
            return 0.5
        assert self._ml_bundle is not None

        feature_vector = featurize_chunk(chunk)
        classifier = self._chunk_classifier()
        raw_p_bot = float(
            classifier.predict_proba(feature_vector.reshape(1, -1))[0, 1]
        )
        scaled = temperature_scale_probability(raw_p_bot, self._risk_temperature)
        return round(self._clamp01(scaled), 6)

    def _heuristic_chunk_risk(self, chunk: list[dict]) -> float:
        """Mean of the per-hand heuristic scores across a chunk."""
        if not chunk:
            return 0.5
        per_hand_scores = [self._score_hand(hand) for hand in chunk]
        chunk_mean = sum(per_hand_scores) / len(per_hand_scores)
        return round(self._clamp01(chunk_mean), 6)

    def score_chunk(self, chunk: list[dict]) -> float:
        """Public helper used by tests / tools; routes the same as ``forward``."""
        if self._ml_bundle is not None:
            return self._trained_ensemble_risk(chunk)
        return self._heuristic_chunk_risk(chunk)

    async def blacklist(self, synapse: DetectionSynapse) -> Tuple[bool, str]:
        """Decide whether an incoming synapse should be rejected outright."""
        return self.common_blacklist(synapse)

    async def priority(self, synapse: DetectionSynapse) -> float:
        """Order pending requests by stake of the originating validator."""
        return self.caller_priority(synapse)


if __name__ == "__main__":
    miner = Miner()
    miner.run()
