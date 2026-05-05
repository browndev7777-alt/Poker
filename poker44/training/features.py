"""Chunk-level feature extraction for the Poker44 bot-detection miner.

The miner consumes sanitized hand dictionaries (already passed through
``poker44.validator.sanitization.prepare_hand_for_miner``) and turns each
chunk into a fixed-length numeric vector via :func:`featurize_chunk`.

The contract of this module is intentionally narrow:

* the public surface is ``FEATURE_VERSION``, ``N_FEATURES``,
  ``featurize_chunk`` and ``feature_names``;
* every saved training bundle records ``FEATURE_VERSION``, so any
  layout change here MUST bump that constant in lock-step.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np

FEATURE_VERSION = 3
N_FEATURES = 34

_MEANINGFUL_ACTIONS = frozenset({"call", "check", "bet", "raise", "fold"})
_ENTROPY_KEYS = ("call", "check", "bet", "raise", "fold")

_FEATURE_LAYOUT = (
    "r_call",
    "r_check",
    "r_bet",
    "r_raise",
    "r_fold",
    "n_actions",
    "n_players",
    "n_streets",
    "mean_norm_bb",
    "max_norm_bb",
    "mean_pot_bb",
    "street_depth",
    "entropy_actions",
    "aggression",
    "preflop_fold_share",
    "pot_bb_std",
)


def _normalized_action_entropy(action_counts: Dict[str, int]) -> float:
    """Shannon entropy over the five core action types, normalized to [0, 1]."""
    total = sum(action_counts.get(key, 0) for key in _ENTROPY_KEYS)
    if total <= 0:
        return 0.0

    entropy = 0.0
    for key in _ENTROPY_KEYS:
        prob = action_counts.get(key, 0) / total
        if prob > 0:
            entropy -= prob * math.log(prob + 1e-12)

    return float(entropy / math.log(len(_ENTROPY_KEYS)))


def _hand_feature_vector(hand: Dict[str, Any]) -> np.ndarray:
    """Compute the 16-dim per-hand feature vector used by :func:`featurize_chunk`."""
    actions = hand.get("actions") or []
    players = hand.get("players") or []
    streets = hand.get("streets") or []
    metadata = hand.get("metadata") or {}

    bb_size = float(metadata.get("bb") or 0.02)
    if bb_size < 1e-9:
        bb_size = 0.02

    action_counts: Dict[str, int] = {}
    normalized_amounts: List[float] = []
    pot_amounts: List[float] = []
    streets_seen: set[str] = set()
    preflop_folds = 0
    total_folds = 0

    for action in actions:
        action_type = str(action.get("action_type") or "")
        action_counts[action_type] = action_counts.get(action_type, 0) + 1

        street_label = str(action.get("street") or "")
        streets_seen.add(street_label)

        try:
            normalized_amounts.append(float(action.get("normalized_amount_bb") or 0.0))
        except (TypeError, ValueError):
            normalized_amounts.append(0.0)
        try:
            pot_amounts.append(float(action.get("pot_after") or 0.0))
        except (TypeError, ValueError):
            pot_amounts.append(0.0)

        if action_type == "fold":
            total_folds += 1
            if street_label == "preflop":
                preflop_folds += 1

    meaningful_total = max(
        1, sum(action_counts.get(key, 0) for key in _MEANINGFUL_ACTIONS)
    )

    def share_of(action_type: str) -> float:
        return action_counts.get(action_type, 0) / meaningful_total

    has_flop = 1.0 if "flop" in streets_seen else 0.0
    has_turn = 1.0 if "turn" in streets_seen else 0.0
    has_river = 1.0 if "river" in streets_seen else 0.0
    street_depth = (has_flop + has_turn + has_river) / 3.0

    aggression = (
        action_counts.get("raise", 0) + action_counts.get("bet", 0)
    ) / meaningful_total
    preflop_fold_share = (
        preflop_folds / max(1, total_folds) if total_folds else 0.0
    )
    pot_bb_std = (
        float(np.std(pot_amounts)) / bb_size if pot_amounts else 0.0
    )

    feature_row = np.array(
        [
            share_of("call"),
            share_of("check"),
            share_of("bet"),
            share_of("raise"),
            share_of("fold"),
            float(len(actions)),
            float(len(players)),
            float(len(streets)),
            float(np.mean(normalized_amounts)) if normalized_amounts else 0.0,
            float(np.max(normalized_amounts)) if normalized_amounts else 0.0,
            (float(np.mean(pot_amounts)) / bb_size) if pot_amounts else 0.0,
            street_depth,
            _normalized_action_entropy(action_counts),
            aggression,
            preflop_fold_share,
            pot_bb_std,
        ],
        dtype=np.float64,
    )
    return feature_row


def featurize_chunk(prepared_hands: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Return a length-``N_FEATURES`` ``float32`` vector summarising one chunk.

    Layout:

    * indices ``0:16`` -- per-hand feature means
    * indices ``16:32`` -- per-hand feature standard deviations
    * index ``32`` -- log-normalized chunk size in ``[0, 1]``
    * index ``33`` -- ``FEATURE_VERSION / 10`` (lets bundles assert layout)
    """
    output = np.zeros(N_FEATURES, dtype=np.float32)
    if not prepared_hands:
        return output

    rows = np.stack([_hand_feature_vector(h) for h in prepared_hands], axis=0)
    means = rows.mean(axis=0)
    stds = rows.std(axis=0) if rows.shape[0] > 1 else np.zeros_like(means)

    output[:16] = means.astype(np.float32)
    output[16:32] = stds.astype(np.float32)
    output[32] = min(1.0, math.log1p(len(prepared_hands)) / math.log1p(32))
    output[33] = float(FEATURE_VERSION) / 10.0
    return output


def feature_names() -> List[str]:
    """Return the 34 ordered feature labels matching :func:`featurize_chunk`."""
    names = [f"mean_{key}" for key in _FEATURE_LAYOUT]
    names += [f"std_{key}" for key in _FEATURE_LAYOUT]
    names += ["log_chunk_size_norm", "feature_version_tag"]
    return names
