"""The dual-head temporal dyad classifier.

Two heads on one encoder:

* ``p_now``        -- violence occurring inside the observed window.
* ``p_anticipate`` -- violence expected within the next ~3 s.

The anticipation head exists to *prime*, never to alert (D3). Pre-fight posture
is far too common for its precision to survive real base rates, so it raises the
camera's frame rate, starts the pre-roll buffer and lowers the confirmation
threshold -- but it can never raise an alert on its own.

Symmetry
--------
A dyad (A, B) and (B, A) are the same physical event. Rather than hoping the
model discovers that from data, it is enforced two ways: an exact feature-space
swap used for training augmentation, and optional test-time averaging over both
orderings. See `swap_features` -- the swap is not a plain permutation, because
several relational features are *antisymmetric* and must change sign.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from argus.core.dyad import N_DYAD_FEATURES, N_RELATIONAL_FEATURES
from argus.core.normalize import N_PERSON_FEATURES


# --------------------------------------------------------------------------
# Exact A/B swap in feature space
# --------------------------------------------------------------------------
def _build_swap() -> tuple[np.ndarray, np.ndarray]:
    """Index permutation and sign flips mapping features(A,B) -> features(B,A).

    Most relational features either are symmetric (distance) or pair up
    (A's wrist to B's head <-> B's wrist to A's head). Two are antisymmetric:
    `log_scale_ratio` is log(tl_a/tl_b), and `vertical_offset` is a signed
    difference -- both negate under a swap rather than moving.

    Getting this wrong is silent: the model still trains, just on a corrupted
    notion of symmetry, and the damage only shows up as unexplained asymmetry
    in production predictions.
    """
    perm = np.arange(N_DYAD_FEATURES, dtype=np.int64)
    sign = np.ones(N_DYAD_FEATURES, dtype=np.float32)

    pairs = {3: 4, 8: 10, 9: 11, 12: 13, 14: 15}
    for i, j in pairs.items():
        perm[i], perm[j] = j, i
    for i in (6, 7):  # log_scale_ratio, vertical_offset
        sign[i] = -1.0

    a0 = N_RELATIONAL_FEATURES
    b0 = a0 + N_PERSON_FEATURES
    for k in range(N_PERSON_FEATURES):
        perm[a0 + k] = b0 + k
        perm[b0 + k] = a0 + k
    return perm, sign


SWAP_PERM, SWAP_SIGN = _build_swap()


def swap_features(x: torch.Tensor) -> torch.Tensor:
    """Map dyad features (A, B) to their (B, A) equivalent. Last dim is features."""
    perm = torch.as_tensor(SWAP_PERM, device=x.device)
    sign = torch.as_tensor(SWAP_SIGN, device=x.device, dtype=x.dtype)
    return x.index_select(-1, perm) * sign


# --------------------------------------------------------------------------
# Feature normalization
# --------------------------------------------------------------------------
class FeatureNorm(nn.Module):
    """Per-feature standardization with statistics stored in the checkpoint.

    Deliberately not BatchNorm: batch statistics differ between training and a
    live stream carrying one dyad at a time, and a detector whose threshold
    shifts with how many people happen to be in frame is not a detector. Fixed
    buffers make train and deploy numerically identical.
    """

    def __init__(self, n_features: int = N_DYAD_FEATURES) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))
        self.register_buffer("fitted", torch.zeros(1, dtype=torch.bool))

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> None:
        """Fit from (N, T, F) training data.

        Statistics are computed on the *swap-symmetrized* set, so a feature and
        its swap partner share a scale. Otherwise augmentation would introduce a
        distribution shift the normalizer does not know about.
        """
        flat = x.reshape(-1, x.shape[-1])
        both = torch.cat([flat, swap_features(flat)], dim=0)
        self.mean.copy_(both.mean(0))
        # Constant features would divide by ~0 and explode; hold them at 1.
        self.std.copy_(both.std(0).clamp_min(1e-3))
        self.fitted.fill_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


# --------------------------------------------------------------------------
# The network
# --------------------------------------------------------------------------
@dataclass(slots=True)
class DyadNetOutput:
    logit_now: torch.Tensor
    logit_anticipate: torch.Tensor

    @property
    def p_now(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_now)

    @property
    def p_anticipate(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_anticipate)


class DyadNet(nn.Module):
    """GRU encoder over a dyad feature sequence, with two classification heads.

    A GRU rather than a temporal CNN or transformer, for one deployment reason:
    it streams. Carrying a hidden state per dyad makes live inference O(1) per
    frame instead of re-convolving a 24-frame window every frame, which matters
    when 15-30 dyads are live on a single edge box. Training still runs on fixed
    windows; `step` exposes the streaming path.
    """

    def __init__(
        self,
        n_features: int = N_DYAD_FEATURES,
        hidden: int = 96,
        layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.norm = FeatureNorm(n_features)
        self.proj = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU())
        self.gru = nn.GRU(
            hidden, hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head_now = nn.Sequential(
            nn.Linear(hidden, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )
        self.head_anticipate = nn.Sequential(
            nn.Linear(hidden, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )
        self.hidden = hidden
        self.layers = layers

    def encode(
        self, x: torch.Tensor, h0: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z, h = self.gru(self.proj(self.norm(x)), h0)
        return z, h

    def forward(
        self,
        x: torch.Tensor,
        h0: torch.Tensor | None = None,
        symmetrize: bool = False,
    ) -> DyadNetOutput:
        """Args:
            x: (B, T, F) dyad feature sequence.
            h0: Optional (layers, B, hidden) initial state, for streaming.
            symmetrize: Average logits over both A/B orderings. Exactly
                symmetric but doubles cost -- worth it at eval, wasteful in
                training where random swap augmentation does the same job.
        """
        z, _ = self.encode(x, h0)
        last = z[:, -1]
        out = DyadNetOutput(
            logit_now=self.head_now(last).squeeze(-1),
            logit_anticipate=self.head_anticipate(last).squeeze(-1),
        )
        if not symmetrize:
            return out

        zs, _ = self.encode(swap_features(x), h0)
        ls = zs[:, -1]
        return DyadNetOutput(
            logit_now=0.5 * (out.logit_now + self.head_now(ls).squeeze(-1)),
            logit_anticipate=0.5
            * (out.logit_anticipate + self.head_anticipate(ls).squeeze(-1)),
        )

    @torch.no_grad()
    def step(
        self, x_t: torch.Tensor, h: torch.Tensor | None = None
    ) -> tuple[DyadNetOutput, torch.Tensor]:
        """Advance one frame for live inference. `x_t` is (B, F)."""
        z, h = self.encode(x_t.unsqueeze(1), h)
        last = z[:, -1]
        return (
            DyadNetOutput(
                logit_now=self.head_now(last).squeeze(-1),
                logit_anticipate=self.head_anticipate(last).squeeze(-1),
            ),
            h,
        )

    def init_state(self, batch: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(self.layers, batch, self.hidden, device=device)


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------
def dyad_loss(
    out: DyadNetOutput,
    y_now: torch.Tensor,
    y_anticipate: torch.Tensor,
    time_to_onset: torch.Tensor | None = None,
    pos_weight: float | None = None,
    anticipate_weight: float = 0.5,
    tau_s: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint objective for both heads.

    Args:
        y_now: 1 iff the window contains any post-onset frame (D6 -- onset
            aligned, never clip-level; clip labels teach the model to wait for
            abundant evidence, which is exactly the latency failure we cannot
            afford).
        y_anticipate: 1 iff violence begins within the anticipation horizon.
        time_to_onset: Seconds until onset, for positive anticipation targets.
            Anticipation examples are weighted `exp(-t/tau)` so a window 0.5 s
            before a strike counts for far more than one 3 s out, where the
            evidence is genuinely ambiguous and forcing confidence just teaches
            the model to guess.
        pos_weight: Positive-class weight for `now`. Violence is rare; without
            this the model can score well by predicting "no" forever.
    """
    pw = None if pos_weight is None else torch.tensor(pos_weight, device=out.logit_now.device)
    loss_now = F.binary_cross_entropy_with_logits(out.logit_now, y_now, pos_weight=pw)

    per = F.binary_cross_entropy_with_logits(
        out.logit_anticipate, y_anticipate, reduction="none"
    )
    if time_to_onset is not None:
        w = torch.where(
            y_anticipate > 0.5,
            torch.exp(-time_to_onset.clamp_min(0.0) / tau_s),
            torch.ones_like(per),
        )
        loss_ant = (per * w).sum() / w.sum().clamp_min(1e-6)
    else:
        loss_ant = per.mean()

    total = loss_now + anticipate_weight * loss_ant
    return total, {
        "loss": float(total.detach()),
        "loss_now": float(loss_now.detach()),
        "loss_anticipate": float(loss_ant.detach()),
    }


def augment_swap(x: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    """Randomly swap A/B per sample. Labels are unaffected -- that is the point."""
    if p <= 0:
        return x
    mask = torch.rand(x.shape[0], device=x.device) < p
    if not mask.any():
        return x
    out = x.clone()
    out[mask] = swap_features(x[mask])
    return out
