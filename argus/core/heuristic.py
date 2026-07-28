"""Physics-based provisional dyad scorer.

Two jobs, and it is worth being clear that neither is "stand in for the model
forever":

1. **Bootstrap.** Until `DyadNet` has been trained there is nothing to drive the
   scene layer, and an untrained network emits noise. This scores a dyad from
   kinematics alone so the full pipeline can be run and watched end to end.
2. **Pre-labelling / weak supervision.** This is the durable use. Rather than
   hand-labelling clips, run heuristics like these over unlabelled footage and
   let a label model learn their accuracies -- the pattern that makes it
   possible to label far more data than anyone could annotate by hand. Argus is
   unusually well suited to it because these features are physically
   interpretable, so each rule below is a defensible statement about bodies
   rather than a tuned coincidence.

Every rule returns evidence in logit space, so they compose additively and the
result reads as a probability. **These weights are asserted, not fitted** -- they
encode human kinematics, and they should be replaced by a trained model rather
than tuned until a demo looks good.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from argus.core.dyad import DyadState

#: Feature indices, named so the rules read as physics rather than array maths.
F_DIST = 0
F_DIST_RATE = 1
F_SQUARED_A = 3
F_SQUARED_B = 4
F_MUTUAL_FACING = 5
F_WRIST_A_HEAD_B = 8
F_WRIST_A_HEAD_B_RATE = 9
F_WRIST_B_HEAD_A = 10
F_WRIST_B_HEAD_A_RATE = 11
F_ANKLE_A_TORSO_B = 14
F_ANKLE_B_TORSO_A = 15


@dataclass(slots=True)
class Evidence:
    """Score plus the reasons for it, so a verdict can always be explained."""

    score: float
    logit: float
    reasons: list[str] = field(default_factory=list)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def score_dyad(d: DyadState, prior: float = -3.2) -> Evidence:
    """Provisional violence evidence for one dyad, from geometry alone.

    Args:
        prior: Baseline logit. Defaults to roughly p=0.04, reflecting that the
            overwhelming majority of observed dyads are not violent. Starting
            from a neutral 0.5 would make every close-standing pair suspicious.
    """
    f = d.features
    logit = prior
    why: list[str] = []

    # A limb on a ballistic collision course is the strongest single signal we
    # have, and it is direct physical evidence rather than a correlation.
    if d.mutual_strike:
        logit += 4.5
        why.append("mutual strikes in flight")
    elif d.strike is not None:
        s = d.strike
        logit += 3.6
        why.append(f"strike {s.attacker}->{s.target} in {s.time_to_contact*1000:.0f}ms")

    # A wrist driving toward a head. Sustained closing at punch speed is hard to
    # produce accidentally; a handshake or a wave does not do this.
    for rate_i, dist_i, tag in (
        (F_WRIST_A_HEAD_B_RATE, F_WRIST_A_HEAD_B, "a->b"),
        (F_WRIST_B_HEAD_A_RATE, F_WRIST_B_HEAD_A, "b->a"),
    ):
        rate, dist = float(f[rate_i]), float(f[dist_i])
        if rate < -4.0 and dist < 2.5:
            logit += min(2.2, 0.45 * (-rate - 4.0) + 1.0)
            why.append(f"wrist closing on head {tag} at {-rate:.1f} TL/s")

    # A foot travelling toward a torso at speed is a kick.
    for i, tag in ((F_ANKLE_A_TORSO_B, "a->b"), (F_ANKLE_B_TORSO_A, "b->a")):
        if 0.0 < float(f[i]) < 1.2:
            logit += 0.9
            why.append(f"foot at torso range {tag}")

    # Squared up *and* close. Neither alone means much: people stand close in
    # queues, and people face each other in conversation. Together, inside
    # striking range, they are the classic pre-fight stance.
    dist = float(f[F_DIST])
    facing = float(f[F_MUTUAL_FACING])
    if dist < 2.0 and facing > 0.35:
        logit += 1.1 * facing
        why.append(f"squared up at {dist:.1f} TL")

    # Rapid closing. Weak on its own -- deliberately, because walking up to
    # someone is not violence -- but it sharpens everything else.
    rate = float(f[F_DIST_RATE])
    if rate < -1.5 and dist < 3.0:
        logit += min(0.8, 0.25 * (-rate - 1.5))
        why.append(f"closing at {-rate:.1f} TL/s")

    return Evidence(score=_sigmoid(logit), logit=logit, reasons=why)


def score_all(dyads: dict[tuple[int, int], DyadState]) -> dict[tuple[int, int], float]:
    return {k: score_dyad(d).score for k, d in dyads.items()}
