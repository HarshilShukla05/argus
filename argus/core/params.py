"""Every empirical constant in the detection stack, with its provenance.

Why one file
------------
These numbers decide what the system calls violence. Scattered through the
modules they are invisible, and invisible numbers get quietly nudged until a
demo looks right -- which, when the demo is synthetic, means fitting the system
to its author's assumptions and calling that validation.

Collecting them here makes two things structurally obvious: which numbers are
*guesses*, and which have been *measured against real data*.

Provenance levels
-----------------
``MEASURED``  Derived from a reproducible experiment on real data. The
              experiment is named. These may be trusted.
``PHYSICAL``  Derived from human biomechanics that hold independently of any
              dataset (an adult torso is ~0.5 m; a thrown punch reaches 5-9 m/s).
              Defensible, but still worth confirming against real footage.
``ASSERTED``  A guess. Plausible, untested, and **not to be tuned against
              synthetic scenarios** -- doing so fits the system to its own
              assumptions. These are the numbers that must be fitted on real
              data before any performance claim means anything.

Rule: an ``ASSERTED`` constant may only change as the result of an experiment
on real footage, recorded in `docs/DECISIONS.md`. Never to make a demo pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Provenance(Enum):
    MEASURED = "measured"
    PHYSICAL = "physical"
    ASSERTED = "asserted"


@dataclass(frozen=True, slots=True)
class Param:
    value: float
    provenance: Provenance
    why: str

    def __float__(self) -> float:
        return float(self.value)


# --------------------------------------------------------------------------
# Strike prediction (argus/core/dyad.py)
# --------------------------------------------------------------------------
STRIKE_MIN_SPEED_TL = Param(
    4.0, Provenance.PHYSICAL,
    "An adult torso is ~0.5 m; a thrown punch reaches 5-9 m/s at the fist "
    "(10-18 TL/s) while a casual reach is ~1 m/s (~2 TL/s). 4 TL/s separates "
    "intent from gesture. Confirm against real strike footage.",
)
STRIKE_HORIZON_S = Param(
    0.30, Provenance.PHYSICAL,
    "A punch is 150-250 ms from chamber to impact, so a longer horizon "
    "extrapolates past the event it is predicting.",
)
STRIKE_HIT_RADIUS_TL = Param(
    0.55, Provenance.PHYSICAL,
    "A head is ~0.2 m across, i.e. ~0.4 TL, plus margin for keypoint error.",
)

# --------------------------------------------------------------------------
# Dyad construction
# --------------------------------------------------------------------------
DYAD_MAX_DIST_TL = Param(
    4.0, Provenance.ASSERTED,
    "Beyond this the pair cannot strike each other, so the dyad is pruned. "
    "Arm span plus a lunge is ~2 TL; 4 leaves room for an approach. Untested.",
)

# --------------------------------------------------------------------------
# Aggression direction (argus/core/scene.py)
# --------------------------------------------------------------------------
AGGRESSION_HALF_LIFE_S = Param(
    1.5, Provenance.ASSERTED,
    "Must exceed a strike-and-recover cycle (~0.5 s) so retraction does not "
    "erase the punch, while staying short enough that roles can reverse when a "
    "victim fights back. FIT ON REAL FIGHT FOOTAGE -- do not tune on scenarios.",
)
AGGRESSION_DEADBAND = Param(
    0.8, Provenance.ASSERTED,
    "Below this the exchange is called mutual with no named aggressor. Sets how "
    "readily the system attributes blame; needs real data.",
)

# --------------------------------------------------------------------------
# Engagement persistence (argus/core/scene.py)
# --------------------------------------------------------------------------
ENGAGEMENT_HALF_LIFE_S = Param(
    1.2, Provenance.ASSERTED,
    "How long a pair counts as engaged after their last violent frame. Exists "
    "because aggressors in a group take turns, so instantaneous counting reads "
    "a mob as sequential one-on-ones. The *need* is established; the duration "
    "is a guess. FIT ON REAL GROUP-VIOLENCE FOOTAGE.",
)

# --------------------------------------------------------------------------
# Scene classification (argus/core/scene.py)
# --------------------------------------------------------------------------
SCENE_ACTIVE_THRESHOLD = Param(
    0.60, Provenance.ASSERTED,
    "Dyad score above which a pair counts as engaged. Should be set from the "
    "operating point that satisfies G1, not chosen independently.",
)
SCENE_CONFIRM_THRESHOLD = Param(
    0.85, Provenance.ASSERTED,
    "Score at which a single dyad alone confirms an incident. Drives the "
    "precision/recall trade directly; must come from the ROC on real data.",
)
MOB_IN_DEGREE = Param(
    3, Provenance.ASSERTED,
    "Aggressors on one victim at which the incident becomes MOB_ASSAULT. Three "
    "is intuition, not evidence. FIT ON REAL GROUP-VIOLENCE FOOTAGE.",
)
ONLOOKER_RADIUS_TL = Param(
    6.0, Provenance.ASSERTED,
    "How close a bystander must be to count as watching the incident.",
)
ONLOOKER_MAX_SPEED_TL = Param(
    1.0, Provenance.ASSERTED,
    "Above this a person is passing through, not watching. Critical: too high "
    "and every busy corridor becomes a permanent audience.",
)

# --------------------------------------------------------------------------
# Provisional heuristic scorer (argus/core/heuristic.py)
# --------------------------------------------------------------------------
HEURISTIC_PRIOR_LOGIT = Param(
    -3.2, Provenance.ASSERTED,
    "Baseline (~p=0.04) reflecting that almost no observed dyad is violent. The "
    "true base rate is far lower still and must be measured on idle footage "
    "(G6). Every weight in the heuristic is likewise ASSERTED -- the scorer is "
    "a bootstrap and a weak-supervision pre-labeller, never a shipped model.",
)


def audit() -> dict[str, list[str]]:
    """Group the module's parameters by provenance. Used by tests and reporting."""
    out: dict[str, list[str]] = {p.value: [] for p in Provenance}
    for name, val in globals().items():
        if isinstance(val, Param):
            out[val.provenance.value].append(name)
    return out


def unfitted() -> list[str]:
    """Parameters that must not back any performance claim until fitted."""
    return sorted(audit()[Provenance.ASSERTED.value])
