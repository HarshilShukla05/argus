"""Keypoint smoothing.

Pose keypoints jitter by several pixels frame to frame even on a static
subject. Differentiating raw keypoints to get wrist velocity amplifies that
jitter into noise that dwarfs the signal, so smoothing is mandatory -- but the
obvious choice, a moving average, is wrong here: it adds a fixed lag
proportional to its window, and lag is the one thing this project cannot spend.

The 1-Euro filter (Casiez et al., CHI 2012) solves exactly this tradeoff. It
adapts its cutoff to the observed speed: heavy smoothing when a joint is nearly
still, almost none when it is moving fast. A punch therefore passes through
essentially unlagged while a resting hand stops shimmering.
"""

from __future__ import annotations

import numpy as np


def _alpha(cutoff: float | np.ndarray, dt: float) -> float | np.ndarray:
    tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuro:
    """Adaptive low-pass filter over an arbitrarily shaped array.

    Args:
        shape: Shape of the signal filtered on each call.
        min_cutoff: Cutoff (Hz) as speed approaches zero. Lower = steadier at
            rest, but slower to start moving.
        beta: Speed coupling. Higher = less lag on fast motion, more jitter
            passed through. This is the knob that trades latency for noise.
        d_cutoff: Cutoff (Hz) for the internal derivative estimate.

    The defaults are tuned for pose keypoints expressed in *torso-lengths*, not
    pixels; feeding pixels with these values will barely filter at all.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        min_cutoff: float = 1.0,
        beta: float = 0.30,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: np.ndarray | None = None
        self._dx_prev = np.zeros(shape, dtype=np.float32)
        self._shape = shape

    def __call__(self, x: np.ndarray, dt: float, scale: float = 1.0) -> np.ndarray:
        """Filter one sample. NaNs pass through and reset that element's state.

        Args:
            scale: Divisor converting the signal's units into the units `beta`
                was tuned for. Callers filtering pixel coordinates pass the
                subject's torso length, so that speed coupling responds to how
                fast the *person* is moving rather than how many pixels they
                happen to span. Without this the same motion filters differently
                on a 1080p and a 4K camera, which is exactly the pixel
                dependence the rest of the pipeline exists to remove.
        """
        x = np.asarray(x, dtype=np.float32)
        if self._x_prev is None:
            self._x_prev = x.copy()
            return x.copy()

        # A joint that reappears after occlusion has no valid history; treating
        # the gap as real motion would fabricate a huge velocity spike.
        missing = ~np.isfinite(x)
        resumed = missing_prev = ~np.isfinite(self._x_prev)

        dx = np.zeros_like(x)
        valid = np.isfinite(x) & np.isfinite(self._x_prev)
        dx[valid] = (x[valid] - self._x_prev[valid]) / max(dt, 1e-6)

        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        dx_hat[missing_prev] = 0.0

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat) / max(scale, 1e-6)
        a = _alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        # Reappearing joints snap to the observation instead of easing in.
        x_hat = np.where(resumed & np.isfinite(x), x, x_hat)
        x_hat = np.where(missing, np.nan, x_hat)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = np.zeros(self._shape, dtype=np.float32)


def savgol_derivative(y: np.ndarray, dt: float, window: int = 5, order: int = 2) -> np.ndarray:
    """Central Savitzky-Golay derivative along axis 0.

    Used offline (dataset prep, eval) where the whole sequence is available and
    a centred, zero-phase estimate beats the causal one. Never used live -- it
    needs future samples.
    """
    from scipy.signal import savgol_filter

    window = min(window if window % 2 else window + 1, len(y) if len(y) % 2 else len(y) - 1)
    if window < order + 2:
        return np.gradient(y, dt, axis=0)
    return savgol_filter(y, window, order, deriv=1, delta=dt, axis=0, mode="nearest")
