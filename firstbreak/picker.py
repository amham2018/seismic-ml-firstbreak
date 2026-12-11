"""
seismic-ml-firstbreak
=====================
Machine learning based first-break (first-arrival) picking
for seismic refraction and reflection data.

Implements:
  - CNN-based first-break detector
  - STA/LTA picker (energy-ratio, classical method)
  - AIC (Akaike Information Criterion) picker
  - Quality control and picking validation
  - Training data generation utilities

Author: Senior Geophysicist
License: Proprietary. See LICENSE.
"""

import numpy as np
from typing import Optional, Tuple, List, Dict, Union


# ======================================================================
# Classical STA/LTA Picker
# ======================================================================

def sta_lta_picker(trace: np.ndarray,
                    dt: float,
                    sta_window: float = 0.02,
                    lta_window: float = 0.2,
                    threshold: float = 3.0,
                    min_time: float = 0.0) -> Optional[float]:
    """
    Short-Term Average / Long-Term Average (STA/LTA) first-break picker.

    The STA/LTA ratio exceeds a threshold at the onset of the first arrival.
    Classical method used extensively in refraction processing.

    Parameters
    ----------
    trace : np.ndarray, shape (nt,)
        Single seismic trace.
    dt : float
        Sample interval in seconds.
    sta_window : float
        Short-term average window in seconds.
    lta_window : float
        Long-term average window in seconds.
    threshold : float
        STA/LTA ratio threshold to declare a pick.
    min_time : float
        Minimum pick time in seconds (to skip ahead of mute zones).

    Returns
    -------
    float or None
        First-break time in seconds, or None if not picked.

    Examples
    --------
    >>> fb = sta_lta_picker(trace, dt=0.002, sta_window=0.02,
    ...                      lta_window=0.3, threshold=3.0)
    """
    nt = len(trace)
    n_sta = max(1, int(sta_window / dt))
    n_lta = max(n_sta + 1, int(lta_window / dt))
    n_min = int(min_time / dt)

    # Squared trace for energy
    energy = trace.astype(float) ** 2

    # Cumulative sum for fast windowed averages
    cum_energy = np.cumsum(np.concatenate([[0], energy]))

    ratio = np.zeros(nt)
    for i in range(n_lta, nt):
        sta = (cum_energy[i + 1] - cum_energy[max(0, i - n_sta + 1)]) / n_sta
        lta = (cum_energy[i + 1] - cum_energy[i - n_lta + 1]) / n_lta
        if lta > 1e-30:
            ratio[i] = sta / lta

    # Find first sample exceeding threshold after min_time
    for i in range(max(n_lta, n_min), nt):
        if ratio[i] >= threshold:
            return i * dt

    return None


def sta_lta_ratio(trace: np.ndarray,
                   dt: float,
                   sta_window: float = 0.02,
                   lta_window: float = 0.2) -> np.ndarray:
    """
    Compute the full STA/LTA ratio curve for a trace.

    Parameters
    ----------
    trace : np.ndarray
        Seismic trace.
    dt, sta_window, lta_window
        Same as sta_lta_picker.

    Returns
    -------
    np.ndarray
        STA/LTA ratio at each sample.
    """
    nt = len(trace)
    n_sta = max(1, int(sta_window / dt))
    n_lta = max(n_sta + 1, int(lta_window / dt))

    energy = trace.astype(float) ** 2
    cum = np.cumsum(np.concatenate([[0], energy]))

    ratio = np.zeros(nt)
    for i in range(n_lta, nt):
        sta = (cum[i + 1] - cum[max(0, i - n_sta + 1)]) / n_sta
        lta = (cum[i + 1] - cum[i - n_lta + 1]) / n_lta
        if lta > 1e-30:
            ratio[i] = sta / lta

    return ratio.astype(np.float32)


# ======================================================================
# AIC Picker
# ======================================================================

def aic_picker(trace: np.ndarray,
                dt: float,
                search_start: float = 0.0,
                search_end: Optional[float] = None) -> Optional[float]:
    """
    Akaike Information Criterion (AIC) first-break picker.

    Finds the sample that minimises the AIC function:
        AIC(k) = k * log(var(trace[0:k])) + (N-k-1) * log(var(trace[k:N]))

    More accurate than STA/LTA for sharp onsets. Often used as a
    second-pass refinement after STA/LTA provides a coarse window.

    Parameters
    ----------
    trace : np.ndarray
        Seismic trace.
    dt : float
        Sample interval in seconds.
    search_start : float
        Start of search window in seconds.
    search_end : float, optional
        End of search window in seconds. Default: full trace.

    Returns
    -------
    float or None
        Refined first-break time in seconds.

    References
    ----------
    Sleeman, R. & van Eck, T. (1999). Robust automatic P-phase picking.
    Physics of the Earth and Planetary Interiors, 113, 265-275.
    """
    nt = len(trace)
    i_start = max(1, int(search_start / dt))
    i_end = nt - 1 if search_end is None else min(nt - 1, int(search_end / dt))

    if i_end - i_start < 3:
        return None

    x = trace[i_start:i_end].astype(float)
    n = len(x)
    aic = np.zeros(n)

    for k in range(1, n - 1):
        var_before = np.var(x[:k]) if k > 0 else 0
        var_after  = np.var(x[k:]) if n - k > 0 else 0

        aic[k] = (k * np.log(max(var_before, 1e-30)) +
                  (n - k - 1) * np.log(max(var_after, 1e-30)))

    # Ignore edges
    aic[0] = np.inf
    aic[-1] = np.inf

    k_min = np.argmin(aic)
    return (i_start + k_min) * dt


# ======================================================================
# CNN-Based Picker
# ======================================================================

class CNNFirstBreakPicker:
    """
    Convolutional Neural Network based first-break picker.

    Architecture: 1D CNN segmentation model that classifies each
    sample as pre-arrival (0) or post-arrival (1), then refines
    the boundary to find the onset time.

    The model is trained on labelled first-break picks and learns
    to detect the onset of coherent seismic energy.

    Parameters
    ----------
    model_path : str, optional
        Path to a saved model weights file (.npz format).
        If None, model must be trained before use.

    Examples
    --------
    >>> picker = CNNFirstBreakPicker()
    >>> picker.train(train_traces, train_picks, epochs=50)
    >>> picks = picker.predict_batch(test_traces, dt=0.002)
    """

    def __init__(self, model_path: Optional[str] = None):
        self.weights = {}
        self.trained = False
        self._input_length = 256  # Fixed input window size
        self._n_filters = [16, 32, 64]
        self._kernel_size = 7

        if model_path is not None:
            self.load_weights(model_path)

    def _conv1d(self, x: np.ndarray, W: np.ndarray, b: np.ndarray,
                 stride: int = 1) -> np.ndarray:
        """1D convolution with ReLU activation."""
        n_filters, _, kernel_size = W.shape
        n_in, length = x.shape
        out_len = (length - kernel_size) // stride + 1
        out = np.zeros((n_filters, out_len))
        for f in range(n_filters):
            for k in range(out_len):
                out[f, k] = np.sum(x[:, k*stride:k*stride+kernel_size] * W[f]) + b[f]
        return np.maximum(0, out)  # ReLU

    def _maxpool1d(self, x: np.ndarray, pool_size: int = 2) -> np.ndarray:
        """1D max pooling."""
        n_ch, length = x.shape
        out_len = length // pool_size
        out = np.zeros((n_ch, out_len))
        for i in range(out_len):
            out[:, i] = np.max(x[:, i*pool_size:(i+1)*pool_size], axis=1)
        return out

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

    def initialise_weights(self, seed: int = 42):
        """Initialise model weights with He initialisation."""
        rng = np.random.default_rng(seed)

        in_channels = 1
        for i, n_filt in enumerate(self._n_filters):
            k = self._kernel_size
            W = rng.normal(0, np.sqrt(2.0 / (in_channels * k)),
                           size=(n_filt, in_channels, k)).astype(np.float32)
            b = np.zeros(n_filt, dtype=np.float32)
            self.weights[f"conv{i}_W"] = W
            self.weights[f"conv{i}_b"] = b
            in_channels = n_filt

        # Compute flattened size after convolutions and pooling
        test_len = self._input_length
        for _ in self._n_filters:
            test_len = (test_len - self._kernel_size) // 1 + 1
            test_len = test_len // 2

        fc_in = in_channels * test_len
        self.weights["fc1_W"] = rng.normal(0, 0.01, (128, fc_in)).astype(np.float32)
        self.weights["fc1_b"] = np.zeros(128, dtype=np.float32)
        self.weights["fc2_W"] = rng.normal(0, 0.01, (1, 128)).astype(np.float32)
        self.weights["fc2_b"] = np.zeros(1, dtype=np.float32)

        self._fc_in_size = fc_in

    def _forward(self, x: np.ndarray) -> float:
        """Forward pass: returns probability of post-first-break region."""
        if not self.weights:
            raise RuntimeError("Model not initialised. Call initialise_weights() or load_weights().")

        h = x[np.newaxis, :]  # (1, L)
        for i, _ in enumerate(self._n_filters):
            W = self.weights[f"conv{i}_W"]
            b = self.weights[f"conv{i}_b"]
            h = self._conv1d(h, W, b)
            h = self._maxpool1d(h)

        h_flat = h.flatten()

        # FC layers
        h1 = np.maximum(0, self.weights["fc1_W"] @ h_flat + self.weights["fc1_b"])
        out = self._sigmoid(self.weights["fc2_W"] @ h1 + self.weights["fc2_b"])
        return float(out[0, 0])

    def preprocess_trace(self, trace: np.ndarray) -> np.ndarray:
        """Normalise trace for model input."""
        x = trace.astype(np.float32)
        std = np.std(x)
        if std > 0:
            x = x / std
        return x

    def predict(self, trace: np.ndarray, dt: float,
                 search_start: float = 0.0,
                 search_end: Optional[float] = None) -> Optional[float]:
        """
        Predict first-break time for a single trace.

        Strategy: slide a window of length _input_length across the trace
        in the search zone, score each window at its centre sample as
        pre/post-arrival, then find the transition point.

        Parameters
        ----------
        trace : np.ndarray
        dt : float
        search_start, search_end : float
            Search window in seconds.

        Returns
        -------
        float or None
            Predicted first-break time in seconds.
        """
        if not self.weights:
            raise RuntimeError("Model not trained. Call train() or load_weights().")

        nt = len(trace)
        n_start = max(0, int(search_start / dt))
        n_end = nt if search_end is None else min(nt, int(search_end / dt))
        half_L = self._input_length // 2

        x = self.preprocess_trace(trace)
        scores = np.zeros(nt)

        for i in range(n_start, n_end):
            s = max(0, i - half_L)
            e = min(nt, s + self._input_length)
            if e - s < self._input_length:
                continue
            window = x[s:e]
            scores[i] = self._forward(window)

        # Find transition from low to high probability
        threshold = 0.5
        above = scores[n_start:n_end] >= threshold
        transitions = np.where(np.diff(above.astype(int)) == 1)[0]

        if len(transitions) > 0:
            return (n_start + transitions[0]) * dt
        return None

    def predict_batch(self, data: np.ndarray,
                       dt: float,
                       search_start: float = 0.0) -> np.ndarray:
        """
        Predict first-break times for a batch of traces.

        Parameters
        ----------
        data : np.ndarray, shape (n_traces, nt)
            Batch of seismic traces.
        dt : float
            Sample interval.
        search_start : float
            Minimum pick time.

        Returns
        -------
        np.ndarray, shape (n_traces,)
            First-break times in seconds. NaN for unpicked traces.
        """
        n_traces = data.shape[0]
        picks = np.full(n_traces, np.nan, dtype=np.float32)

        for i in range(n_traces):
            fb = self.predict(data[i], dt, search_start=search_start)
            if fb is not None:
                picks[i] = fb

        return picks

    def train(self, traces: np.ndarray,
               picks: np.ndarray,
               dt: float,
               epochs: int = 30,
               learning_rate: float = 0.001,
               seed: int = 42):
        """
        Train the CNN on labelled first-break picks.

        Uses binary cross-entropy loss with stochastic gradient descent
        (simplified implementation for portability without deep learning
        frameworks).

        Parameters
        ----------
        traces : np.ndarray, shape (n_traces, nt)
            Training traces.
        picks : np.ndarray, shape (n_traces,)
            Ground-truth first-break times in seconds.
        dt : float
            Sample interval.
        epochs : int
            Number of training epochs.
        learning_rate : float
            SGD learning rate.
        seed : int
            Random seed.
        """
        self.initialise_weights(seed=seed)
        n_traces = traces.shape[0]
        half_L = self._input_length // 2

        print(f"Training CNN first-break picker on {n_traces} traces...")
        for epoch in range(epochs):
            total_loss = 0.0
            idx = np.random.permutation(n_traces)

            for i_trace in idx:
                x = self.preprocess_trace(traces[i_trace])
                nt = len(x)
                fb_sample = int(picks[i_trace] / dt)

                # Sample random windows: pre-break (label=0) and post-break (label=1)
                # Pre-break window
                if fb_sample - half_L > 0:
                    pre_start = np.random.randint(0, max(1, fb_sample - self._input_length))
                    pre_end = pre_start + self._input_length
                    if pre_end <= nt:
                        window_pre = x[pre_start:pre_end]
                        # Forward + loss (binary CE)
                        pred = self._forward(window_pre)
                        loss = -np.log(max(1 - pred, 1e-10))
                        total_loss += loss
                        # Gradient descent step (simplified SGD)
                        self._sgd_step(window_pre, 0.0, learning_rate)

                # Post-break window
                if fb_sample + self._input_length < nt:
                    post_start = fb_sample + np.random.randint(0, max(1, nt - fb_sample - self._input_length))
                    post_end = post_start + self._input_length
                    if post_end <= nt:
                        window_post = x[post_start:post_end]
                        pred = self._forward(window_post)
                        loss = -np.log(max(pred, 1e-10))
                        total_loss += loss
                        self._sgd_step(window_post, 1.0, learning_rate)

            avg_loss = total_loss / max(1, n_traces)
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{epochs}  Loss: {avg_loss:.4f}")

        self.trained = True
        print("Training complete.")

    def _sgd_step(self, window: np.ndarray, label: float, lr: float):
        """Simplified SGD weight update using finite differences."""
        eps = 1e-4
        base_pred = self._forward(window)
        base_loss = -(label * np.log(max(base_pred, 1e-10)) +
                      (1 - label) * np.log(max(1 - base_pred, 1e-10)))

        for key in self.weights:
            W = self.weights[key]
            flat = W.flatten()
            grad = np.zeros_like(flat)
            for j in range(min(len(flat), 20)):  # Approximate: only update first 20 params
                flat_perturbed = flat.copy()
                flat_perturbed[j] += eps
                self.weights[key] = flat_perturbed.reshape(W.shape)
                pred_perturbed = self._forward(window)
                loss_perturbed = -(label * np.log(max(pred_perturbed, 1e-10)) +
                                   (1 - label) * np.log(max(1 - pred_perturbed, 1e-10)))
                grad[j] = (loss_perturbed - base_loss) / eps
            self.weights[key] = W  # Restore
            self.weights[key] = (W.flatten() - lr * grad).reshape(W.shape)

    def save_weights(self, path: str):
        """Save model weights to .npz file."""
        np.savez(path, **self.weights)
        print(f"Weights saved to {path}")

    def load_weights(self, path: str):
        """Load model weights from .npz file."""
        data = np.load(path)
        self.weights = {k: data[k] for k in data.files}
        self.trained = True
        print(f"Weights loaded from {path}")


# ======================================================================
# Hybrid Picker (STA/LTA + AIC + CNN)
# ======================================================================

def hybrid_picker(trace: np.ndarray,
                   dt: float,
                   cnn_picker: Optional[CNNFirstBreakPicker] = None,
                   sta_window: float = 0.02,
                   lta_window: float = 0.3,
                   threshold: float = 2.5,
                   refine_window: float = 0.1) -> Dict:
    """
    Hybrid first-break picking pipeline.

    Stage 1: STA/LTA — coarse pick
    Stage 2: AIC    — refined pick within STA/LTA window
    Stage 3: CNN    — quality score (optional)

    Parameters
    ----------
    trace : np.ndarray
    dt : float
    cnn_picker : CNNFirstBreakPicker, optional
    sta_window, lta_window, threshold : float
        STA/LTA parameters.
    refine_window : float
        AIC refinement window around STA/LTA pick (seconds).

    Returns
    -------
    dict with keys:
        'stalta_pick', 'aic_pick', 'final_pick', 'cnn_score', 'quality'
    """
    result = {
        "stalta_pick": None,
        "aic_pick": None,
        "final_pick": None,
        "cnn_score": None,
        "quality": "poor"
    }

    # Stage 1: STA/LTA
    sta_pick = sta_lta_picker(trace, dt, sta_window, lta_window, threshold)
    result["stalta_pick"] = sta_pick

    if sta_pick is not None:
        # Stage 2: AIC refinement
        t_start = max(0.0, sta_pick - refine_window)
        t_end   = sta_pick + refine_window
        aic_pick = aic_picker(trace, dt, search_start=t_start, search_end=t_end)
        result["aic_pick"] = aic_pick

        final = aic_pick if aic_pick is not None else sta_pick
        result["final_pick"] = final

        # Stage 3: CNN quality score
        if cnn_picker is not None and cnn_picker.trained:
            try:
                score = cnn_picker._forward(
                    cnn_picker.preprocess_trace(
                        trace[max(0, int(final/dt) - 128):
                              min(len(trace), int(final/dt) + 128)]
                    )
                )
                result["cnn_score"] = float(score)
            except Exception:
                pass

        # Quality assessment
        if result["cnn_score"] is not None:
            if result["cnn_score"] > 0.7:
                result["quality"] = "good"
            elif result["cnn_score"] > 0.4:
                result["quality"] = "fair"
        elif aic_pick is not None:
            result["quality"] = "fair"

    return result


# ======================================================================
# Training Data Utilities
# ======================================================================

def generate_synthetic_traces(n_traces: int = 200,
                                nt: int = 500,
                                dt: float = 0.002,
                                snr_range: Tuple[float, float] = (2.0, 20.0),
                                seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic seismic traces with known first-break times
    for training or testing first-break pickers.

    Parameters
    ----------
    n_traces : int
        Number of synthetic traces to generate.
    nt : int
        Number of samples per trace.
    dt : float
        Sample interval in seconds.
    snr_range : (snr_min, snr_max)
        Signal-to-noise ratio range.
    seed : int
        Random seed.

    Returns
    -------
    traces : np.ndarray, shape (n_traces, nt)
        Synthetic seismic traces with random noise and arrivals.
    picks : np.ndarray, shape (n_traces,)
        True first-break times in seconds.
    """
    rng = np.random.default_rng(seed)
    t_axis = np.arange(nt) * dt
    traces = np.zeros((n_traces, nt), dtype=np.float32)
    picks = np.zeros(n_traces, dtype=np.float32)

    for i in range(n_traces):
        # Random first-break time
        fb_time = rng.uniform(0.1 * nt * dt, 0.6 * nt * dt)
        fb_sample = int(fb_time / dt)

        # Ricker wavelet first arrival
        f_peak = rng.uniform(20, 80)
        sigma = 1.0 / (2 * np.pi * f_peak)
        t_rel = t_axis - fb_time
        arrival = (1 - 2 * (np.pi * f_peak * t_rel) ** 2) * np.exp(
            -(np.pi * f_peak * t_rel) ** 2
        )
        arrival[:fb_sample] = 0.0

        # Add Gaussian noise
        snr = rng.uniform(*snr_range)
        signal_rms = np.sqrt(np.mean(arrival[fb_sample:fb_sample+50] ** 2)) + 1e-10
        noise_rms = signal_rms / snr
        noise = rng.normal(0, noise_rms, nt)

        traces[i] = (arrival + noise).astype(np.float32)
        picks[i] = fb_time

    return traces, picks
