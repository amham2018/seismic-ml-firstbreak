# seismic-ml-firstbreak

A Python library for **automated seismic first-break (first-arrival) picking** using classical signal processing and machine learning methods.

## Methods Implemented

| Method | Description | Best For |
|--------|-------------|---------|
| **STA/LTA** | Short/Long Term Average energy ratio | Coarse picking, noisy data |
| **AIC** | Akaike Information Criterion | Accurate onset refinement |
| **CNN** | 1D Convolutional Neural Network | High-volume automated picking |
| **Hybrid** | STA/LTA → AIC → CNN QC | Production workflows |

## Quick Start

### Classical STA/LTA Picking

```python
import numpy as np
from firstbreak.picker import sta_lta_picker, sta_lta_ratio

trace = np.load("trace.npy")
dt = 0.002  # seconds

# Pick first break
fb = sta_lta_picker(
    trace, dt=dt,
    sta_window=0.02,   # 20 ms
    lta_window=0.3,    # 300 ms
    threshold=3.0,
    min_time=0.1       # Start looking after 100 ms
)
print(f"First break: {fb*1000:.1f} ms")

# Get full ratio curve
ratio = sta_lta_ratio(trace, dt, sta_window=0.02, lta_window=0.3)
```

### AIC Refinement

```python
from firstbreak.picker import aic_picker

# Refine within a 200 ms window around STA/LTA pick
aic_fb = aic_picker(trace, dt=dt, search_start=fb - 0.1, search_end=fb + 0.1)
print(f"Refined pick: {aic_fb*1000:.1f} ms")
```

### CNN First-Break Picker

```python
from firstbreak.picker import CNNFirstBreakPicker, generate_synthetic_traces

# Generate training data (or use your own labelled dataset)
train_traces, train_picks = generate_synthetic_traces(
    n_traces=500, nt=1000, dt=0.002, snr_range=(3.0, 20.0)
)

# Train the model
cnn = CNNFirstBreakPicker()
cnn.train(train_traces, train_picks, dt=0.002, epochs=40)

# Predict on new data
test_traces = np.load("shot_gather.npy")  # shape: (n_traces, nt)
picks = cnn.predict_batch(test_traces, dt=0.002, search_start=0.05)

print(picks * 1000)  # ms
cnn.save_weights("firstbreak_model.npz")
```

### Hybrid Workflow (Recommended)

```python
from firstbreak.picker import hybrid_picker, CNNFirstBreakPicker

cnn = CNNFirstBreakPicker("firstbreak_model.npz")

results = []
for trace in shot_gather:
    result = hybrid_picker(
        trace, dt=0.002,
        cnn_picker=cnn,
        sta_window=0.02,
        lta_window=0.3,
        threshold=2.5
    )
    results.append(result)
    print(f"Pick: {result['final_pick']*1000:.1f} ms  Quality: {result['quality']}")
```

## Output Dictionary (hybrid_picker)

```python
{
    "stalta_pick": 0.245,   # STA/LTA coarse pick (seconds)
    "aic_pick":    0.242,   # AIC refined pick (seconds)
    "final_pick":  0.242,   # Best pick to use
    "cnn_score":   0.87,    # CNN confidence [0–1]
    "quality":     "good"   # "good" / "fair" / "poor"
}
```

## Training Your Own Model

For production use, train on your own data with real picks:

```python
# Your labelled dataset
traces = np.load("my_shot_traces.npy")       # (n, nt)
picks  = np.load("my_manual_picks_s.npy")    # (n,) in seconds

cnn = CNNFirstBreakPicker()
cnn.train(traces, picks, dt=0.002, epochs=100, learning_rate=0.0005)
cnn.save_weights("my_project_model.npz")
```

For larger datasets, the CNN architecture can be ported to PyTorch/TensorFlow with the same logic.

## References

- Sleeman, R. & van Eck, T. (1999). *Robust automatic P-phase picking*. Physics of the Earth and Planetary Interiors.
- Coppens, F. (1985). *First arrival picking on common-offset trace collections for automatic estimation of static corrections*. Geophysical Prospecting.
- Diehl, T. et al. (2009). *Automatic S-wave picker for local earthquake tomography*. Bulletin of the Seismological Society of America.

## License

The current version is proprietary. See [LICENSE](LICENSE) for usage terms. Earlier versions retain their original license terms.
