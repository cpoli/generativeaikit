r"""
2016 -- WaveNet: an autoregressive model of raw audio
=====================================================

WaveNet (van den Oord et al., 2016) factorises a waveform as :math:`p(x) = \prod_t
p(x_t \mid x_{<t}, h)`. The samples are mu-law quantised so each step is a softmax, and
stacked dilated causal convolutions (dilations 1, 2, 4, ...) see an exponentially long
past. A global condition :math:`h` (here the tone class) enters every gate:
:math:`z = \tanh(W_f * x + V_f h) \odot \sigma(W_g * x + V_g h)`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets as ds
from generativeaikit.multimodal import (
    WaveNet,
    mu_law_decode,
    mu_law_encode,
    receptive_field,
    train_wavenet,
)
from generativeaikit.multimodal.visualizers.plots import plot_curves, plot_waveforms

sr, levels = 8000, 32
freqs = np.array([250.0, 500.0, 750.0, 1000.0])
audio = ds.tones(freqs, sr=sr, seconds=0.5, noise=0.02, seed=0)
q = mu_law_encode(0.8 * audio.waves, levels)
model = WaveNet(levels=levels, channels=16, dilations=(1, 2, 4, 8, 16), n_classes=4, seed=0)
print(f"{model.num_parameters()} parameters, receptive field {receptive_field(model.dilations)}")
r = train_wavenet(model, q, labels=np.arange(4), steps=600, window=64, batch=16, lr=1e-2, seed=0)
print(f"loss {r.losses[0]:.2f} -> {r.losses[-1]:.2f} nats (uniform: {np.log(levels):.2f})")

# Every class starts from the same 250 Hz prompt; the condition alone picks the tone.
prompt = np.repeat(q[:1, :32], 4, axis=0)
out = model.generate(prompt, 400, labels=np.arange(4), temperature=1.0, seed=0)
wave = mu_law_decode(out[:, 32:], levels)
spectrum = np.abs(np.fft.rfft(wave - wave.mean(axis=1, keepdims=True), axis=1))
peaks = np.fft.rfftfreq(400, 1 / sr)[spectrum.argmax(axis=1)]
for f, p in zip(freqs, peaks, strict=True):
    print(f"  class {f:6.0f} Hz -> generated peak at {p:6.0f} Hz")
assert np.all(np.abs(peaks - freqs) <= 20)  # one FFT bin is 20 Hz

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
plot_waveforms({f"{f:.0f} Hz": w[:80] for f, w in zip(freqs, wave, strict=True)}, sr=sr, ax=ax1)
plot_curves({"WaveNet": r.losses}, smooth=20, ax=ax2)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Use ``dilations=(1, 1, 1, 1, 1)``. How large is the receptive field, and can the model
# still hold the 250 Hz period of 32 samples? See :doc:`/exercises/multimodal`.
