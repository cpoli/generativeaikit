r"""
2021 -- SoundStream: residual vector quantization of audio
==========================================================

SoundStream (Zeghidour et al., 2021) compresses audio into a few discrete tokens per
frame with a residual vector quantizer: stage :math:`s` quantizes what the earlier
stages left over, :math:`r_{s+1} = r_s - q_s(r_s)` with :math:`r_1 = x`, and the
decoder sums :math:`\hat x = \sum_s q_s(r_s)`. Each stage adds :math:`\log_2 K` bits
per frame, so one model covers many bitrates by dropping late stages. The codes are
the audio tokens that later audio language models predict.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets as ds
from generativeaikit.multimodal import fit_rvq, frames, rvq_decode, rvq_encode, snr_db
from generativeaikit.multimodal.visualizers.plots import plot_waveforms

sr, size = 8000, 16
rng = np.random.default_rng(0)
train = ds.tones(rng.uniform(200, 1200, 24), sr=sr, seconds=0.25, noise=0.01, seed=0)
test = ds.tones(np.array([330.0, 660.0, 990.0]), sr=sr, seconds=0.25, noise=0.01, seed=1)
x, y = frames(train.waves, size), frames(test.waves, size)
rvq = fit_rvq(x, stages=4, k=16, steps=20, seed=0)
codes = rvq_encode(rvq, y)
snr = [snr_db(y, rvq_decode(rvq, codes, stages=s)) for s in range(1, 5)]
for s, v in enumerate(snr, start=1):
    print(f"{s} stages: {s * np.log2(16) * sr / size:6.0f} bits/s, SNR {v:5.1f} dB")
assert all(b > a + 1.0 for a, b in zip(snr, snr[1:], strict=False))

recon = rvq_decode(rvq, codes, stages=1).reshape(len(test.waves), -1)
full = rvq_decode(rvq, codes).reshape(len(test.waves), -1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
n = 96
plot_waveforms(
    {"330 Hz": test.waves[0, :n], "1 stage": recon[0, :n], "4 stages": full[0, :n]}, sr=sr, ax=ax1
)
ax2.plot(range(1, 5), snr, "o-")
ax2.set_xlabel("RVQ stages")
ax2.set_ylabel("SNR (dB)")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Spend the same 16 bits per frame as one codebook of 65,536 entries. Why is that
# impractical, and what does RVQ buy? See :doc:`/exercises/multimodal`.
