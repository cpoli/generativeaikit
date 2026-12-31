Audio
-----

Raw audio as a sequence: WaveNet's dilated causal convolutions over mu-law samples, and
SoundStream's residual vector quantizer that turns audio into a few tokens per frame. Then
speech recognition: CTC's loss for transcripts without timing, and wav2vec 2.0's learning
from unlabelled audio.
