Bridging frozen models
----------------------

A frozen vision encoder and a frozen language model, joined by a small trainable
bridge: Flamingo's gated cross-attention, BLIP-2's Q-Former and LLaVA's linear projection.
All three share one ViT and one caption LM trained beforehand; only the bridge learns. A last
example polls a model about objects that are not in the image (POPE).
