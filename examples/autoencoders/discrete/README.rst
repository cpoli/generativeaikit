Discrete latents
----------------

Vector quantisation gives an autoencoder a finite vocabulary of codes: the VQ-VAE with
its straight-through gradient and codebook usage, and the two-level VQ-VAE-2 whose codes
are modelled, and sampled, by a small autoregressive transformer prior. Gumbel-softmax
trains through a discrete choice by relaxing it.
