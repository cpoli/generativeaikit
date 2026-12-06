# S10: `multimodal` (wave 3)

Follow `prompts/_domain.md` with `<name>` = `multimodal`.

**Allowed imports:** `neural`, `datasets`, and from earlier waves only the public names of `tokens`, `autoencoders` (VQ-VAE), `adversarial` and `diffusion`, read from their `__init__.py` exports.

**Notes:**
- Image–text work uses `datasets` shapes plus the caption grammar. CLIP and SigLIP: retrieval accuracy on held-out attribute combinations.
- DALL·E: a VQ-VAE tokenizer plus `TinyGPT` over the caption tokens followed by the image tokens. Flamingo, BLIP-2 and LLaVA: freeze a small 'vision encoder' and a small LM, and train only the bridge.
- WaveNet and SoundStream: `datasets.tones` only.
- Chameleon: early fusion of image and text tokens in one vocabulary.
