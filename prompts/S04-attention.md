# S04: `attention` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `attention`.

**Allowed imports:** `neural`, `datasets`.

**Notes:**
- Build each variant as a drop-in replacement for `neural.CausalSelfAttention` (same call signature), so examples can swap them inside a `TinyGPT`-like stack that you assemble locally.
- Position schemes (sinusoidal, relative, RoPE, ALiBi, position interpolation): train short, evaluate long on `datasets` copy and recall tasks, and plot loss against position.
- MQA, GQA and MLA: show KV-cache bytes against quality at equal parameter counts.
- Attention sinks: show the attention mass on token 0 in a trained small model, and the streaming window with and without a sink.
