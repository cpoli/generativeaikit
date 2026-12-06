# S15: `efficiency` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `efficiency`.

**Allowed imports:** `neural`, `datasets`.

**Notes:**
- Quantization (int8 absmax/zero-point, LLM.int8 outlier split, GPTQ, AWQ, NF4) and pruning (OBD, OBS, magnitude, SparseGPT, lottery ticket): apply to one trained `TinyGPT` checkpoint and plot perplexity against bits or sparsity.
- FlashAttention and online softmax: tiled NumPy attention that equals naive attention to 1e-12, and the counted memory traffic. Say that the speedup does not show up in NumPy.
- PagedAttention and H2O: KV-cache block tables and eviction policies on simulated request traces.
- LoRA and QLoRA: rank sweep against full fine-tuning. MoE and Switch: router load-balancing loss and expert utilization.
- BitNet b1.58: ternary weights with a straight-through estimator.
