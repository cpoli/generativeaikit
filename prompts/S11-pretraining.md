# S11: `pretraining` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `pretraining`.

**Allowed imports:** `neural`, `datasets`.

**Notes:**
- Each objective (causal LM, MLM, span corruption, ELECTRA, fill-in-the-middle, multi-token prediction) is a data-collator plus loss pair over a shared small Transformer, so the examples compare them at equal compute.
- Schedules (SGDR, warmup, WSD), mixed precision with loss scaling (float16 overflow shown, then fixed), μP (a width sweep showing that the LR optimum stays put), and Muon (Newton–Schulz orthogonalization) are all on Shakespeare.
- Dedup and memorization: insert repeated passages, then measure verbatim extraction against the number of copies.
- DoReMi: a mixture of `datasets` tasks.
