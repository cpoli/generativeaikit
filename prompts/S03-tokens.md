# S03: `tokens` (wave 1)

Follow `prompts/_domain.md` with `<name>` = `tokens`.

**Allowed imports:** `datasets.shakespeare` only. No engine.

**Notes:**
- BPE, WordPiece, Unigram-LM, SentencePiece-style whitespace handling, byte-level BPE and BPE-dropout all share one `Tokenizer` protocol (`encode`, `decode`, round-trip test) defined in `core/base.py`.
- word2vec, GloVe and fastText train with hand-written gradients in NumPy, on Shakespeare words, in under 30 s. Analogies are qualitative at this scale: assert a rank, not an exact match.
- BLT patching uses next-byte entropy from a small byte n-gram model that you build in this domain, not the engine.
- Glitch tokens: reproduce the mechanism (token embeddings that never get trained and so are under-trained) on a toy setup.
