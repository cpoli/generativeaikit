# S17: `tools` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `tools`.

**Allowed imports:** `neural`, `datasets`.

**Notes:**
- Retrieval: TF-IDF, BM25, LSH, PQ and HNSW work over Shakespeare passages. Test recall@k against brute-force search. DPR and ColBERT: tiny dual encoders trained on synthetic query and passage pairs.
- kNN-LM, RAG and RETRO: put a retrieval datastore next to a `TinyGPT` and show the perplexity change on `shakespeare('val')`.
- Agents (ReAct, Toolformer, Reflexion, debate, generative agents) run against simulated tools only: a calculator, a key-value store, a toy SQL table and a gridworld. The policy is a scripted or tiny trained model. Measure task success.
- Lost in the middle: recall accuracy against the position of the relevant item in the context, using associative recall.
