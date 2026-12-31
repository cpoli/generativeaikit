Retrieval-augmented language models
-----------------------------------

A TinyGPT next to a datastore of Shakespeare: kNN-LM mixes in the next tokens of its
nearest contexts, RAG conditions on retrieved chunks and marginalises over them, and
RETRO reads neighbours through chunked cross-attention. Each is scored by perplexity on
``shakespeare('val')``. REALM learns to retrieve from the prediction loss alone, on toy
documents that state one value each.
