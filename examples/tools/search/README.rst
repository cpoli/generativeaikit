Sparse and approximate search
-----------------------------

Ranking Shakespeare passages for a query: term weighting from coordination matching to
TF-IDF and BM25, then approximate nearest-neighbour indexes (LSH, product quantization,
HNSW) scored by ``recall@10`` against brute-force search. Two examples rank by more than the
query's own words: relevance feedback (Rocchio, HyDE) and the links between pages
(PageRank).
