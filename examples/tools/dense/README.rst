Dense retrieval
---------------

Retrievers trained on query-passage pairs instead of matching words: DPR's dual encoder
and ColBERT's late interaction, on synthetic queries whose words are swapped for
synonyms the passages never contain. A cross-encoder then re-orders the results of a first
search by reading query and passage together.
