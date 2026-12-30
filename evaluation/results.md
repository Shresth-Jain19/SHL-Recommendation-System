# Search results

Mean over 25 queries. Labels: written by Claude and checked twice (the second pass, after the keyword baseline had been run, searched all 389 descriptions for each query's key terms and added 11 labels); not yet reviewed by the project owner.

| Method | recall@3 | recall@5 | recall@10 | precision@3 | precision@5 | precision@10 | reciprocal_rank |
|---|---|---|---|---|---|---|---|
| app | 0.636 | 0.791 | 0.946 | 0.853 | 0.672 | 0.420 | 0.965 |
| bm25-200 | 0.535 | 0.686 | 0.861 | 0.720 | 0.592 | 0.372 | 0.904 |
| bm25-full | 0.542 | 0.711 | 0.802 | 0.720 | 0.600 | 0.352 | 0.850 |
| mpnet-200 | 0.531 | 0.702 | 0.846 | 0.653 | 0.552 | 0.356 | 0.868 |
| mpnet-full | 0.468 | 0.664 | 0.818 | 0.587 | 0.528 | 0.340 | 0.781 |
