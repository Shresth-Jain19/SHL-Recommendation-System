# LLM relevance check

Each model judged 250 results (the app's top 10 for each query); 89 are relevant according to the labels. Labels: written by Claude and checked twice (the second pass, after the keyword baseline had been run, searched all 389 descriptions for each query's key terms and added 11 labels); not yet reviewed by the project owner.

| Model | Relevant kept | Irrelevant rejected | Balanced accuracy | AUC | Seconds per result |
|---|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | 100.0% | 0.6% | 50.3% | 0.661 | 0.3 |
| Qwen/Qwen2.5-1.5B-Instruct | 91.0% | 16.8% | 53.9% | 0.842 | 0.7 |

Guessing scores 50% balanced accuracy and 0.5 AUC.

Re-ordering the top 10 by the model's confidence:

| Model | Measure | App order | Re-ordered | 95% interval for the change |
|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | precision@3 | 0.653 | 0.533 | -0.267 to +0.013 |
| Qwen/Qwen2.5-0.5B-Instruct | recall@3 | 0.531 | 0.364 | -0.328 to -0.019 |
| Qwen/Qwen2.5-0.5B-Instruct | reciprocal_rank | 0.868 | 0.695 | -0.332 to -0.016 |
| Qwen/Qwen2.5-1.5B-Instruct | precision@3 | 0.653 | 0.760 | -0.027 to +0.240 |
| Qwen/Qwen2.5-1.5B-Instruct | recall@3 | 0.531 | 0.622 | -0.014 to +0.195 |
| Qwen/Qwen2.5-1.5B-Instruct | reciprocal_rank | 0.868 | 0.948 | -0.053 to +0.218 |
