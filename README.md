# Retrieval and Recommendation ML Algorithms

Machine learning for search and recommendation, implemented in Python: matrix
factorization trained from scratch with SGD, sequential recommenders
(TransRec, FOSSIL, SASRec) with hyperparameter tuning, an LLM
recommendation evaluation, and the classical retrieval and link-analysis
methods they build on.

## Highlights

- **Matrix factorization from scratch (NumPy):** per-rating SGD updates with L2
  regularization, tuned over epochs, latent dimension and regularization weight.
- **Learned bias terms:** extended MF to `mu + b_u + b_i + P_u . Q_i`, which
  improved test RMSE from about 0.900 to about 0.873.
- **Sequential recommenders (RecBole):** TransRec, FOSSIL and SASRec compared
  on MovieLens 100K, with a learning-rate and embedding-size sweep.
- **LLM recommendations:** a qualitative study of where Gemini recommends well
  and where it fails (popularity bias, weak list ordering).
- **Retrieval foundations:** inverted and positional indexes, TF-IDF, BM25,
  PageRank, personalized PageRank and HITS.

![Results](assets/results.png)

## Tech stack

| Area | Tools |
|---|---|
| Matrix factorization, CF, ranking | Python, NumPy, SciPy (sparse matrices), pandas |
| Sequential recommenders | RecBole, PyTorch |
| Link analysis | NetworkX |
| Plots | Matplotlib |
| Tests | pytest |

## 1. Matrix factorization (`recsys.ipynb`)

Data: MovieLens 1M, 70/30 random train/test split, RMSE on held-out ratings.

For each observed rating, in shuffled order each epoch, the user and movie
latent vectors are updated by gradient descent:

```
P_u <- P_u - lr * [ 2 (P_u . Q_i - r_ui) Q_i + 2 * reg * P_u ]
Q_i <- Q_i - lr * [ 2 (P_u . Q_i - r_ui) P_u + 2 * reg * Q_i ]
```

Hyperparameters were tuned with test-RMSE curves: best epoch 18, latent
dimension 5, regularization weight 0.0015.

The biased version learns a user bias and a movie bias on top of the global
mean, initializes latent factors near zero, and clips predictions to the 1 to 5
rating range. The biases absorb how generous a user is and how good a movie is
overall, so the latent factors only model taste interactions.

| Model | Test RMSE |
|---|---|
| Movie average (non-personalized) | 0.979 |
| Baseline estimate (global mean + user bias + item bias) | 0.936 |
| User-user CF, Pearson, 5 neighbors | 1.066 |
| Matrix factorization (SGD) | ~0.900 |
| Matrix factorization + learned biases | ~0.873 |

User-user CF with only 5 neighbors did worse than the baseline: the rating
matrix is sparse and the similarities are noisy. MF uses all of a user's
ratings and is trained directly on the error of known ratings.

## 2. Sequential recommenders (`sequential_recsys_and_llm.ipynb`)

Data: MovieLens 100K via RecBole (`ml-100k`), next-item prediction, metrics
recall@10 and ndcg@10.

- **TransRec** (translation-based): default recall@10 0.0679. After sweeping
  learning rate (0.0005 to 0.005) and embedding size (32, 64, 128), the best
  setting (lr 0.003, size 128) reached recall@10 0.1113, about +64%.
- **FOSSIL** (item similarity + high-order Markov chain): default recall@10
  0.1156. Best tuned recall@10 was 0.1410 (lr 0.005, size 32). Smaller
  embeddings did better on average, which fits a small dataset.
- **SASRec** (self-attention): untuned defaults gave recall@10 0.1251 and
  ndcg@10 0.0593, beating both default models and the best tuned TransRec. It
  did not beat the best tuned FOSSIL on recall.

| Model | recall@10 | ndcg@10 |
|---|---|---|
| TransRec (default) | 0.0679 | 0.0302 |
| TransRec (best tuned) | 0.1113 | 0.0517 |
| FOSSIL (default) | 0.1156 | 0.0535 |
| FOSSIL (best tuned) | 0.1410 | ~0.062 |
| SASRec (default) | 0.1251 | 0.0593 |

Why SASRec does well: self-attention can weight every earlier item in the
sequence, while TransRec looks only at the last item and FOSSIL at a few
recent ones. Why it does not dominate here: attention models have many
parameters and usually need more data than ml-100k offers.

Caveats: each setting is a single run, SASRec was not tuned, and the tuned
baselines were selected on test scores, so small gaps may be noise.

## 3. LLM recommendation evaluation

Gemini was tested on two kinds of prompts, with me as the judge.

- **Worked well:** a specific, domain-bounded request (recent papers on
  reinforcement-learning rerankers), where there are few ways to go wrong.
- **Failed:** recommending movies for a fan of Casino Royale and John Wick.
  Sicario was ranked first although it fits worse than closer matches, which
  looks like popularity bias, and the list order disagreed with the usual
  preference (Skyfall > Fallout > Atomic Blonde).

## 4. Retrieval and link analysis (foundations)

- `lyrical_search_engine.ipynb`: tokenizer, inverted index with Boolean
  retrieval, positional index for phrase queries over 1,000 song lyrics.
- `ranking_with_text_and_links.ipynb`: ranked retrieval with TF-IDF sum,
  TF-IDF cosine and BM25; PageRank, personalized PageRank and HITS (NetworkX)
  on an artist graph of about 7K nodes where edges connect artists sharing a
  genre tag. BM25 and cosine handle document length differently from a raw
  TF-IDF sum, which changes the top results for multi-word queries.

## Standalone implementation (`mf.py`)

`mf.py` is a reusable version of the matrix factorization code from the
notebook: one class (`MatrixFactorization`) with optional user and item biases,
L2 regularization, prediction clipping and per-epoch validation RMSE. It works
on (user, item, rating) arrays rather than dense matrices. Tests in `tests/`
check that the loss decreases, that the model beats the global-mean baseline,
that predictions stay in range, and that biases help on biased data.

```
python -m pytest tests     # runs on synthetic data, no download needed
python mf.py               # demo: uses ratings.dat if present, else synthetic data
```

The numbers in the tables above come from the notebooks, not from `mf.py`.

## Repository layout

```
mf.py                              standalone matrix factorization
tests/test_mf.py                   unit tests for mf.py
recsys.ipynb                       baselines, user-user CF, MF, biased MF
sequential_recsys_and_llm.ipynb    TransRec, FOSSIL, SASRec, LLM evaluation
ranking_with_text_and_links.ipynb  TF-IDF, BM25, PageRank, HITS
lyrical_search_engine.ipynb        inverted index, Boolean and phrase queries
assets/results.png                 summary figure
requirements.txt                   dependencies
```

## Notebooks

| Notebook | Covers |
|---|---|
| `recsys.ipynb` | MovieLens 1M: baselines, user-user CF, matrix factorization, biased MF |
| `sequential_recsys_and_llm.ipynb` | TransRec, FOSSIL, SASRec with RecBole; LLM recommendation tests |
| `ranking_with_text_and_links.ipynb` | TF-IDF, cosine, BM25; PageRank, personalized PageRank, HITS |
| `lyrical_search_engine.ipynb` | Tokenizer, inverted index, Boolean and phrase queries |

## Running it

```
pip install -r requirements.txt
```

`recbole`, `torch`, `ray` and `kmeans_pytorch` are only needed for
`sequential_recsys_and_llm.ipynb`. Put `ratings.dat` (MovieLens 1M) next to
`recsys.ipynb`, and the lyrics file next to the two search notebooks.

Datasets are not included: get MovieLens 1M from GroupLens (RecBole downloads
`ml-100k` itself) and the Genius lyrics data from the original source. The
train/test split is random with no fixed seed, so numbers vary slightly between
runs.

## Notes

Texas A&M coursework (2026). PageRank, HITS and the sequential models use
NetworkX and RecBole; the search and matrix factorization code is my own
implementation (a few starter functions were provided and are marked in the
notebooks).

## License

MIT, see `LICENSE`. The datasets have their own terms.
