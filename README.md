# CLArXivR recommenders — code sample

This repository contains a single Python file, `recommenders_authored.py`,
that inlines the source of the recommender engines I authored for
[CLArXivR] — a literature
discovery system I am building after a Cambridge visit hosted by
Prof. Boris Bolliet.

## What's in the file

Two swappable recommender engines and the shared base class they extend:

- `ProfileVectorRecommender` — ranks candidate papers against a single
  weighted profile vector built from the user's library, with per-paper
  display ranking by contribution to the inner product.
- `KNNMeanRecommender` — paper-weighted top-k cosine neighbours, with
  relevance computed as the weighted mean of the top-k cosines and
  per-paper display ranking by contribution to that weighted mean.
- `AbstractRecommender` (in `base.py`) — shared infrastructure:
  library-weight normalisation, blended title+abstract embeddings, and
  a single renormalisation step so all downstream cosines reduce to dot
  products.

## Authorship

The algorithmic content here — the two methods, the per-paper display
ranking criteria, and the design choices around weight handling and
embedding normalisation — is mine. The class hierarchy, helper
decomposition, type hints, and docstring polish in `base.py` were
AI-assisted refactoring of code I had already written and was using.

The wider CLArXivR system uses the `cmbagent` / AG2 multi-agent
framework from Prof. Boris Bolliet's group at the University of
Cambridge; that framework is not used by the recommender modules
shown here.

## Author

Umut Emek Demirbozan 