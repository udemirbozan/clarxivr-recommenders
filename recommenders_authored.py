"""
CLArXivR — recommenders authored by Umut Emek Demirbozan
=========================================================

This file inlines the source of the modules in ``clarxivr/recommenders/``
that contain my authorship, gathered into a single document for ease of
review. The original files live at ``clarxivr/recommenders/`` in the same
repository.

This file is intended for reading, not running. Imports refer to sibling
modules of the original package layout (``..paper``, ``..paper_library``,
``..utils``) and are not resolved here.

Authorship
----------
The algorithmic content below — the profile-vector method, the kNN-mean
method, and the per-paper display ranking criteria — is mine. The class
hierarchy, helper decomposition, type hints, and docstring polish in the
``base.py`` section were AI-assisted refactoring of code I had already
written and was using.

A third recommender in the same directory, ``SoftmaxRecommender``
(``recommenders/softmax.py``), is **not** my authorship and is excluded
from this file.

The wider CLArXivR system uses the ``cmbagent`` / AG2 multi-agent
framework from Prof. Boris Bolliet's group at the University of
Cambridge; that framework is not used by the recommender modules below.

Contents
--------
1. recommenders/base.py            — shared base class and helpers
2. recommenders/profile_vector.py  — profile-vector engine
3. recommenders/knn_mean.py        — kNN-mean engine
"""


# ============================================================================
# recommenders/base.py
# ============================================================================

"""Shared base class and helpers for the swappable recommender engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from ..paper import Paper
from ..paper_library import PaperLibrary
from ..utils import get_embeddings_helper
from ..utils.weights import normalize_abstract_title_weights, normalize_weights


LibraryWeightSpec = Union[Sequence[float], Dict[str, float], np.ndarray, None]


@dataclass
class Recommendation:
    """One recommended paper plus its related-paper context.

    Attributes:
        recommended_paper: The candidate paper being surfaced.
        related_papers: Library papers used to justify the recommendation.
        related_paper_similarities: Per-related-paper relevance signal
            (cosine for the recommender, Yes-probability after rerank;
            disambiguated by ``is_reranked``).
        related_paper_libraries: Internal library label per related paper.
        related_paper_weights: Per-related-paper aggregation weight
            (library × per-paper, normalised); also used by the reranker
            to pool its per-pair scores.
        relevance: Aggregate score for ranking the recommendation.
        is_reranked: True when ``related_paper_similarities`` carries
            reranker Yes-probabilities rather than raw cosine similarity.
    """

    recommended_paper: Paper
    related_papers: List[Paper] = field(default_factory=list)
    related_paper_similarities: List[float] = field(default_factory=list)
    related_paper_libraries: List[str] = field(default_factory=list)
    related_paper_weights: List[float] = field(default_factory=list)
    relevance: float = 0.0
    is_reranked: bool = False


class AbstractRecommender(ABC):
    """Common state and helpers shared by every recommender engine."""

    def __init__(
        self,
        libraries: List[PaperLibrary],
        library_weights: LibraryWeightSpec = None,
        library_labels: Optional[List[str]] = None,
        title_weight: float = 0.1,
        abstract_weight: float = 0.9,
    ):
        if not libraries:
            raise ValueError("AbstractRecommender requires at least one PaperLibrary")

        models = {l.get_embedding_model() for l in libraries}
        if len(models) != 1:
            raise ValueError(
                f"All libraries must use the same embedding model; got {sorted(models)}"
            )

        self.libraries: List[PaperLibrary] = libraries

        if library_labels is None:
            library_labels = [f"library_{i}" for i in range(len(libraries))]
        if len(library_labels) != len(libraries):
            raise ValueError(
                f"library_labels length ({len(library_labels)}) must match number of libraries ({len(libraries)})"
            )
        self.library_labels: List[str] = list(library_labels)

        self.library_weights: np.ndarray = self._resolve_library_weights(library_weights)
        self.title_weight, self.abstract_weight = normalize_abstract_title_weights(
            title_weight, abstract_weight
        )
        self.library_paper_counts: List[int] = [len(lib) for lib in libraries]

        self._build_paper_weights()
        self._build_library_label_index()

        self._embeddings_helper = get_embeddings_helper(libraries[0].get_embedding_model())

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _resolve_library_weights(self, raw: LibraryWeightSpec) -> np.ndarray:
        """Accept dict / sequence / ndarray / None and return a normalized ndarray."""
        if raw is None:
            return normalize_weights([1.0] * len(self.libraries))

        if isinstance(raw, dict):
            unknown = set(raw.keys()) - set(self.library_labels)
            if unknown:
                raise ValueError(
                    f"Unknown library labels in weights dict: {sorted(unknown)}. "
                    f"Known: {self.library_labels}"
                )
            arr = [float(raw.get(label, 0.0)) for label in self.library_labels]
            return normalize_weights(arr)

        return normalize_weights(list(raw))

    def _build_paper_weights(self) -> None:
        """Concatenate per-library weight columns scaled by library_weights, normalised globally."""
        segments = [
            self.library_weights[i] * lib.papers["weight"].to_numpy(dtype=float)
            if not lib.papers.empty else np.zeros(0)
            for i, lib in enumerate(self.libraries)
        ]
        self.paper_weights = np.concatenate(segments) if any(s.size for s in segments) else np.zeros(0)
        total = self.paper_weights.sum()
        if total > 0:
            self.paper_weights = self.paper_weights / total

    def _build_library_label_index(self) -> None:
        """Length-N array mapping each global row index to its library label."""
        labels: List[str] = []
        for label, count in zip(self.library_labels, self.library_paper_counts):
            labels.extend([label] * count)
        self.library_label_by_global_idx = np.array(labels, dtype=object)

    # ------------------------------------------------------------------
    # Embedding + cosine helpers
    # ------------------------------------------------------------------

    def _stack_library_embeddings(self, prop: str) -> np.ndarray:
        """Vertically stack embedding matrices for ``"title"`` or ``"abstract"``."""
        mats = [lib.get_embedding_matrix(prop) for lib in self.libraries if not lib.papers.empty]
        return np.vstack(mats) if mats else np.zeros((0, 0))

    def _embed_papers(self, papers: List[Paper]) -> tuple[np.ndarray, np.ndarray]:
        """Return (title_embeddings, abstract_embeddings) for ``papers``."""
        title_emb = np.atleast_2d(self._embeddings_helper([p.title for p in papers]))
        abstract_emb = np.atleast_2d(self._embeddings_helper([p.abstract for p in papers]))
        return title_emb, abstract_emb

    def _combined_normalised(
        self, title_emb: np.ndarray, abstract_emb: np.ndarray
    ) -> np.ndarray:
        """Blend title + abstract embeddings by the configured weights and renormalise.

        Upstream embeddings are *meant* to be unit-norm but tend to drift slightly,
        and the weighted blend definitely isn't unit-norm. Renormalising once here
        lets every downstream cosine become a plain dot product.
        """
        if title_emb.size == 0 or abstract_emb.size == 0:
            return np.zeros((0, 0))
        weighted = self.title_weight * title_emb + self.abstract_weight * abstract_emb
        norms = np.linalg.norm(weighted, axis=-1, keepdims=True)
        return weighted / np.where(norms == 0, 1.0, norms)

    @staticmethod
    def _cosine(query: np.ndarray, library: np.ndarray) -> np.ndarray:
        """Plain inner product. Inputs are expected to be unit-norm rows."""
        if query.size == 0 or library.size == 0:
            return np.zeros(
                (query.shape[0] if query.ndim > 1 else 0,
                 library.shape[0] if library.ndim > 1 else 0)
            )
        return query @ library.T

    @staticmethod
    def _weighted_mean(values: np.ndarray, weights: np.ndarray, *, axis: int = -1) -> np.ndarray:
        """Weighted mean along ``axis`` with safe fallback to plain mean for zero-weighted slices."""
        sums = weights.sum(axis=axis)
        safe = np.where(sums > 0, sums, 1.0)
        weighted = (values * weights).sum(axis=axis) / safe
        plain = values.mean(axis=axis)
        return np.where(sums > 0, weighted, plain)

    # ------------------------------------------------------------------
    # Recommendation construction
    # ------------------------------------------------------------------

    def _global_idxs_to_papers(self, global_idxs: np.ndarray) -> List[Paper]:
        """Resolve a batch of flat row indices across the concatenated libraries."""
        papers: List[Paper] = []
        for j in global_idxs:
            offset = 0
            for lib in self.libraries:
                n = len(lib)
                if j < offset + n:
                    papers.append(lib[int(j - offset)])
                    break
                offset += n
            else:
                raise IndexError(f"global index {int(j)} out of range")
        return papers

    def _build_recommendation(
        self,
        *,
        query_paper: Paper,
        relevance: float,
        display_indices: np.ndarray,
        similarity_row: np.ndarray,
    ) -> Recommendation:
        """Bundle per-query display indices into a Recommendation.

        ``display_indices`` are global library row indices in display order;
        ``similarity_row`` is the per-query cosine row used for the displayed
        per-paper scores.
        """
        idxs = np.asarray(display_indices)
        return Recommendation(
            recommended_paper=query_paper,
            related_papers=self._global_idxs_to_papers(idxs),
            related_paper_similarities=similarity_row[idxs].astype(float).tolist(),
            related_paper_libraries=self.library_label_by_global_idx[idxs].tolist(),
            related_paper_weights=self.paper_weights[idxs].astype(float).tolist(),
            relevance=float(relevance),
        )

    # ------------------------------------------------------------------
    # Subclass contract
    # ------------------------------------------------------------------

    @abstractmethod
    def recommend(
        self,
        papers: List[Paper],
        n_max_recommended: int,
        n_max_related: int,
        **kwargs,
    ) -> List[Recommendation]:
        """Score ``papers`` against the libraries and return ranked recommendations."""


# ============================================================================
# recommenders/profile_vector.py
# ============================================================================

"""Profile-vector recommender engine."""

from __future__ import annotations

import logging
from typing import List

import numpy as np

from ..paper import Paper
from .base import AbstractRecommender, Recommendation

logger = logging.getLogger(__name__)


class ProfileVectorRecommender(AbstractRecommender):
    """Rank papers by cosine with a single paper_weights-weighted profile."""

    def recommend(
        self,
        papers: List[Paper],
        n_max_recommended: int,
        n_max_related: int,
    ) -> List[Recommendation]:
        if not papers or not any(self.library_paper_counts):
            return []
        if not np.any(self.paper_weights > 0):
            logger.warning("[ProfileVectorRecommender] paper weights all zero; nothing to recommend")
            return []

        lib = self._combined_normalised(
            self._stack_library_embeddings("title"),
            self._stack_library_embeddings("abstract"),
        )

        profile = self.paper_weights @ lib
        profile_norm = np.linalg.norm(profile)
        if profile_norm == 0:
            logger.warning("[ProfileVectorRecommender] degenerate profile vector")
            return []
        profile = profile / profile_norm

        title_emb, abstract_emb = self._embed_papers(papers)
        q = self._combined_normalised(title_emb, abstract_emb)

        relevance_scores = q @ profile                          # (n_query,)
        pairwise = self._cosine(q, lib)                         # (n_query, n_lib)
        # Per-paper contribution to the profile inner product is the per-paper
        # display ranking criterion: paper_weight × cos(q, j).
        contributions = pairwise * self.paper_weights[None, :]

        cap = max(n_max_related, 1)
        # argsort is ascending; flip to take the top-cap by contribution.
        display_idx = np.argsort(contributions, axis=1)[:, -cap:][:, ::-1]
        ranking = np.argsort(relevance_scores)[::-1][:n_max_recommended]

        return [
            self._build_recommendation(
                query_paper=papers[int(q_idx)],
                relevance=relevance_scores[q_idx],
                display_indices=display_idx[q_idx],
                similarity_row=pairwise[q_idx],
            )
            for q_idx in ranking
        ]


# ============================================================================
# recommenders/knn_mean.py
# ============================================================================

"""kNN-mean recommender engine."""

from __future__ import annotations

import logging
from typing import List

import numpy as np

from ..paper import Paper
from .base import AbstractRecommender, Recommendation

logger = logging.getLogger(__name__)


class KNNMeanRecommender(AbstractRecommender):
    """Top-k cosine neighbours, paper_weights-weighted mean for relevance."""

    def recommend(
        self,
        papers: List[Paper],
        n_max_recommended: int,
        n_max_related: int,
        *,
        n_neighbors: int = 10,
    ) -> List[Recommendation]:
        if not papers or not any(self.library_paper_counts):
            return []
        if not np.any(self.paper_weights > 0):
            logger.warning("[KNNMeanRecommender] paper weights all zero; nothing to recommend")
            return []

        lib = self._combined_normalised(
            self._stack_library_embeddings("title"),
            self._stack_library_embeddings("abstract"),
        )
        title_emb, abstract_emb = self._embed_papers(papers)
        q = self._combined_normalised(title_emb, abstract_emb)

        sim = self._cosine(q, lib)                              # (n_query, n_lib)
        k = max(min(n_neighbors, sim.shape[1]), 1)

        # Per-query top-k by raw cosine, ordered descending so the display ranking
        # below (paper_weight × cos contribution) walks them in score order.
        top_idx = np.argsort(sim, axis=1)[:, -k:][:, ::-1]      # (n_query, k)
        top_sim = np.take_along_axis(sim, top_idx, axis=1)
        top_w = self.paper_weights[top_idx]

        relevance_scores = self._weighted_mean(top_sim, top_w, axis=1)
        ranking = np.argsort(relevance_scores)[::-1][:n_max_recommended]

        cap = max(n_max_related, 1)
        # Within each query's top-k, rerank by per-paper contribution to the
        # weighted mean and keep the top ``cap``.
        contributions = top_w * top_sim
        contrib_order = np.argsort(contributions, axis=1)[:, -cap:][:, ::-1]
        display_idx = np.take_along_axis(top_idx, contrib_order, axis=1)

        return [
            self._build_recommendation(
                query_paper=papers[int(q_idx)],
                relevance=relevance_scores[q_idx],
                display_indices=display_idx[q_idx],
                similarity_row=sim[q_idx],
            )
            for q_idx in ranking
        ]
