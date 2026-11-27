"""Diverse-subset selection: this sample's own farthest-point sampling (k-center greedy).

This is not lightly code. Distances are computed in `selection_space`: the
embeddings are L2-normalized, centered, and projected onto their top principal
components (32 of 128 by default), normalized again. With embeddings learned from
scratch on a small pool, the low-variance dimensions are mostly noise, and in the
full space farthest-point sampling chases noisy outliers more often instead of
spreading across the pool's main modes. `--pca-dims 0` uses all dimensions. The first pick is the image
closest to the pool's mean embedding (deterministic, a typical image), unless
earlier rounds already selected images: then those count as already chosen and
are never picked again. Each next pick is the image farthest from everything
chosen so far.
"""

from collections import Counter

import numpy as np

DEFAULT_PCA_DIMS = 32


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def selection_space(emb: np.ndarray, pca_dims: int = DEFAULT_PCA_DIMS) -> np.ndarray:
    """L2-normalize, center, keep the top `pca_dims` principal components, L2-normalize again.

    Distances in the result are cosine-like distances within that subspace. 0 keeps all dimensions.
    """
    x = l2_normalize(emb)
    if pca_dims <= 0:
        return x
    xc = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return l2_normalize(xc @ vt[:pca_dims].T)


def farthest_point_sampling(emb: np.ndarray, k: int, initial=()) -> tuple[list[int], list[float]]:
    """Return (indices, distance of each pick to the nearest earlier pick).

    `initial` holds indices already selected in earlier rounds; they are never returned.
    """
    x = np.asarray(emb, dtype=np.float32)
    n = len(x)
    initial = sorted(set(int(i) for i in initial))
    k = min(k, n - len(initial))
    if k <= 0:
        return [], []
    taken = np.zeros(n, dtype=bool)
    min_d = np.full(n, np.inf, dtype=np.float64)
    for i in initial:
        taken[i] = True
        min_d = np.minimum(min_d, np.linalg.norm(x - x[i], axis=1))
    picks, dists = [], []
    if not initial:
        first = int(np.argmin(np.linalg.norm(x - x.mean(axis=0), axis=1)))
        picks.append(first)
        dists.append(0.0)
        taken[first] = True
        min_d = np.linalg.norm(x - x[first], axis=1).astype(np.float64)
    while len(picks) < k:
        cand = np.where(taken, -1.0, min_d)
        nxt = int(np.argmax(cand))
        picks.append(nxt)
        dists.append(float(min_d[nxt]))
        taken[nxt] = True
        min_d = np.minimum(min_d, np.linalg.norm(x - x[nxt], axis=1))
    return picks, dists


def classes_covered(names, labels: dict[str, str]) -> int:
    return len({labels[n] for n in names if n in labels})


def class_counts(names, labels: dict[str, str]) -> dict[str, int]:
    return dict(sorted(Counter(labels[n] for n in names if n in labels).items()))


def random_baseline(candidates: list[str], k: int, labels: dict[str, str], trials: int = 1000,
                    seed: int = 0) -> list[int]:
    """Classes covered by `trials` seeded random subsets of size k drawn from candidates."""
    rng = np.random.default_rng(seed)
    k = min(k, len(candidates))
    arr = np.array(candidates, dtype=object)
    return [classes_covered(arr[rng.choice(len(arr), size=k, replace=False)], labels)
            for _ in range(trials)]
