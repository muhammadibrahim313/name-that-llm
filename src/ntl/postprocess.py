"""Test-time structure: recover prompt groups from text and assign models jointly within them."""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer


def topic_clusters(texts, thresh=0.9):
    """Average-linkage clustering on cosine distance of content-word TF-IDF; ≈ one cluster per prompt."""
    if len(texts) < 2:
        return np.ones(len(texts), dtype=int)
    X = TfidfVectorizer(stop_words='english', sublinear_tf=True).fit_transform(texts)
    D = np.clip(1 - (X @ X.T).toarray(), 0, None)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), method='average'), thresh, criterion='distance')


def assign(logp, groups):
    """Within each group give every model at most ceil(n/K) passages, maximising total log-prob."""
    pred = logp.argmax(1)
    K = logp.shape[1]
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        cap = int(np.ceil(len(idx) / K))
        rows, cols = linear_sum_assignment(-np.repeat(logp[idx], cap, axis=1))  # column c -> model c // cap
        pred[idx[rows]] = cols // cap
    return pred


def sinkhorn(P, groups, iters=50, power=1.0):
    """Soft assignment: rows sum to 1, each model's column mass in a group is capped at its capacity.
    Unlike Hungarian, a model may get (almost) nothing when it is probably absent from the group."""
    pred = P.argmax(1)
    K = P.shape[1]
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        cap = max(1, int(np.ceil(len(idx) / K)))
        A = P[idx] ** power
        for _ in range(iters):
            A = A / np.maximum(A.sum(0) / cap, 1)[None]
            A = A / A.sum(1, keepdims=True)
        pred[idx] = A.argmax(1)
    return pred
