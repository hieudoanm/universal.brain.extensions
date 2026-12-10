"""Embedding analysis: PCA / distance helpers on saved .npy artefacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _load_matrix(path: str) -> tuple[np.ndarray, str]:
    """Load an embedding artefact → 2-D (samples, features).

    Accepts pooled (windows, dim) or token (windows, tokens, dim) arrays;
    token arrays are mean-pooled over the token axis — a plain downstream
    operation, not a pretrained head.
    """
    arr = np.load(path)
    if arr.ndim == 3:
        arr = arr.mean(axis=1)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D or 3-D embedding array, got {arr.shape}")
    return np.asarray(arr, dtype=np.float64), Path(path).name


def list_embeddings(project_root: str) -> list[dict[str, Any]]:
    """Find embedding artefacts under a project's recordings tree."""
    root = Path(project_root)
    out = []
    # Embeddings live under <recording>/embeddings/<run_id>/ since §8 —
    # match any *.npy whose path contains an "embeddings" component.
    npys = [
        p
        for p in sorted(root.rglob("*.npy"))
        if "embeddings" in p.relative_to(root).parts[:-1]
    ]
    for npy in npys:
        if npy.name.endswith("_tokens.npy"):
            continue  # list pooled vectors; tokens implied by sibling file
        try:
            shape = np.load(npy, mmap_mode="r").shape
        except Exception:  # noqa: BLE001, S112 — skip unreadable artefacts
            continue
        tokens = npy.with_name(npy.name.replace("_mean.npy", "_tokens.npy"))
        meta = npy.with_name(npy.name.replace("_mean.npy", "_meta.json"))
        out.append(
            {
                "path": str(npy),
                "name": npy.name,
                "shape": list(shape),
                "size_bytes": npy.stat().st_size,
                "tokens_path": str(tokens) if tokens.exists() else None,
                "meta_path": str(meta) if meta.exists() else None,
            }
        )
    return out


def pca(path: str, n_components: int = 3) -> dict[str, Any]:
    """PCA of an embedding file. Returns coords + explained variance."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    X, name = _load_matrix(path)
    n_components = min(n_components, X.shape[0], X.shape[1])
    Xs = StandardScaler().fit_transform(X)
    p = PCA(n_components=n_components)
    coords = p.fit_transform(Xs)
    return {
        "source": name,
        "input_shape": list(X.shape),
        "n_components": n_components,
        "coords": coords.tolist(),
        "explained_variance_ratio": p.explained_variance_ratio_.tolist(),
        "cum_explained_variance": float(p.explained_variance_ratio_.sum()),
    }


def umap(
    path: str,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 0,
) -> dict[str, Any]:
    """UMAP embedding of a saved embedding artefact."""
    import umap as umap_lib
    from sklearn.preprocessing import StandardScaler

    X, name = _load_matrix(path)
    n_components = min(n_components, X.shape[0], X.shape[1])
    Xs = StandardScaler().fit_transform(X)
    reducer = umap_lib.UMAP(
        n_components=n_components,
        n_neighbors=min(n_neighbors, max(2, X.shape[0] - 1)),
        min_dist=min_dist,
        random_state=random_state,
    )
    coords = reducer.fit_transform(Xs)
    return {
        "source": name,
        "input_shape": list(X.shape),
        "n_components": n_components,
        "coords": coords.tolist(),
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
    }


def cluster(
    path: str,
    n_clusters: int = 4,
    random_state: int = 0,
    metric: str = "euclidean",
) -> dict[str, Any]:
    """KMeans clustering of embedding rows. Returns labels + diagnostics."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    X, name = _load_matrix(path)
    n_clusters = min(n_clusters, max(1, X.shape[0] - 1))
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(Xs)
    result: dict[str, Any] = {
        "source": name,
        "input_shape": list(X.shape),
        "n_clusters": n_clusters,
        "labels": labels.tolist(),
        "inertia": float(km.inertia_),
        "cluster_sizes": {str(k): int((labels == k).sum()) for k in range(n_clusters)},
    }
    if n_clusters > 1 and X.shape[0] > n_clusters:
        try:
            result["silhouette"] = float(silhouette_score(Xs, labels, metric=metric))
        except ValueError:
            pass  # degenerate clusterings can't be scored
    return result


def tsne(
    path: str,
    n_components: int = 2,
    perplexity: float = 30.0,
    random_state: int = 0,
) -> dict[str, Any]:
    """t-SNE embedding of a saved embedding artefact (Barnes-Hut)."""
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    X, name = _load_matrix(path)
    n_components = min(n_components, X.shape[0], X.shape[1])
    Xs = StandardScaler().fit_transform(X)
    ts = TSNE(
        n_components=n_components,
        perplexity=min(perplexity, max(5.0, X.shape[0] / 3.0)),
        random_state=random_state,
        init="pca",
    )
    coords = ts.fit_transform(Xs)
    return {
        "source": name,
        "input_shape": list(X.shape),
        "n_components": n_components,
        "coords": coords.tolist(),
        "perplexity": perplexity,
    }
