"""Unsupervised learning on embeddings: PCA, k-means clusters and nearest neighbours."""
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

SEED = 0


def fit_reducer(vectors, n_components=256):
    """L2-normalise, reduce with PCA, normalise again so distance == cosine distance."""
    n_components = min(n_components, *vectors.shape)
    return make_pipeline(Normalizer(), PCA(n_components, random_state=SEED), Normalizer()).fit(vectors)


def fit_kmeans(vectors, k=None):
    """Cluster into `k` groups; without `k`, try powers of two and keep the best silhouette."""
    def fit(k):
        return MiniBatchKMeans(k, n_init=5, batch_size=4096, random_state=SEED).fit(vectors)

    if k:
        return fit(k)
    candidates = [2 ** e for e in range(1, 11) if 2 ** e <= len(vectors) // 2]
    if not candidates:
        raise SystemExit("Need at least 4 images to choose a cluster count; pass --clusters")
    best_score, best = -2, None
    for k in candidates:
        model = fit(k)
        score = silhouette_score(vectors, model.labels_, random_state=SEED,
                                 sample_size=min(5000, len(vectors)))
        print(f"  k={k}: silhouette {score:.3f}")
        if score > best_score:
            best_score, best = score, model
    return best


def nearest(index, queries, top_k=100):
    """Row numbers of the `top_k` most similar index vectors per query, best first."""
    model = NearestNeighbors(n_neighbors=min(top_k, len(index)), algorithm="brute").fit(index)
    return model.kneighbors(queries, return_distance=False)
