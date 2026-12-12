"""Landmark retrieval: CNN embeddings -> PCA -> k-means clusters + nearest neighbours."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import embed_folder
from unsupervised import fit_kmeans, fit_reducer, nearest


def parse_args():
    p = argparse.ArgumentParser(prog="python src", description=__doc__)
    p.add_argument("index", help="folder of database images to search in")
    p.add_argument("query", help="folder of query images")
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--test-csv", help="Kaggle test.csv; gives every id in it a submission row")
    p.add_argument("--backbone", default="resnet50", help="any torchvision classification CNN")
    p.add_argument("--pca", type=int, default=256, help="embedding size after PCA")
    p.add_argument("--clusters", type=int, help="number of clusters (default: best silhouette)")
    p.add_argument("--top-k", type=int, default=100, help="images returned per query")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reuse", action="store_true",
                   help="load embeddings saved in --out by an earlier run instead of recomputing")
    return p.parse_args()


def get_embeddings(name, folder, args):
    cache = args.out / f"{name}_embeddings.npz"
    if args.reuse and cache.exists():
        saved = np.load(cache)
        if saved["backbone"] != args.backbone:
            raise SystemExit(f"{cache} was made with {saved['backbone']}, not {args.backbone}")
        print(f"Loading {cache}")
        return saved["ids"], saved["vectors"]
    print(f"Embedding {folder} with {args.backbone}")
    ids, vectors = embed_folder(folder, args.backbone, args.batch_size, args.workers)
    np.savez(cache, ids=ids, vectors=vectors, backbone=args.backbone)
    return ids, vectors


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. CNN embeddings
    index_ids, index = get_embeddings("index", args.index, args)
    query_ids, query = get_embeddings("query", args.query, args)

    # 2. Unsupervised learning, fitted on the index images only
    reducer = fit_reducer(index, args.pca)
    index, query = reducer.transform(index), reducer.transform(query)

    print("Clustering")
    kmeans = fit_kmeans(index, args.clusters)
    pd.concat([
        pd.DataFrame({"id": index_ids, "split": "index", "cluster": kmeans.labels_}),
        pd.DataFrame({"id": query_ids, "split": "query", "cluster": kmeans.predict(query)}),
    ]).to_csv(args.out / "clusters.csv", index=False)

    # 3. Retrieval, in Kaggle submission format
    print("Searching")
    matches = nearest(index, query, args.top_k)
    submission = pd.Series([" ".join(index_ids[row]) for row in matches], index=query_ids)
    if args.test_csv:
        wanted = pd.read_csv(args.test_csv, dtype=str)["id"]
        submission = submission.reindex(wanted, fill_value="")
    submission.rename_axis("id").rename("images").to_csv(args.out / "submission.csv")
    print(f"Wrote clusters.csv and submission.csv to {args.out}/")


if __name__ == "__main__":
    main()
