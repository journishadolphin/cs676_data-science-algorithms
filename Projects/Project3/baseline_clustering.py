"""
Project 3 — initial work: baseline alert clustering.

Loads a Loghub sample (BGL or HDFS), masks the variable parts of each message
(numbers, hex ids, block ids, IPs), turns messages into TF-IDF vectors, and runs
K-means over a range of k. For each k it records inertia (elbow) and silhouette,
and — because Loghub ships the true log template for every line — checks how
well the clusters line up with those templates (purity, adjusted Rand index).
The templates are used for scoring only, never for fitting.

    python baseline_clustering.py                 # BGL sample
    python baseline_clustering.py --dataset HDFS
    python baseline_clustering.py --k 40          # also print the clusters for one k
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score

HERE = Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"

MASKS = [
    (re.compile(r"blk_-?\d+"), " BLK "),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), " IP "),
    (re.compile(r"0x[0-9a-fA-F]+"), " HEX "),
    (re.compile(r"\b[0-9a-fA-F]{8,}\b"), " HEX "),
    (re.compile(r"\d+"), " NUM "),
]


def mask(msg: str) -> str:
    """Replace the parts of a message that change between occurrences of the same problem."""
    for pattern, token in MASKS:
        msg = pattern.sub(token, msg)
    return re.sub(r"\s+", " ", msg).strip().lower()


def purity(true_ids, labels):
    correct = 0
    for j in np.unique(labels):
        correct += pd.Series(true_ids[labels == j]).value_counts().iloc[0]
    return correct / len(true_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["BGL", "HDFS"], default="BGL")
    ap.add_argument("--k-min", type=int, default=5)
    ap.add_argument("--k-max", type=int, default=150)
    ap.add_argument("--k-step", type=int, default=5)
    ap.add_argument("--k", type=int, default=None, help="show the clusters for this k")
    ap.add_argument("--seed", type=int, default=676)
    args = ap.parse_args()

    df = pd.read_csv(DATA / f"{args.dataset}_2k.log_structured.csv")
    df["masked"] = df["Content"].astype(str).map(mask)
    true_ids = df["EventId"].to_numpy()

    vec = TfidfVectorizer(token_pattern=r"[a-z_]{2,}", min_df=1)
    X = vec.fit_transform(df["masked"])

    print(f"{args.dataset}: {len(df)} log lines, {df['masked'].nunique()} unique after masking, "
          f"{len(np.unique(true_ids))} true templates, {X.shape[1]} TF-IDF features\n")
    print(f"{'k':>5}{'inertia':>12}{'silhouette':>13}{'purity':>10}{'ARI':>8}")

    rows = []
    for k in range(args.k_min, args.k_max + 1, args.k_step):
        km = KMeans(n_clusters=k, n_init=10, random_state=args.seed).fit(X)
        sil = silhouette_score(X, km.labels_, metric="cosine")
        row = dict(k=k, inertia=km.inertia_, silhouette=sil,
                   purity=purity(true_ids, km.labels_),
                   ari=adjusted_rand_score(true_ids, km.labels_))
        rows.append(row)
        print(f"{k:>5}{row['inertia']:>12.2f}{sil:>13.4f}{row['purity']:>10.4f}{row['ari']:>8.4f}")

    RESULTS.mkdir(exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / f"{args.dataset}_k_sweep.csv", index=False)
    best = out.loc[out["silhouette"].idxmax()]
    print(f"\nbest silhouette at k = {int(best.k)} "
          f"(purity {best.purity:.4f}, ARI {best.ari:.4f}) -> results/{args.dataset}_k_sweep.csv")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
        a1.plot(out.k, out.inertia, marker="o"); a1.set_title("Elbow: inertia vs k"); a1.set_xlabel("k")
        a2.plot(out.k, out.silhouette, marker="o", label="silhouette")
        a2.plot(out.k, out.purity, marker="s", label="purity vs templates")
        a2.set_title("Cluster quality vs k"); a2.set_xlabel("k"); a2.legend()
        fig.tight_layout(); fig.savefig(RESULTS / f"{args.dataset}_k_sweep.png", dpi=120)
        print(f"plot -> results/{args.dataset}_k_sweep.png")
    except ImportError:
        pass

    if args.k:
        km = KMeans(n_clusters=args.k, n_init=10, random_state=args.seed).fit(X)
        df["cluster"] = km.labels_
        print(f"\nclusters at k = {args.k}, largest first:")
        for c, grp in sorted(df.groupby("cluster"), key=lambda g: -len(g[1])):
            levels = ",".join(grp["Level"].value_counts().index[:2]) if "Level" in grp else ""
            print(f"  [{c:>3}] {len(grp):>4} lines  {levels:<12} e.g. {grp['Content'].iloc[0][:80]}")


if __name__ == "__main__":
    main()
