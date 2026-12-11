import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DIM = 48
OUT_EMB = Path("data/processed/narr_emb.npy")
OUT_PCA = Path("data/processed/narr_pca.npz")


def main():
    df = pd.read_parquet("data/processed/features.parquet")
    texts = df["narrative"].fillna("").tolist()
    has_narr = df["narrative"].notna().to_numpy()

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    print("embedding", len(texts), "texts ...")
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    emb = emb.astype(np.float32)
    print("embedded shape:", emb.shape)

    X = emb[has_narr]
    mean = X.mean(axis=0)
    Xc = X - mean
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comps = Vt[:DIM].T
    proj = Xc @ comps
    print(f"PCA {DIM} dims, explained var: {float((S[:DIM] ** 2).sum() / (S ** 2).sum()):.3f}")

    out = np.zeros((len(df), DIM), dtype=np.float32)
    out[has_narr] = proj.astype(np.float32)
    np.save(OUT_EMB, out)
    np.savez(OUT_PCA, mean=mean, comps=comps)
    print(f"saved -> {OUT_EMB}, {OUT_PCA}")
    print(f"rows with narrative: {has_narr.sum()}, zero-filled: {(~has_narr).sum()}")


if __name__ == "__main__":
    main()
