"""Paper B sweep: how much do Leiden labels change between the Linux and Windows
random streams of sc.tl.leiden(flavor="igraph")? Runs on Linux and emulates the
Windows stream (one 32-bit Mersenne Twister draw, shifted right by one bit)."""
import json, sys, time
import numpy as np, scanpy as sc, anndata as ad
import scanpy._utils.random as R
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

assert np.iinfo(np.dtype("long")).bits == 64
def state(w):
    r = w._rng
    return r if isinstance(r, np.random.RandomState) else r.state
# check the emulation against the Windows value reported in issue #4614
rs = np.random.RandomState(0)
assert (int(rs._bit_generator.random_raw()) >> 1) == 1178568022
ORIG = R._RNGIgraph.getrandbits
def win(self, k):
    return (int(state(self)._bit_generator.random_raw()) >> 1) & ((1 << k) - 1)

def leiden(adata, seed, res, windows):
    R._RNGIgraph.getrandbits = win if windows else ORIG
    try:
        sc.tl.leiden(adata, flavor="igraph", n_iterations=2, directed=False,
                     random_state=seed, resolution=res, key_added="l")
    finally:
        R._RNGIgraph.getrandbits = ORIG
    return adata.obs["l"].astype(int).to_numpy()

def moved(a, b):
    """Cells assigned differently after the best one-to-one matching of clusters."""
    ka, kb = np.unique(a), np.unique(b)
    m = np.zeros((len(ka), len(kb)), int)
    np.add.at(m, (np.searchsorted(ka, a), np.searchsorted(kb, b)), 1)
    r, c = linear_sum_assignment(-m)
    return int(len(a) - m[r, c].sum())

def compare(adata, seed, res):
    a = leiden(adata, seed, res, False); b = leiden(adata, seed, res, True)
    return dict(seed=seed, res=res, n=len(a), ka=len(set(a)), kb=len(set(b)),
                identical=bool(np.array_equal(a, b)), moved=moved(a, b),
                ari=float(adjusted_rand_score(a, b))), a, b

sc.settings.n_jobs = 1
out = {"pbmc": [], "syn": [], "markers": []}
t0 = time.time()
adata = sc.datasets.pbmc3k()
sc.pp.filter_cells(adata, min_genes=200); sc.pp.filter_genes(adata, min_cells=3)
sc.pp.normalize_total(adata, target_sum=1e4); sc.pp.log1p(adata)
raw = adata.copy()
sc.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True)
sc.pp.scale(adata, max_value=10); sc.pp.pca(adata, n_comps=50, random_state=0)
sc.pp.neighbors(adata, n_neighbors=15, random_state=0)
print("pbmc cells", adata.n_obs, flush=True)
for res in (0.5, 1.0, 2.0):
    for seed in range(30):
        r, a, b = compare(adata, seed, res); out["pbmc"].append(r)
        if res == 1.0 and seed < 10:
            tops = []
            for lab in (a, b):
                x = raw.copy(); x.obs["c"] = lab.astype(str)
                sc.tl.rank_genes_groups(x, "c", method="wilcoxon")
                names = x.uns["rank_genes_groups"]["names"]
                tops.append({g: set(names[g][:10]) for g in names.dtype.names})
            # match clusters by largest overlap, then compare top-10 marker sets
            ka, kb = np.unique(a), np.unique(b)
            m = np.zeros((len(ka), len(kb)), int)
            np.add.at(m, (np.searchsorted(ka, a), np.searchsorted(kb, b)), 1)
            ri, ci = linear_sum_assignment(-m)
            changed = sum(tops[0][str(ka[i])] != tops[1][str(kb[j])] for i, j in zip(ri, ci))
            out["markers"].append(dict(seed=seed, clusters=len(ka), matched=len(ri), changed=int(changed)))
    print("res", res, "done", round(time.time() - t0), flush=True)

for n in (1000, 5000, 20000):
    for seed in range(10):
        g = np.random.default_rng(100 + seed)
        centers = g.normal(scale=3, size=(8, 20))
        X = np.repeat(centers, n // 8, axis=0) + g.normal(size=(n // 8 * 8, 20))
        s = ad.AnnData(X.astype(np.float32))
        sc.pp.neighbors(s, n_neighbors=15, use_rep="X", random_state=0, transformer="sklearn")
        r, _, _ = compare(s, 0, 1.0); r["n_cells"] = n; r["data_seed"] = seed
        out["syn"].append(r)
    print("syn", n, "done", round(time.time() - t0), flush=True)
json.dump(out, open("sweep_results.json", "w"), indent=1)
