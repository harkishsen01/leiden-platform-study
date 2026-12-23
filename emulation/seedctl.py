import json, numpy as np, scanpy as sc
from sklearn.metrics import adjusted_rand_score
import importlib.util
spec = importlib.util.spec_from_file_location("sw", "sweep.py")
src = open("sweep.py").read().split("out = {")[0]   # reuse helpers only
exec(src)
sc.settings.n_jobs = 1
adata = sc.datasets.pbmc3k()
sc.pp.filter_cells(adata, min_genes=200); sc.pp.filter_genes(adata, min_cells=3)
sc.pp.normalize_total(adata, target_sum=1e4); sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True)
sc.pp.scale(adata, max_value=10); sc.pp.pca(adata, n_comps=50, random_state=0)
sc.pp.neighbors(adata, n_neighbors=15, random_state=0)
res = []
for r in (0.5, 1.0, 2.0):
    for s in range(30):
        a = leiden(adata, s, r, False); b = leiden(adata, s + 1000, r, False)
        res.append(dict(res=r, seed=s, moved=moved(a, b), ari=float(adjusted_rand_score(a, b))))
json.dump(res, open("seed_control.json", "w"), indent=1)
for r in (0.5, 1.0, 2.0):
    x = [q for q in res if q["res"] == r]; mv = np.array([q["moved"] for q in x]); ari = np.array([q["ari"] for q in x])
    print(r, "moved median", np.median(mv), f"({np.median(mv)/27:.1f}%)", "range", mv.min(), mv.max(), "ARI median", round(float(np.median(ari)), 3), "min", round(float(ari.min()), 3))
