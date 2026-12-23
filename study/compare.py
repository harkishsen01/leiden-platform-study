"""Compare the labels from every platform with a reference platform.

Usage: python study/compare.py RESULTS_DIR [--reference ubuntu-latest] [--out summary]
Writes SUMMARY.md, summary.csv and summary.json to --out.
"""
import argparse, csv, glob, json, os
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score


def moved(a, b):
    """Cells assigned differently after the best one-to-one matching of clusters."""
    ka, kb = np.unique(a), np.unique(b)
    m = np.zeros((len(ka), len(kb)), int)
    np.add.at(m, (np.searchsorted(ka, a), np.searchsorted(kb, b)), 1)
    r, c = linear_sum_assignment(-m)
    return int(len(a) - m[r, c].sum())


def load(path):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    return meta, {k: z[k] for k in z.files if k != "meta"}


def compare(ref, other, keys):
    rows = {}
    for k in keys:
        ds, variant, rng, res, seed = k.split("|")
        a, b = ref[k], other[k]
        r = rows.setdefault((ds, variant, rng), {"runs": 0, "identical": 0, "moved": [], "ari": [], "n": len(a)})
        r["runs"] += 1
        r["identical"] += int(np.array_equal(a, b))
        r["moved"].append(moved(a, b))
        r["ari"].append(adjusted_rand_score(a, b))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("--reference", default="ubuntu-latest")
    p.add_argument("--out", default="summary")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = {}
    for f in sorted(glob.glob(os.path.join(a.results, "**", "results-*.npz"), recursive=True)):
        meta, labels = load(f)
        runs[meta["tag"]] = (meta, labels)
    if a.reference not in runs:
        raise SystemExit(f"reference {a.reference} not found; have {sorted(runs)}")
    ref_meta, ref = runs[a.reference]

    table, md = [], []
    md.append("# Leiden labels across platforms\n")
    md.append(f"Reference: `{a.reference}`. Cells moved = cells assigned differently after one-to-one matching of clusters.\n")
    md.append("## Platforms\n")
    md.append("| Tag | System | Machine | Python | C long | tomaxint(0) | Seconds |")
    md.append("| --- | --- | --- | --- | --- | --- | --- |")
    for tag, (m, _) in sorted(runs.items()):
        md.append(f"| {tag} | {m['system']} {m['release']} | {m['machine']} | {m['python']} | "
                  f"{m['c_long_bits']} | {m['tomaxint_seed0']} | {m['seconds']} |")

    md.append("\n## Graphs identical to the reference\n")
    md.append("| Tag | Dataset | Shared graph | PCA | Native graph | Native, rounded |")
    md.append("| --- | --- | --- | --- | --- | --- |")
    for tag, (m, _) in sorted(runs.items()):
        for ds, info in m["datasets"].items():
            r = ref_meta["datasets"].get(ds, {})
            def same(key):
                if key not in info or key not in r:
                    return "n/a"
                return "yes" if info[key] == r[key] else "no"
            md.append(f"| {tag} | {ds} | {same('shared_sha256')} | {same('pca_sha256')} | "
                      f"{same('native_sha256')} | {same('native_r4_sha256')} |")

    fixed_ref = f"{a.reference}-fixed"
    pairs = [(tag, a.reference) for tag in sorted(runs)
             if tag not in (a.reference, "emulated-windows") and not tag.endswith("-fixed")]
    if "emulated-windows" in runs and "windows-latest" in runs:
        pairs.append(("emulated-windows", "windows-latest"))
    if fixed_ref in runs:
        # the fix should leave Linux unchanged and bring every other platform onto it
        pairs.append((fixed_ref, a.reference))
        pairs += [(tag, fixed_ref) for tag in sorted(runs) if tag.endswith("-fixed") and tag != fixed_ref]
    for other, reference in pairs:
        o_labels, r_labels = runs[other][1], runs[reference][1]
        keys = sorted(set(o_labels) & set(r_labels))
        rows = compare(r_labels, o_labels, keys)
        md.append(f"\n## {other} against {reference}\n")
        md.append("| Dataset | Graph | Random source | Runs | Identical | Cells moved, median (max) % | ARI, median (min) |")
        md.append("| --- | --- | --- | --- | --- | --- | --- |")
        for (ds, variant, rng), r in sorted(rows.items()):
            mv = np.array(r["moved"]) / r["n"] * 100
            ari = np.array(r["ari"])
            md.append(f"| {ds} | {variant} | {rng} | {r['runs']} | {r['identical']} | "
                      f"{np.median(mv):.1f} ({mv.max():.1f}) | {np.median(ari):.3f} ({ari.min():.3f}) |")
            table.append(dict(platform=other, reference=reference, dataset=ds, graph=variant, rng=rng,
                              runs=r["runs"], identical=r["identical"], cells=r["n"],
                              moved_median_pct=round(float(np.median(mv)), 2), moved_max_pct=round(float(mv.max()), 2),
                              ari_median=round(float(np.median(ari)), 4), ari_min=round(float(ari.min()), 4)))

    open(os.path.join(a.out, "SUMMARY.md"), "w").write("\n".join(md) + "\n")
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]) if table else ["platform"])
        w.writeheader(); w.writerows(table)
    json.dump({"platforms": {t: m for t, (m, _) in runs.items()}, "comparisons": table},
              open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
