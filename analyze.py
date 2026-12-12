import pandas as pd, numpy as np
from scipy.stats import wilcoxon

for dim in (5, 20):
    df = pd.read_csv(f"results/compare_dim{dim}.csv")
    df["lg"] = np.log10(df["gap"])
    M = df.groupby(["variant", "fid"])["lg"].mean().unstack()   # variants x 24 functions
    pairs = [("plus|correlated|intermediate",  "plus|individual|intermediate"),
             ("comma|correlated|intermediate", "comma|individual|intermediate"),
             ("comma|correlated|global",       "comma|individual|global"),
             ("plus|correlated|intermediate",  "comma|correlated|global")]
    for a, b in pairs:
        d = M.loc[a] - M.loc[b]                 # negative = a is better
        print(f"dim {dim}: {a} vs {b}: mean diff {d.mean():+.2f}, "
              f"a better on {(d < 0).sum()}/24 functions, Wilcoxon p={wilcoxon(d).pvalue:.3f}")