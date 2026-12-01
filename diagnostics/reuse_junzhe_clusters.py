"""Reuse Junzhe Sun's k-means tract clusters (individual assignment) for Member 4.
Spec from his write-up: inputs poverty rate, % Black non-Hispanic, % Hispanic; fill the one missing
poverty rate with the median; no transform; standardize; K = 3; 10 starts; seeds 42 and 408 identical.
Run: python reuse_junzhe_clusters.py <tract_summary.csv> <requests_merged.csv>
"""
import sys, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
t = pd.read_csv(sys.argv[1], dtype={'GEOID': str})
X = t[['poverty_rate', 'pct_black_nonhispanic', 'pct_hispanic']].copy()
print('missing:', X.isna().sum().to_dict())
X = X.fillna(X.median())
Z = StandardScaler().fit_transform(X)
inertia = [round(KMeans(k, n_init=10, random_state=42).fit(Z).inertia_, 1) for k in range(2, 6)]
a = KMeans(3, n_init=10, random_state=42).fit(Z); b = KMeans(3, n_init=10, random_state=408).fit(Z)
print('inertia K=2..5', inertia, '| ARI 42 vs 408', adjusted_rand_score(a.labels_, b.labels_))
t['k'] = a.labels_
prof = t.assign(pov=X.poverty_rate * 100, blk=t.pct_black_nonhispanic * 100, his=t.pct_hispanic * 100).groupby('k').agg(
    tracts=('GEOID', 'size'), poverty=('pov', 'mean'), black=('blk', 'mean'), hispanic=('his', 'mean')).round(1)
print(prof)
# name clusters the way Junzhe did
name = {}
for k, row in prof.iterrows():
    name[k] = 'C. Hispanic enclave' if row.hispanic > 30 else ('A. Majority-Black, higher poverty' if row.black > 50 else 'B. Lower poverty, mostly non-Black')
t['cluster'] = t.k.map(name)
t[['GEOID', 'cluster']].to_csv('tables/junzhe_tract_clusters.csv', index=False)
# Member 4 use: BGE and pothole waits by cluster (request level)
r = pd.read_csv(sys.argv[2], usecols=['request_group', 'wait_days', 'overdue', 'GEOID'], dtype={'GEOID': str}).merge(t[['GEOID', 'cluster']], on='GEOID')
r['over30'] = r.wait_days > 30
out = r.groupby(['cluster', 'request_group']).agg(requests=('wait_days', 'size'), median_days=('wait_days', 'median'),
      share_over_30d=('over30', 'mean'), overdue=('overdue', 'mean')).round(4)
mix = r.groupby('cluster').request_group.value_counts(normalize=True).unstack().round(3)
out.to_csv('tables/wait_by_junzhe_cluster.csv'); mix.to_csv('tables/request_mix_by_junzhe_cluster.csv')
print(out); print(mix)
