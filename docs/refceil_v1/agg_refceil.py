#!/usr/bin/env python3
import csv, glob, json, os
from collections import defaultdict

res = defaultdict(lambda: defaultdict(lambda: [0.0]*6 + [0]))
for fn in glob.glob(os.path.expanduser("~/megumi_refceil_v1/out/*_test_*.csv")):
    exp = os.path.basename(fn).split("_")[0]
    with open(fn) as f:
        for row in csv.DictReader(f):
            c = int(row["cfg"])
            a = res[exp][c]
            a[0] += float(row["net_u"])
            a[1] += float(row["init_ok"])
            a[2] += float(row["final_ok"])
            a[3] += float(row["net_salvage"])
            a[4] += float(row["budget_used"])
            a[5] += float(row["aux"])
            a[6] += 1

out = {}
for exp, cmap in sorted(res.items()):
    out[exp] = {str(c): [round(v[i]/v[6], 5) for i in range(6)] + [v[6]] for c, v in sorted(cmap.items())}
print(json.dumps(out))
