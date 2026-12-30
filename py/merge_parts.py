"""Merge judge outputs scored in parts (short queue slots) into one file per model and task."""
import glob, os, re
import pandas as pd
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "judge")
groups = {}
for p in glob.glob(os.path.join(OUT, "parts", "*_part*of*.csv")):
    m = re.match(r"(.+)_part(\d+)of(\d+)\.csv$", os.path.basename(p))
    groups.setdefault((m.group(1), int(m.group(3))), []).append(p)
for (name, k), files in sorted(groups.items()):
    if len(files) < k:
        print(f"{name}: {len(files)} of {k} parts present, not merged yet"); continue
    d = pd.concat([pd.read_csv(f) for f in sorted(files)], ignore_index=True)
    d.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    print(f"{name}: merged {k} parts, {len(d)} rows")
