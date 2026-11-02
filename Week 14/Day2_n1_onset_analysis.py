import numpy as np, pandas as pd, mne
from pathlib import Path
import matplotlib.pyplot as plt

RAW_DIR = r"C:\Users\Hp\.vscode\PROJECT 07\classifier_main_pipeline\data\physionet-sleep-data"
EPOCH, PERSIST = 30, 3  
STAGE = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
         "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4}

def read_hyp(path):
    ann = mne.read_annotations(path)
    seq = []
    for d, dur in zip(ann.description, ann.duration):
        seq += [STAGE.get(d, -1)] * int(round(dur / EPOCH))   # -1 = unknown/movement
    return np.array(seq)

def runs(a, val):
    out, c = [], 0
    for x in a:
        if x == val: c += 1
        elif c: out.append(c); c = 0
    if c: out.append(c)
    return out

rows, all_bouts = [], []
for f in sorted(Path(RAW_DIR).rglob("*Hypnogram.edf")):
    s = read_hyp(str(f)); sleep = s > 0
    onset = next((i for i in range(len(s) - PERSIST + 1) if sleep[i:i+PERSIST].all()), None)
    if onset is None: continue
    after = s[onset:]
    k = 0
    while k < len(after) and after[k] == 1: k += 1       # first N1 run at onset
    n2 = np.where(after == 2)[0]
    bouts = runs(after, 1); all_bouts += bouts
    rows.append(dict(rec=f.name[:7], onset_stage=int(after[0]), first_n1_epochs=k,
                     min_to_first_n2=n2[0] * EPOCH / 60 if len(n2) else np.nan))

df = pd.DataFrame(rows); df.to_csv("n1_onset_summary.csv", index=False)
b = np.array(all_bouts) * EPOCH
n1_onset = df[df.onset_stage == 1]
print(f"Recordings analysed: {len(df)}")
print(f"Onset stage N1: {(df.onset_stage == 1).mean():.0%}  N2: {(df.onset_stage == 2).mean():.0%}")
print(f"First N1 run at onset (N1-onset recs): median {n1_onset.first_n1_epochs.median()*EPOCH:.0f}s, "
      f">=60s in {(n1_onset.first_n1_epochs >= 2).mean():.0%}")
print(f"Minutes from onset to first N2: median {df.min_to_first_n2.median():.1f} "
      f"(IQR {df.min_to_first_n2.quantile(.25):.1f}-{df.min_to_first_n2.quantile(.75):.1f})")
print(f"All N1 bouts: n={len(b)}, median {np.median(b):.0f}s, >=60s {np.mean(b>=60):.0%}, >=90s {np.mean(b>=90):.0%}")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].hist(b, bins=range(30, 600, 30), color="#0072B2"); ax[0].set(title="N1 bout length", xlabel="seconds")
ax[1].hist(df.min_to_first_n2.dropna(), bins=30, color="#D55E00"); ax[1].set(title="Onset to first N2", xlabel="minutes")
plt.tight_layout(); plt.savefig("n1_onset_analysis.png", dpi=300)