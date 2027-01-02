# layouts.py <model>: the scores of the same words through three stores of the same weights (the .f32 files of logits_reference_probe):
# A, A2 = the file's own packing, twice; B = two bits a weight, four rows interleaved. How far apart are they, and where does the first choice change?
import json, sys
import numpy as np

m = sys.argv[1]
def read(arm):
    k = json.load(open(f"{m}-{arm}.json"))
    return np.fromfile(f"{m}-{arm}.f32", dtype=np.float32).reshape(k["positions"], k["vocab"]).astype(np.float64)

a = read("A")
print(f"== {m}: {a.shape[0]} places, spread of a place's scores {a.std(axis=1).mean():.3f}")
order = np.sort(a, axis=1)
gap = order[:, -1] - order[:, -2]
for arm in ("A2", "B"):
    b = read(arm)
    far = np.abs(a - b)
    changed = np.nonzero(a.argmax(1) != b.argmax(1))[0]
    print(f"== {m} {arm}: same bits {np.array_equal(a, b)}; furthest {far.max():.4f}, root mean square {np.sqrt((far ** 2).mean()):.5f}, "
          f"median of a place's furthest {np.median(far.max(1)):.4f}; first choice changed at {len(changed)} of {len(a)}: "
          + ", ".join(f"{i} (gap {gap[i]:.4f})" for i in changed[:12]))
    json.dump([[int(t) for t in np.argsort(-b[i])[:20]] + [round(float(v), 4) for v in np.sort(b[i])[::-1][:20]] for i in range(len(b))],
              open(f"{m}-{arm}-top.json", "w"))
json.dump([[int(t) for t in np.argsort(-a[i])[:20]] + [round(float(v), 4) for v in np.sort(a[i])[::-1][:20]] for i in range(len(a))], open(f"{m}-A-top.json", "w"))
