import csv, json, sys, time, urllib.request
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "claims_test.csv")))
res, wrong, errors = [], [], []
t0 = time.time()
for i, r in enumerate(rows, 1):
    req = urllib.request.Request("http://localhost:8001/api/verify-claim",
        data=json.dumps({"claim": r["claim"]}).encode(), headers={"Content-Type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(req, timeout=180))
    except Exception as ex:
        errors.append((r["claim"], str(ex))); continue
    pred = "NOT_ENOUGH_INFO" if d["conflicting_evidence"] else d["verdict"]
    res.append((r, pred))
    if pred != r["label"]:
        wrong.append((r["claim"], r["label"], pred, r["type"], d["uncertainty"]))
    print(f"[{i}/{len(rows)}] {pred:16} (true: {r['label']})", flush=True)

n = len(res)
print()
f1s = []
for L in ["SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO"]:
    tp = sum(p == L and r["label"] == L for r, p in res)
    fp = sum(p == L and r["label"] != L for r, p in res)
    fn = sum(p != L and r["label"] == L for r, p in res)
    pr = tp / (tp + fp) if tp + fp else 0
    rc = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0
    f1s.append(f1)
    print(f"{L:16} precision={pr:.2f} recall={rc:.2f} f1={f1:.2f}")
acc = sum(p == r["label"] for r, p in res) / n
abst = sum(p == "NOT_ENOUGH_INFO" for _, p in res) / n
print(f"N={n} accuracy={acc:.2f} macro-F1={sum(f1s)/3:.2f} abstain-rate={abst:.2f} time={time.time()-t0:.0f}s")
by = defaultdict(lambda: [0, 0])
for r, p in res:
    by[r["domain"]][1] += 1
    by[r["domain"]][0] += (p == r["label"])
for k, (a, b) in sorted(by.items()):
    print(f"  {k}: {a}/{b}")
print("WRONG (claim, true, predicted, type, uncertainty):")
for w in wrong:
    print(" ", w)
if errors:
    print("ERRORS:", errors)
