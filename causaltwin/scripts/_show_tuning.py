"""Print the tuning sweep summary with precision/recall, for inspection."""
import json

d = json.load(open("causaltwin/results/causrca_tuning.json"))
PAPER = {"hydraulics": 0.40, "coolant": 0.29, "probe": 0.37}
for sub, b in d["subsystems"].items():
    for rn, rb in b["regimes"].items():
        u = rb["untuned_default"]
        best = rb["best_directed_f1"]
        print(f"{sub:12s} {rn}")
        for tag, m in (("untuned", u), ("tuned  ", best)):
            if not m:
                continue
            print(f"   {tag} dirF1={m['directed_f1']:.4f} adjF1={m['adjacency_f1']:.4f} "
                  f"P={m['directed_precision']:.3f} R={m['directed_recall']:.3f} "
                  f"shd={m['shd']:3d} nlearn={m['n_learned']:3d} "
                  f"alpha={m['alpha']} thr={m['threshold']} {m['indep_test']}")
        print(f"   paper PC adjacency F1 = {PAPER[sub]}")
        print()

print("=" * 70)
print("Is the tuned point robust?  Show the top 5 for dig_twin-only.")
for sub, b in d["subsystems"].items():
    rows = b["regimes"]["ii_fault_injected_only"]["all_points"]
    rows = sorted(rows, key=lambda r: -r["directed_f1"])[:5]
    print(f"\n{sub}:")
    for r in rows:
        print(f"   dirF1={r['directed_f1']:.4f} adjF1={r['adjacency_f1']:.4f} "
              f"P={r['directed_precision']:.3f} R={r['directed_recall']:.3f} "
              f"alpha={r['alpha']} thr={r['threshold']} {r['indep_test']}")
