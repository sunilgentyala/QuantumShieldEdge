"""Aggregate the gap suites (baselines, adaptive, datasets) into results/tables/gap_summary.json and print tables."""
from __future__ import annotations
import collections, json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
AGGS = ["fedavg", "krum", "median", "trimmed_mean", "rfa", "cclip", "dnc", "fltrust", "mlp", "vqad"]


def load(suite):
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in sorted((ROOT / "results" / "raw" / suite).glob("*.json")):
        d = json.loads(p.read_text()); c = d["cfg"]; L = d["log"]
        tp, fn, fp, tn = (sum(L[k]) for k in ("tp", "fn", "fp", "tn"))
        acc = L["acc"]
        out[(c["dataset"], c["aggregator"], c["attack"])]["runs"].append(dict(
            acc=d["final_acc"] * 100, recall=tp / (tp + fn) if tp + fn else None,
            fpr=fp / (fp + tn) if fp + tn else None, slope=(acc[-1] - acc[-3]) * 100, seed=c["seed"]))
    return out


def ci(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def main():
    summary = {}
    for suite in ("gap_baselines", "gap_adaptive", "gap_datasets"):
        if not (ROOT / "results" / "raw" / suite).exists():
            continue
        S = load(suite)
        rows = {}
        for (ds, agg, atk), v in S.items():
            a = [r["acc"] for r in v["runs"]]
            rec = [r["recall"] for r in v["runs"] if r["recall"] is not None]
            rows[f"{ds}|{agg}|{atk}"] = dict(n=len(a), mean=float(np.mean(a)), min=min(a), max=max(a), ci95=ci(a),
                                              recall=float(np.mean(rec)) if rec else None,
                                              recall_runs=rec, slope=[r["slope"] for r in v["runs"]])
        summary[suite] = rows
        print(f"\n== {suite}")
        keys = sorted({(k.split('|')[0], k.split('|')[2]) for k in rows})
        for ds, atk in keys:
            print(f"-- {ds} / {atk}")
            for agg in AGGS:
                r = rows.get(f"{ds}|{agg}|{atk}")
                if r:
                    print(f"   {agg:13s} {r['mean']:5.1f}  [{r['min']:.1f}-{r['max']:.1f}] n={r['n']}"
                          + (f" recall={r['recall']:.2f}" if r["recall"] is not None else ""))
    (ROOT / "results" / "tables").mkdir(exist_ok=True)
    (ROOT / "results" / "tables" / "gap_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
