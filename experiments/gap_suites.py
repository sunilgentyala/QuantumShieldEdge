"""Suites that close the four gaps raised by a journal editor: more datasets, a converged model, recent Byzantine-robust
baselines, and a detector-aware adversary. Usage: python experiments/gap_suites.py <suite> [workers] [rounds] [w]
All runs use the dense pipeline (the aggregation question is independent of the QKD transport, which section 7 isolates).
Suites: baselines | datasets | adaptive. Results go to results/raw/gap_<suite>/ (resumable)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner import ROOT, run_all  # noqa: E402

CONV = json.loads((ROOT / "results" / "converged_cfg.json").read_text()) if (ROOT / "results" / "converged_cfg.json").exists() \
    else dict(widths=[32, 64, 128], lr=0.1, local_steps=10, rounds=100)
DET = {k: str(ROOT / "results" / "detectors" / f"{k}.npz") for k in ("vqad", "mlp", "linear")}
ROBUST = ["fedavg", "krum", "median", "trimmed_mean", "rfa", "cclip", "dnc", "fltrust", "mlp", "vqad"]


def cfg(seed, atk, agg, dataset="cifar10", **kw):
    c = dict(CONV, seed=seed, attack=atk, aggregator=agg, dataset=dataset, pipeline="dense", eval_every=10)
    c["widths"] = tuple(c["widths"])
    if agg in DET:
        c["detector_path"] = DET[agg]
    c.update(kw)
    return c


def suite_baselines():  # recent baselines on the converged model, CIFAR-10
    return [(f"{agg}_{atk}_s{s}", cfg(s, atk, agg)) for s in range(2) for atk in ("none", "sign_flip", "min_max", "alie_local")
            for agg in ROBUST]


def suite_datasets():  # Fashion-MNIST and SVHN, the same aggregators
    return [(f"{ds}_{agg}_{atk}_s{s}", cfg(s, atk, agg, ds)) for ds in ("fmnist", "svhn") for s in range(2)
            for atk in ("none", "sign_flip", "min_max") for agg in ("fedavg", "median", "fltrust", "mlp", "vqad")]


def suite_adaptive():  # detector-aware adversary (white-box on the VQAD, transfer to the MLP) vs every defence
    return [(f"{agg}_det_aware_s{s}", cfg(s, "det_aware", agg)) for s in range(2) for agg in ROBUST]


SUITES = {"baselines": suite_baselines, "datasets": suite_datasets, "adaptive": suite_adaptive}

if __name__ == "__main__":
    name = sys.argv[1]
    run_all(SUITES[name](), f"gap_{name}", int(sys.argv[2]) if len(sys.argv) > 2 else 4)
