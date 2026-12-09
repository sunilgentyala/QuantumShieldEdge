"""Find a model/schedule that actually plateaus (gap: under-trained model). Dense pipeline, FedAvg, no attack.
Usage: python experiments/converge_probe.py [workers]. Writes results/raw/probe/."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner import run_all  # noqa: E402

if __name__ == "__main__":
    jobs = []
    for w in ((32, 64, 128), (64, 128, 256)):
        for lr in (0.05, 0.1):
            jobs.append((f"probe_w{w[0]}_lr{lr}", dict(seed=0, widths=w, lr=lr, local_steps=10, rounds=200, eval_every=10,
                                                       attack="none", aggregator="fedavg", pipeline="dense")))
    run_all(jobs, "probe", int(sys.argv[1]) if len(sys.argv) > 1 else 4)
