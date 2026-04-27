"""Sanity-fit either the local make_tabpfn_plus baseline or the tabpfn-client
v3 API baseline over multiple TabSTAR folds and print a comparison table.

Uses TabSTAR's official split logic (subsample_dataset + split_to_test) with
``DOWNSTREAM_EXAMPLES = 10_000``, RNG = ``SEED + fold``, so the numbers are
comparable across runs and to the rest of the benchmark.

Run:
    # local v3-demo-hf checkpoints
    .TabSTAR-env/bin/python tabstar_paper/baselines/_sanity_folds.py local

    # tabpfn-client v3 API (prod)
    TABPFN_TOKEN=<jwt> \\
    .TabSTAR-env/bin/python tabstar_paper/baselines/_sanity_folds.py client

    # both
    TABPFN_TOKEN=<jwt> \\
    .TabSTAR-env/bin/python tabstar_paper/baselines/_sanity_folds.py both
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from tabstar.datasets.all_datasets import OpenMLDatasetID
from tabstar.preprocessing.splits import split_to_test
from tabstar_paper.benchmarks.evaluate import DOWNSTREAM_EXAMPLES
from tabstar_paper.datasets.downloading import download_dataset
from tabstar_paper.preprocessing.sampling import subsample_dataset


# Defaults applied before tabpfn_client picks them up. Overridable on the caller side.
os.environ.setdefault("TABPFN_CLIENT_API_URL", "https://api.priorlabs.ai")
os.environ.setdefault("TABPFN_AUTH_API_URL", "https://api.priorlabs.ai")
os.environ.setdefault("TABPFN_CLIENT_FORCE_REUPLOAD", "true")
os.environ.setdefault("TABPFN_CLIENT_FORCE_REFIT", "true")
os.environ.setdefault("TABPFN_CLIENT_TIMEOUT", "3600")


def _run_one(model_cls, dataset_id, fold, device, *, label):
    """Reproduces tabstar_paper.benchmarks.evaluate.evaluate_on_dataset's split."""
    ds = download_dataset(dataset_id=dataset_id)
    is_cls = ds.is_cls
    x, y = subsample_dataset(
        x=ds.x, y=ds.y, is_cls=is_cls,
        train_examples=DOWNSTREAM_EXAMPLES, fold=fold,
    )
    x_train, x_test, y_train, y_test = split_to_test(
        x=x, y=y, is_cls=is_cls,
        fold=fold, train_examples=DOWNSTREAM_EXAMPLES,
    )
    model = model_cls(problem_type=ds.task_type, device=device, verbose=False)
    t0 = time.time()
    model.fit(x_train, y_train)
    fit_s = time.time() - t0
    t1 = time.time()
    score = model.score(x_test, y_test)
    score_s = time.time() - t1
    print(f"  fold {fold}  [{label}]  train={len(x_train):>5}  test={len(x_test):>5}  "
          f"score={score:.4f}  fit={fit_s:5.1f}s  predict={score_s:5.1f}s")
    return {"fold": fold, "label": label, "score": score, "fit_s": fit_s, "score_s": score_s,
            "n_train": len(x_train), "n_test": len(x_test)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("which", choices=["local", "client", "both"])
    parser.add_argument("--dataset", default="BIN_PROFESSIONAL_FAKE_JOB_POSTING")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    dataset_id = OpenMLDatasetID[args.dataset]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    variants: list[tuple[str, type]] = []
    if args.which in {"local", "both"}:
        from tabstar_paper.baselines.tabpfn_plus_baseline import TabPFNPlus
        variants.append(("local v3-demo-hf", TabPFNPlus))
    if args.which in {"client", "both"}:
        if "TABPFN_TOKEN" not in os.environ:
            raise SystemExit("TABPFN_TOKEN env var required for client variant")
        from tabstar_paper.baselines.tabpfn_client_baseline import TabPFNClient
        variants.append(("client v3 API", TabPFNClient))

    print(f"📚 dataset={args.dataset}  folds={args.folds}  device={device.type}")
    rows: list[dict] = []
    for label, cls in variants:
        print(f"\n=== {label} ({cls.__name__}) ===")
        for fold in args.folds:
            rows.append(_run_one(cls, dataset_id, fold, device, label=label))

    print("\n=== summary ===")
    print(f"{'variant':<20} {'fold':>4} {'score':>8} {'fit_s':>8} {'pred_s':>8}")
    for r in rows:
        print(f"{r['label']:<20} {r['fold']:>4} {r['score']:>8.4f} {r['fit_s']:>8.1f} {r['score_s']:>8.1f}")

    by_label: dict[str, list[float]] = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r["score"])
    print()
    for label, scores in by_label.items():
        mean = sum(scores) / len(scores)
        spread = max(scores) - min(scores)
        print(f"  {label:<20}  mean={mean:.4f}  min={min(scores):.4f}  max={max(scores):.4f}  spread={spread:.4f}")


if __name__ == "__main__":
    main()
