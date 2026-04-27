"""One-shot sanity check: fit the TabPFN-v3 API baseline on a TabSTAR dataset.

Defaults to `BIN_PROFESSIONAL_FAKE_JOB_POSTING` against prod (api.priorlabs.ai),
subsampled to fit TabPFN's 10k-row pretraining limit.

Run:
    TABPFN_TOKEN=<jwt> \\
    .TabSTAR-env/bin/python tabstar_paper/baselines/_sanity_tabpfn_client.py
"""
from __future__ import annotations

import argparse
import os
import time

import torch
from sklearn.model_selection import train_test_split

from tabstar.constants import SEED
from tabstar.datasets.all_datasets import OpenMLDatasetID
from tabstar_paper.datasets.downloading import download_dataset


os.environ.setdefault("TABPFN_CLIENT_API_URL", "https://api.priorlabs.ai")
os.environ.setdefault("TABPFN_AUTH_API_URL", "https://api.priorlabs.ai")
os.environ.setdefault("TABPFN_CLIENT_FORCE_REUPLOAD", "true")
os.environ.setdefault("TABPFN_CLIENT_FORCE_REFIT", "true")
os.environ.setdefault("TABPFN_CLIENT_TIMEOUT", "3600")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="BIN_PROFESSIONAL_FAKE_JOB_POSTING")
    parser.add_argument("--max-train", type=int, default=8000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--enhanced", action="store_true")
    args = parser.parse_args()

    if "TABPFN_TOKEN" not in os.environ:
        raise SystemExit("TABPFN_TOKEN env var required (user JWT or IAM identity token)")

    # Import after env defaults so the client picks up the URLs.
    from tabstar_paper.baselines.tabpfn_client_baseline import TabPFNClient, TabPFNClientEnhanced

    ds = download_dataset(OpenMLDatasetID[args.dataset])
    x, y = ds.x, ds.y
    print(f"📚 dataset={args.dataset}  shape={x.shape}  task={ds.task_type.name}  target={y.name}")

    stratify = y if ds.is_cls else None
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=args.max_train, test_size=args.test_size,
        random_state=SEED, stratify=stratify,
    )
    print(f"split: train={len(x_train)} test={len(x_test)}  via {os.environ['TABPFN_CLIENT_API_URL']}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cls = TabPFNClientEnhanced if args.enhanced else TabPFNClient
    model = cls(problem_type=ds.task_type, device=device, verbose=True)

    t0 = time.time()
    model.fit(x_train, y_train)
    fit_s = time.time() - t0

    t1 = time.time()
    score = model.score(x_test, y_test)
    score_s = time.time() - t1

    print(f"score:      {score:.4f}  (model={cls.MODEL_NAME})")
    print(f"fit:        {fit_s:.1f}s")
    print(f"score:      {score_s:.1f}s")


if __name__ == "__main__":
    main()
