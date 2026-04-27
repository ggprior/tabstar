"""One-shot sanity check: fit the TabPFN-Plus baseline on a TabSTAR dataset.

Default dataset is `BIN_PROFESSIONAL_FAKE_JOB_POSTING` (12.7k rows, text-heavy
binary classification), subsampled to fit TabPFN's 10k-row pretraining limit.
The bundled imdb CSV is the fallback.

Run:
    .TabSTAR-env/bin/python tabstar_paper/baselines/_sanity_tabpfn_plus.py
"""
from __future__ import annotations

import argparse
import time

import torch
from sklearn.model_selection import train_test_split

from tabstar.constants import SEED
from tabstar.datasets.all_datasets import OpenMLDatasetID
from tabstar_paper.baselines.tabpfn_plus_baseline import TabPFNPlus
from tabstar_paper.datasets.downloading import download_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="BIN_PROFESSIONAL_FAKE_JOB_POSTING")
    parser.add_argument("--max-train", type=int, default=8000)
    parser.add_argument("--test-size", type=int, default=2000)
    args = parser.parse_args()

    ds = download_dataset(OpenMLDatasetID[args.dataset])
    x, y = ds.x, ds.y
    print(f"📚 dataset={args.dataset}  shape={x.shape}  task={ds.task_type.name}  "
          f"target={y.name}  pos_rate={y.eq(y.value_counts().idxmax()).mean():.3f}")

    # Cap train at 8k so we stay under TabPFN's 10k pretraining limit even
    # after the wrapper's val split. Test size capped too — predict_proba
    # on 12k rows takes a while, and 2k is plenty for a single AUC.
    stratify = y if ds.is_cls else None
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=args.max_train, test_size=args.test_size,
        random_state=SEED, stratify=stratify,
    )
    print(f"split: train={len(x_train)} test={len(x_test)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TabPFNPlus(problem_type=ds.task_type, device=device, verbose=True)

    t0 = time.time()
    model.fit(x_train, y_train)
    fit_s = time.time() - t0

    t1 = time.time()
    score = model.score(x_test, y_test)
    score_s = time.time() - t1

    print(f"score:      {score:.4f}  (metric depends on task)")
    print(f"fit:        {fit_s:.1f}s")
    print(f"score:      {score_s:.1f}s")


if __name__ == "__main__":
    main()
