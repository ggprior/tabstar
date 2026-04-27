"""TabPFN-Plus baseline — `make_tabpfn_plus(...)` with skrub + text systems on,
v3-demo-hf checkpoints.

Mirror of `tabpfnv2.py`, but routes through the tabpfn_plus wrapper so the
benchmark exercises the post-update preprocessing/text path with **v3
weights** (the bare `TabPFNClassifier()` defaults to `model_path="auto"`,
which resolves to the v2 fallback URL — wrong for this comparison).

V3 weights live under ``$TABPFN_V3_MODELS_DIR`` (default ``~/models``) in the
``v3-demo-hf/`` directory and ship as separate binary/multiclass classifier
checkpoints + a regressor — same set tabarena's local-enhanced model uses.

`use_enhanced` is off in `TabPFNPlus` to match `tabpfnv2` cost; flip via the
`TabPFNPlusEnhanced` subclass.
"""

import os
from pathlib import Path

from pandas import DataFrame, Series

from tabstar.constants import SEED
from tabstar_paper.baselines.abstract_model import TabularModel
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn_plus import make_tabpfn_plus


MAX_SAMPLES = 10_000
MAX_FEATURES = 500


_V3_MODELS_DIR = Path(os.path.expanduser(os.environ.get("TABPFN_V3_MODELS_DIR", "~/models"))) / "v3-demo-hf"
_V3_BINARY_CKPT = _V3_MODELS_DIR / "20260417-classifier-binary-miizr9pp.ckpt"
_V3_MULTICLASS_CKPT = _V3_MODELS_DIR / "20260417-classifier-multiclass-zcj01hic.ckpt"
_V3_REGRESSOR_CKPT = _V3_MODELS_DIR / "20260417-regressor-2dgwn82n.ckpt"


def _resolve_v3_ckpt(*, is_cls: bool, n_classes: int) -> Path:
    """Pick the right v3-demo-hf checkpoint for this task.

    Mirrors tabarena's `TabPFNv3OSSDemoHFModel`: dedicated binary head when
    `n_classes == 2`, multiclass head otherwise; regressor for non-classification.
    """
    if not is_cls:
        ckpt = _V3_REGRESSOR_CKPT
    elif n_classes == 2:
        ckpt = _V3_BINARY_CKPT
    else:
        ckpt = _V3_MULTICLASS_CKPT
    if not ckpt.exists():
        raise FileNotFoundError(
            f"v3-demo-hf checkpoint missing: {ckpt}. Set TABPFN_V3_MODELS_DIR or "
            f"download the v3-demo-hf weights to ~/models/v3-demo-hf/."
        )
    return ckpt


class TabPFNPlus(TabularModel):

    MODEL_NAME = "TabPFN-Plus (v3) 🚀"
    SHORT_NAME = "tabpfn_plus"
    USE_VAL_SPLIT = False
    USE_MEDIAN_FILLING = False
    USE_CATEGORICAL_ENCODING = False
    # tabpfn_plus does its own text handling via `use_text=True`, so we skip
    # the abstract model's PCA-on-MiniLM path and let the wrapper own it.
    USE_TEXT_EMBEDDINGS = False

    USE_ENHANCED = False
    ENHANCED_TIME_BUDGET_S: float | None = None

    def initialize_model(self) -> None:
        return None

    def fit_model(self, x_train: DataFrame, y_train: Series, x_val: DataFrame, y_val: Series):
        if len(x_train) > MAX_SAMPLES:
            raise RuntimeError(f"TabPFN is not designed to handle datasets larger than {MAX_SAMPLES} samples. ")
        if len(x_train.columns) > MAX_FEATURES:
            print(f"🚨 Warning: {len(x_train.columns)} features detected, ignoring pretraining limits.")
        cat_idx = [i for i, c in enumerate(x_train.columns) if c in self.categorical_features]
        ckpt = _resolve_v3_ckpt(is_cls=self.is_cls, n_classes=self.d_output)
        print(f"📂 v3 checkpoint: {ckpt.name}")
        base_cls = TabPFNRegressor if not self.is_cls else TabPFNClassifier
        base = base_cls(
            random_state=SEED,
            categorical_features_indices=cat_idx,
            ignore_pretraining_limits=True,
            model_path=str(ckpt),
        )
        kwargs: dict = dict(
            base_estimator=base,
            use_preprocessing=True,
            use_text=True,
            use_enhanced=self.USE_ENHANCED,
        )
        if self.USE_ENHANCED and self.ENHANCED_TIME_BUDGET_S is not None:
            kwargs["enhanced_time_budget"] = self.ENHANCED_TIME_BUDGET_S
        self.model_ = make_tabpfn_plus(**kwargs)
        self.model_.fit(x_train, y_train)


class TabPFNPlusEnhanced(TabPFNPlus):
    """Same as `TabPFNPlus` but flips the enhanced wrapper on."""

    MODEL_NAME = "TabPFN-Plus (v3, enhanced) 🚀"
    SHORT_NAME = "tabpfn_plus_enhanced"

    USE_ENHANCED = True
    ENHANCED_TIME_BUDGET_S = 600
