"""TabPFN-Client (v3 API) baseline.

Mirror of `tabpfnv2.py` and `tabpfn_plus_baseline.py`, but routes through the
hosted `tabpfn-client` SDK so the benchmark exercises the production API.
Defaults to v3 via `TabPFNClassifier.create_default_for_version(ModelVersion.V3)`,
matching the tabarena medium-parity setup.

Required env (set on the caller side):
    TABPFN_CLIENT_API_URL    e.g. https://api.priorlabs.ai
    TABPFN_AUTH_API_URL      same as above (or the gapi behind IAM)
    TABPFN_TOKEN             user JWT (or impersonation identity token)
"""

from pandas import DataFrame, Series

from tabstar.constants import SEED
from tabstar_paper.baselines.abstract_model import TabularModel


MAX_SAMPLES = 10_000
MAX_FEATURES = 500


class TabPFNClient(TabularModel):

    MODEL_NAME = "TabPFN-v3 (API) ☁️"
    SHORT_NAME = "tabpfn_client"
    USE_VAL_SPLIT = False
    USE_MEDIAN_FILLING = False
    USE_CATEGORICAL_ENCODING = False
    # The hosted v3 API runs its own preprocessing/text systems server-side,
    # so don't double-encode here.
    USE_TEXT_EMBEDDINGS = False

    ENHANCED_FIT_MODE = False
    ENHANCED_FIT_TIME_LIMIT_S: float | None = None
    N_ESTIMATORS = 4

    def initialize_model(self) -> None:
        return None

    def fit_model(self, x_train: DataFrame, y_train: Series, x_val: DataFrame, y_val: Series):
        if len(x_train) > MAX_SAMPLES:
            raise RuntimeError(f"TabPFN is not designed to handle datasets larger than {MAX_SAMPLES} samples. ")
        if len(x_train.columns) > MAX_FEATURES:
            print(f"🚨 Warning: {len(x_train.columns)} features detected, ignoring pretraining limits.")
        from tabpfn_client import TabPFNClassifier, TabPFNRegressor  # noqa: PLC0415
        from tabpfn_client.constants import ModelVersion  # noqa: PLC0415

        cls = TabPFNClassifier if self.is_cls else TabPFNRegressor
        kwargs: dict = dict(
            n_estimators=self.N_ESTIMATORS,
            random_state=SEED,
        )
        if self.ENHANCED_FIT_MODE:
            kwargs["enhanced_fit_mode"] = True
            if self.ENHANCED_FIT_TIME_LIMIT_S is not None:
                kwargs["enhanced_fit_mode_time_limit_s"] = self.ENHANCED_FIT_TIME_LIMIT_S
        self.model_ = cls.create_default_for_version(ModelVersion.V3, **kwargs)
        self.model_.fit(x_train, y_train)


class TabPFNClientEnhanced(TabPFNClient):
    """Same as `TabPFNClient` but flips `enhanced_fit_mode=True`."""

    MODEL_NAME = "TabPFN-v3 (API, enhanced) ☁️"
    SHORT_NAME = "tabpfn_client_enhanced"

    ENHANCED_FIT_MODE = True
    ENHANCED_FIT_TIME_LIMIT_S = 1200
