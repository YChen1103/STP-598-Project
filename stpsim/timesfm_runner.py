"""TimesFM 2.5 (200M, Apache-2.0 weights) as a second, univariate foundation model.

forecast() returns (point, quantiles) with quantiles of shape (N, horizon, 10): index 0 is the
mean and 1..9 are the deciles 0.1..0.9. We return the deciles in the same layout as
ChronosRunner: (W, n, Q, horizon).
"""

from __future__ import annotations

import numpy as np


class TimesFMRunner:
    levels = np.round(np.arange(0.1, 1.0, 0.1), 2)

    def __init__(self, model_id: str = "google/timesfm-2.5-200m-pytorch", max_context: int = 512,
                 max_horizon: int = 32, batch_size: int = 128, random_init: bool = False):
        import timesfm
        import torch

        torch.set_float32_matmul_precision("high")
        if random_init:                       # offline code check only
            self.model = timesfm.TimesFM_2p5_200M_torch(torch_compile=False)
        else:
            self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(model_id, torch_compile=False)
        self.model.compile(timesfm.ForecastConfig(
            max_context=max_context, max_horizon=max_horizon, normalize_inputs=True,
            use_continuous_quantile_head=True, force_flip_invariance=True,
            infer_is_positive=False, fix_quantile_crossing=True, per_core_batch_size=batch_size))
        self.median_idx = 4

    def univariate(self, ctx: np.ndarray, hmax: int) -> np.ndarray:
        W, L, n = ctx.shape
        inputs = [ctx[w, :, i].astype(np.float32) for w in range(W) for i in range(n)]
        _, q = self.model.forecast(horizon=hmax, inputs=inputs)                # (W*n, hmax, 10)
        q = np.asarray(q)[:, :hmax, 1:]                                         # deciles
        return q.transpose(0, 2, 1).reshape(W, n, len(self.levels), hmax)
