"""Thin wrapper around Chronos-2 for the three modes used in the project.

- univariate:   each target station alone.
- grouped:      target station i + the other stations (and distractors) as
                past-only covariates in its group (the proposal's R_grp).
- multivariate: all stations as joint targets in one group (one call forecasts
                every station; cheaper, information set equal to `grouped`).

All methods take station windows ctx (W, L, n) and optional distractor windows
dctx (W, L, k), and return quantile forecasts of shape (W, n_targets, Q, hmax).
"""

from __future__ import annotations

import numpy as np
import torch


class ChronosRunner:
    def __init__(self, model_id: str = "amazon/chronos-2", device: str = "cpu", batch_size: int = 256):
        from chronos import Chronos2Pipeline

        self.pipe = Chronos2Pipeline.from_pretrained(model_id, device_map=device, dtype=torch.float32)
        self.batch_size = batch_size
        self.levels = np.asarray(self.pipe.quantiles, dtype=float)
        self.median_idx = int(np.argmin(np.abs(self.levels - 0.5)))
        cfg = self.pipe.model.chronos_config
        self.patch_size = cfg.input_patch_size
        self.context_length = cfg.context_length

    def _predict(self, inputs, hmax: int) -> list[np.ndarray]:
        with torch.no_grad():
            preds = self.pipe.predict(inputs, prediction_length=hmax, batch_size=self.batch_size)
        return [p.float().cpu().numpy() for p in preds]

    def univariate(self, ctx: np.ndarray, hmax: int, targets=None) -> np.ndarray:
        W, L, n = ctx.shape
        targets = np.arange(n) if targets is None else np.asarray(targets)
        x = ctx[:, :, targets].transpose(0, 2, 1).reshape(W * len(targets), 1, L)
        preds = self._predict(x.astype(np.float32), hmax)           # each (1, Q, H)
        out = np.stack([p[0] for p in preds])                       # (W*nt, Q, H)
        return out.reshape(W, len(targets), *out.shape[1:])

    def grouped(self, ctx: np.ndarray, hmax: int, dctx: np.ndarray | None = None, targets=None) -> np.ndarray:
        W, L, n = ctx.shape
        targets = np.arange(n) if targets is None else np.asarray(targets)
        k = 0 if dctx is None else dctx.shape[2]
        inputs = []
        for w in range(W):
            for i in targets:
                others = [ctx[w, :, j] for j in range(n) if j != i]
                others += [dctx[w, :, j] for j in range(k)]
                inputs.append(
                    {
                        "target": ctx[w, :, i].astype(np.float32),
                        "past_covariates": {f"c{c}": s.astype(np.float32) for c, s in enumerate(others)},
                    }
                )
        preds = self._predict(inputs, hmax)                         # each (1, Q, H)
        out = np.stack([p[0] for p in preds])
        return out.reshape(W, len(targets), *out.shape[1:])

    def multivariate(self, ctx: np.ndarray, hmax: int, dctx: np.ndarray | None = None,
                     past_cov: np.ndarray | None = None) -> np.ndarray:
        """All stations (and distractors) as joint targets; optional past-only covariates (W, L, m)."""
        W, L, n = ctx.shape
        full = ctx if dctx is None or dctx.shape[2] == 0 else np.concatenate([ctx, dctx], axis=2)
        x = full.transpose(0, 2, 1).astype(np.float32)              # (W, n+k, L)
        if past_cov is None or past_cov.shape[2] == 0:
            preds = self._predict(x, hmax)                          # each (n+k, Q, H)
        else:
            inputs = [
                {"target": x[w], "past_covariates": {f"x{c}": past_cov[w, :, c].astype(np.float32)
                                                     for c in range(past_cov.shape[2])}}
                for w in range(W)
            ]
            preds = self._predict(inputs, hmax)
        return np.stack([p[:n] for p in preds])                     # (W, n, Q, H)
