"""Read or replace Chronos-2's group-attention weights (Q3).

In each encoder block, GroupSelfAttention runs multi-head attention across the series of a
group at each patch index (mask shape (time, 1, query, key), 0 = allowed, finfo.min = blocked).
The token layout along time is [context patches, REG, forecast patches]; the forecast tokens
are the last ceil(prediction_length / 16) positions.

GroupAttentionProbe(pipe, mode="record") stores, for every group-attention layer, the weights
of the last `n_last` time positions averaged over heads: one array (n_last, B, B) per forward
batch (with keep_heads=True: (n_last, heads, B, B)). Run with batch_size equal to the group size so that one batch is one window.
mode="uniform" replaces the softmax weights with equal weights over the allowed keys (the
uniform-pooling intervention of Fore et al.).
"""

from __future__ import annotations

import torch


class GroupAttentionProbe:
    def __init__(self, pipe, mode: str = "record", n_last: int = 2, keep_heads: bool = False):
        from chronos.chronos2.layers import GroupSelfAttention

        assert mode in ("record", "uniform")
        self.mode, self.n_last, self.keep_heads = mode, n_last, keep_heads
        self.mhas = [m.self_attention for m in pipe.model.modules() if isinstance(m, GroupSelfAttention)]
        self.records: list[list[torch.Tensor]] = [[] for _ in self.mhas]
        self._saved = []

    def _make(self, li: int):
        def attn(query_states, key_states, value_states, mask):
            scores = torch.matmul(query_states, key_states.transpose(3, 2)) + mask   # (time, heads, q, k)
            if self.mode == "uniform":
                allowed = (mask > torch.finfo(mask.dtype).min / 2).to(value_states.dtype)
                allowed = allowed.expand_as(scores)
                w = allowed / allowed.sum(-1, keepdim=True).clamp_min(1.0)
            else:
                w = torch.softmax(scores.float(), dim=-1).type_as(scores)
                ww = w[-self.n_last:]                                                 # (n_last, heads, q, k)
                self.records[li].append((ww if self.keep_heads else ww.mean(dim=1)).float().cpu())
            return torch.matmul(w, value_states), None
        return attn

    def __enter__(self):
        for li, mha in enumerate(self.mhas):
            self._saved.append((mha.__dict__.get("_sdpa_attention"), mha.__dict__.get("_eager_attention")))
            f = self._make(li)
            mha._sdpa_attention = f
            mha._eager_attention = f
        return self

    def __exit__(self, *exc):
        for mha, (s, e) in zip(self.mhas, self._saved):
            for name, old in (("_sdpa_attention", s), ("_eager_attention", e)):
                if old is None:
                    mha.__dict__.pop(name, None)
                else:
                    setattr(mha, name, old)
        return False

    def stacked(self):
        """(layers, batches, n_last, [heads,] B, B) as a tensor, when every batch has the same size."""
        return torch.stack([torch.stack(r) for r in self.records])
