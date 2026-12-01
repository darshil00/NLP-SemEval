"""Joint pair decoding for directional consistency.

Planned API:
    joint_decode(probs: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray[int]
        probs: (N, 4) class probabilities in dico.data.LABELS order.
        pairs: dico.data.pair_index(df). For each (a, b) choose label L maximizing
        log p_a(L) + log p_b(REV(L)); set a=L, b=REV(L). Rows not in any pair keep argmax.
Never use 'row has no partner' as a signal (see CLAUDE.md).

Owner: Tanay (T1.1). Status: stub; see TRACKER.md.
"""

from __future__ import annotations
