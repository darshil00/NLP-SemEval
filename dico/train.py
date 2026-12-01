"""Fine-tune a HF encoder on Track 1 (grouped val split for early stopping).

Planned CLI:
    python -m dico.train --model microsoft/deberta-v3-base --seed 42 --lr 2e-5 \
        --epochs 5 --batch_size 32 [--consistency_loss 0.5] --out results/runs/<exp_id>
Writes dev predictions CSV + probabilities .npy, then calls dico.evaluate.score_and_log.
Device: cuda > mps > cpu.

Owner: Darshil (D1.1). Status: stub; see TRACKER.md.
"""

from __future__ import annotations
