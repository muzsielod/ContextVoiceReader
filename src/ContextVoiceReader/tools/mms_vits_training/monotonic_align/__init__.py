"""Pure-Python monotonic alignment fallback for CPU-only Windows training.

The upstream project normally compiles this dynamic-programming kernel with Cython.
This implementation preserves the same path search without requiring Visual C++
Build Tools. It is intended for small, single-speaker CPU feasibility runs.
"""
from __future__ import annotations

import numpy as np
import torch


def maximum_path(neg_cent: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if neg_cent.ndim != 3 or mask.ndim != 3:
        raise ValueError("Expected neg_cent and mask with shape [batch, text_frames, audio_frames].")
    if neg_cent.shape != mask.shape:
        raise ValueError("neg_cent and mask must have identical shapes.")

    device = neg_cent.device
    dtype = neg_cent.dtype
    values = neg_cent.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
    masks = mask.detach().to(device="cpu").numpy()
    path = np.zeros(values.shape, dtype=np.int32)

    for batch_index in range(values.shape[0]):
        # These match the sequence-length extraction used by the upstream Cython kernel.
        text_length = int(masks[batch_index].sum(axis=0)[0])
        audio_length = int(masks[batch_index].sum(axis=1)[0])
        if text_length <= 0 or audio_length <= 0:
            continue
        if text_length > values.shape[1] or audio_length > values.shape[2]:
            raise ValueError("Alignment mask lengths exceed the score matrix.")

        score = values[batch_index]
        max_negative = -1.0e9

        for y in range(text_length):
            start_x = max(0, audio_length + y - text_length)
            end_x = min(audio_length, y + 1)
            for x in range(start_x, end_x):
                current = max_negative if x == y else score[y - 1, x]
                if x == 0:
                    previous = 0.0 if y == 0 else max_negative
                else:
                    previous = score[y - 1, x - 1]
                score[y, x] += max(previous, current)

        index = audio_length - 1
        for y in range(text_length - 1, -1, -1):
            path[batch_index, y, index] = 1
            if index != 0 and y != 0 and (
                index == y or score[y - 1, index] < score[y - 1, index - 1]
            ):
                index -= 1

    return torch.from_numpy(path).to(device=device, dtype=dtype)
