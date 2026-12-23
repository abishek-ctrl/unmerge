"""What other lossless methods need for the same tensor."""

import numpy as np
import zstandard

from unmerge import matrix
from unmerge.checkpoint import FLOATS, Entry


def zstd(data) -> int:
    return len(zstandard.ZstdCompressor(level=12).compress(data))


def sizes(old: Entry | None, new: Entry) -> tuple[int, int, int]:
    """Bytes with zstd alone, XOR with the base + zstd, and the integer difference."""
    if old is None or old.dtype not in FLOATS or new.dtype not in FLOATS or old.shape != new.shape:
        return (zstd(new.data.tobytes()),) * 3
    total = np.zeros(4)
    x, w = new.bits().ravel(), old.bits().ravel()
    for i in range(0, x.size, 2**25):  # in parts, or the embedding alone needs several GB
        new_part, old_part = x[i : i + 2**25], w[i : i + 2**25]
        same_type = old_part
        if old.dtype != new.dtype:
            blocks = [old_part[j : j + 2**22] for j in range(0, old_part.size, 2**22)]
            blocks = [matrix._based(b, old.dtype, new.dtype)[1] for b in blocks]
            same_type = np.concatenate([matrix.unordered(b, new.dtype) for b in blocks])
        xor = np.bitwise_xor(new_part, same_type)
        # high bytes together, low bytes together
        planes = xor.view(np.uint8).reshape(-1, xor.itemsize).T.tobytes()
        diff = matrix.pack_diff(old_part, old.dtype, new_part, new.dtype)
        total += [zstd(new_part.tobytes()), zstd(xor.tobytes()), zstd(planes), len(diff.data)]
    return int(total[0]), int(total[1:3].min()), int(total[3])
