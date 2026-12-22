import json
import struct

import pytest

from unmerge.checkpoint import TensorFile


def test_bytes_that_no_tensor_owns_are_refused(tmp_path):
    for spans, size in (([[0, 4], [8, 12]], 12), ([[0, 4], [4, 8]], 9)):
        spec = {
            f"t{i}": {"dtype": "F32", "shape": [1], "data_offsets": s} for i, s in enumerate(spans)
        }
        head = json.dumps(spec).encode()
        (tmp_path / "x").write_bytes(struct.pack("<Q", len(head)) + head + bytes(size))
        with pytest.raises(ValueError):
            TensorFile(tmp_path / "x")
