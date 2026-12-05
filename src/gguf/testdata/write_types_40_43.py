"""Write types_40_43.gguf with llama.cpp's gguf-py, then print what gguf-py reads back.

One tensor each of ggml types 40-43 (NVFP4, Q1_0, Q2_0, F8_E4M3), filled with its index plus one.
Generated with gguf-py from llama.cpp 9fa7a33:

    uv run --no-project --with numpy --with pyyaml --with tqdm --with requests \
        python -I write_types_40_43.py <llama.cpp>/gguf-py types_40_43.gguf
"""
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as T  # noqa: E402

out = sys.argv[2]
# name, type, numpy byte shape (rows, bytes per row)
tensors = [
    ("nvfp4", T.NVFP4, (2, 36)),    # 2 rows of 64 elements
    ("q1_0", T.Q1_0, (1, 18)),      # 1 row of 128
    ("q2_0", T.Q2_0, (3, 2 * 18)),  # 3 rows of 128
    ("f8_e4m3", T.F8_E4M3, (2, 5)),  # 2 rows of 5
]
w = GGUFWriter(out, "llama")
for i, (name, ty, shape) in enumerate(tensors):
    w.add_tensor(name, np.full(shape, i + 1, dtype=np.uint8), raw_dtype=ty)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

r = GGUFReader(out)
total = 0
for t in r.tensors:
    print(f"{t.name}\ttype={int(t.tensor_type)}\tne={list(map(int, t.shape))}\tn_bytes={int(t.n_bytes)}\toffset={int(t.data_offset)}")
    total += int(t.n_bytes)
print(f"total_bytes={total}")
