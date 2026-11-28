"""Tests for encode_order.py on small hand-written logs.

Usage: python3 -I docs/design/probes/stage4_recorded/test_encode_order.py
"""

import importlib.util
import os
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "encode_order", os.path.join(os.path.dirname(os.path.abspath(__file__)), "encode_order.py")
)
encode_order = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encode_order)

E = "ggml_metal_op_encode_impl:"


def callback_block(b, norms):
    rows = [("MUL_MAT", f"Qcur-{b}", f"blk.{b}.attn_q.weight"), ("MUL_MAT", f"Kcur-{b}", f"blk.{b}.attn_k.weight")]
    rows += [("MUL", f"{r[0]}cur_normed-{b}", f"blk.{b}.attn_{r}_norm.weight") for r in norms]
    return [f"ER_W\t{op}\t{node}\t{w}" for op, node, w in rows]


def encoder_block(b, norms):
    lines = [f"{E} node[    5] - MUL_MAT      Qcur-{b}", f"{E} node[    6] - MUL_MAT      Kcur-{b}"]
    for r in norms:
        lines += [
            f"{E} node[    8] - RMS_NORM     norm-{b}",
            f"{E} src0 -  f32 [  128,    16,     7,     1] [    4,   512,  8192, 57344], 1, {r.upper()}cur-{b} (reshaped)",
            f"{E}               fuse 2 ops",
        ]
    return lines


def write(lines):
    f = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False)
    f.write("\n".join(lines) + "\n")
    f.close()
    return f.name


def run(cb_lines, dbg_lines):
    cb, dbg = write(cb_lines), write(dbg_lines)
    try:
        return encode_order.check(encode_order.callback_passes(cb), encode_order.debug_passes(dbg))
    finally:
        os.unlink(cb)
        os.unlink(dbg)


def two_blocks(block, norms):
    return block(0, norms) + block(1, norms)


class EncodeOrder(unittest.TestCase):
    def test_the_same_order_matches(self):
        cb = two_blocks(callback_block, "qk") + ["### decode step"] + two_blocks(callback_block, "qk")
        dbg = two_blocks(encoder_block, "qk") * 2
        self.assertEqual(len(run(cb, dbg)), 2)

    def test_swapped_q_and_k_norms_fail(self):
        cb = two_blocks(callback_block, "kq") + ["### decode step"] + two_blocks(callback_block, "kq")
        dbg = two_blocks(encoder_block, "qk") * 2
        with self.assertRaisesRegex(SystemExit, "is not next"):
            run(cb, dbg)

    def test_a_missing_decode_pass_fails(self):
        cb = two_blocks(callback_block, "qk") + ["### decode step"] + two_blocks(callback_block, "qk")
        dbg = two_blocks(encoder_block, "qk")
        with self.assertRaisesRegex(SystemExit, "not two nonempty passes"):
            run(cb, dbg)


if __name__ == "__main__":
    unittest.main()
