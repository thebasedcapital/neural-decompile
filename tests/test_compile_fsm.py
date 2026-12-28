"""Tests for scripts/compile_fsm.py exact Moore-FSM compilation and zero-overhead splicing."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import compile_fsm  # noqa: E402


class TestCompileFSM(unittest.TestCase):
    def test_divisible_by_3_exact_integer_weights_and_100pct_accuracy(self) -> None:
        compiled = compile_fsm.compile_moore_fsm(compile_fsm.divisible_by_3_fsm())
        # Fits in 4 transition-pair neurons
        self.assertEqual(len(compiled["b_h"]), 4)
        # Every weight and bias is strictly in {-1, 0, +1}
        for key in ("W_hh", "W_hx", "W_y"):
            for row in compiled[key]:
                for v in row:
                    self.assertIn(v, (-1.0, 0.0, 1.0))
        for key in ("b_h", "b_y"):
            for v in compiled[key]:
                self.assertIn(v, (-1.0, 0.0, 1.0))

        # Exhaustive check for all binary strings of length 1..10 (2046 strings)
        # verifying both 100% accuracy and exact f64 == i64 bridge
        for length in range(1, 11):
            for n in range(1 << length):
                bits = [(n >> (length - 1 - k)) & 1 for k in range(length)]
                seq_f = [[1.0, 0.0] if b == 0 else [0.0, 1.0] for b in bits]
                seq_i = [[1, 0] if b == 0 else [0, 1] for b in bits]
                h_f, logits_f = compile_fsm.eval_rnn_f64(compiled, seq_f)
                h_i, logits_i = compile_fsm.eval_rnn_i64(compiled, seq_i)
                self.assertEqual([int(v) for v in h_f], h_i)
                self.assertEqual([int(v) for v in logits_f], logits_i)
                pred = 1 if logits_f[1] > logits_f[0] else 0
                expected = 1 if (n % 3 == 0) else 0
                self.assertEqual(pred, expected, f"Failed on bits={bits} (val={n})")

    def test_splice_into_divisible_by_3_example_zero_extra_params(self) -> None:
        base_path = ROOT / "examples" / "regex" / "divisible_by_3.json"
        tests_path = ROOT / "examples" / "regex" / "divisible_by_3_tests.json"
        base = json.loads(base_path.read_text())

        # 1) 4-neuron unpadded splice leaves slot 4 dead (H stays 5)
        compiled_4 = compile_fsm.compile_moore_fsm(compile_fsm.divisible_by_3_fsm())
        spliced_4 = compile_fsm.splice_into_base(base, compiled_4, slots=[0, 1, 2, 3], zero_slots=[4], replace_output=True)
        self.assertEqual(len(spliced_4["b_h"]), 5)
        self.assertEqual(spliced_4["b_h"][4], 0.0)

        # 2) 5-neuron [0,0]-pad-invariant splice fits H=5 with 0 extra params and gets 254/254 on official suite
        compiled_5 = compile_fsm.compile_divisible_by_3_padded()
        spliced_5 = compile_fsm.splice_into_base(base, compiled_5, slots=[0, 1, 2, 3, 4], replace_output=True)
        self.assertEqual(len(spliced_5["b_h"]), len(base["b_h"]))

        cases = json.loads(tests_path.read_text())
        self.assertEqual(len(cases), 254)
        for case in cases:
            seq = case["inputs"]
            expected = case["expected"]
            _, logits = compile_fsm.eval_rnn_f64(spliced_5, seq)
            pred = 1 if logits[1] > logits[0] else 0
            self.assertEqual(pred, expected)

    def test_nd_patch_splice_into_cli_roundtrip(self) -> None:
        nd_bin = ROOT / "target" / "debug" / "nd"
        if not nd_bin.exists():
            self.skipTest("nd binary not built yet")
        compiled = compile_fsm.compile_moore_fsm(compile_fsm.divisible_by_3_fsm())
        py_src = compile_fsm.emit_python_program(compiled)
        base_path = ROOT / "examples" / "regex" / "divisible_by_3.json"

        with tempfile.TemporaryDirectory() as td:
            py_file = Path(td) / "div3_compiled.py"
            out_json = Path(td) / "div3_spliced.json"
            py_file.write_text(py_src)

            res = subprocess.run(
                [
                    str(nd_bin),
                    "patch",
                    str(py_file),
                    "--splice-into",
                    str(base_path),
                    "--slots",
                    "0,1,2,3",
                    "--zero",
                    "4",
                    "--replace-output",
                    "-o",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            spliced = json.loads(out_json.read_text())
            self.assertEqual(len(spliced["b_h"]), 5)
            # Check slot 4 is dead and 0..63 mod 3 are 100% accurate
            self.assertEqual(spliced["b_h"][4], 0.0)
            for n in range(64):
                bits = [(n >> (5 - k)) & 1 for k in range(6)]
                seq = [[1.0, 0.0] if b == 0 else [0.0, 1.0] for b in bits]
                _, logits = compile_fsm.eval_rnn_f64(spliced, seq)
                self.assertEqual(1 if logits[1] > logits[0] else 0, 1 if n % 3 == 0 else 0)


if __name__ == "__main__":
    unittest.main()
