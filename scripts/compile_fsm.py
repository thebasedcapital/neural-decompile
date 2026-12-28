#!/usr/bin/env python3
"""Exact deterministic Moore-FSM-to-ReLU-RNN compiler and zero-overhead weight splicer.

Compiles a deterministic Moore FSM with one-hot inputs into an exact 1-step ReLU RNN
whose weights and biases lie strictly in {-1, 0, +1} (exact f64 == i64 arithmetic bridge),
with zero gradient descent and zero extra parameters when spliced into an existing RNN's
hidden slots.

Key construction (implicit initial state q0 = all-zeros hidden vector):
  - For each transition (s, a) -> s' with s' != q0, allocate one neuron representing
    that transition.
  - Because h = 0 initially, the RNN starts in q0 with zero initialization overhead.
  - Non-initial state s != q0 is active iff sum_{n in in_neurons(s)} h[n] == 1.
  - Initial state q0 is active iff sum_{all n} h[n] == 0.
  - Transition neuron n for (s, a) -> s':
      * If s == q0: ReLU(x[a] - sum_{all m} h[m])
      * If s != q0: ReLU(sum_{m in in_neurons(s)} h[m] + x[a] - 1)
  - Because at most one neuron is 1 at every step and all inputs are one-hot,
    every pre-activation is an exact integer in [-1, +1], so ReLU outputs exact {0, 1}.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class MooreFSM:
    """Deterministic Moore finite-state machine."""

    num_states: int
    input_dim: int
    initial_state: int
    transitions: Dict[Tuple[int, int], int]
    accept_states: Sequence[int]


def divisible_by_3_fsm() -> MooreFSM:
    """Binary MSB-first divisible-by-3 Moore FSM (3 states, 2 one-hot inputs)."""
    transitions = {
        (0, 0): 0,
        (0, 1): 1,
        (1, 0): 2,
        (1, 1): 0,
        (2, 0): 1,
        (2, 1): 2,
    }
    return MooreFSM(
        num_states=3,
        input_dim=2,
        initial_state=0,
        transitions=transitions,
        accept_states=(0,),
    )


def compile_moore_fsm(fsm: MooreFSM) -> dict:
    """Compile a MooreFSM into exact {-1, 0, +1} ReLU RNN weight matrices (JSON dict).

    Returns a dict with keys: W_hh, W_hx, b_h, W_y, b_y.
    """
    q0 = fsm.initial_state
    # Allocate one neuron per transition whose target state != q0
    active_transitions: List[Tuple[int, int, int]] = []
    for (s, a), sp in sorted(fsm.transitions.items()):
        if sp != q0:
            active_transitions.append((s, a, sp))

    H = len(active_transitions)
    M = fsm.input_dim
    # Group neuron indices by their target state sp
    state_neurons: Dict[int, List[int]] = {s: [] for s in range(fsm.num_states)}
    for idx, (_s, _a, sp) in enumerate(active_transitions):
        state_neurons[sp].append(idx)

    W_hh = [[0.0 for _ in range(H)] for _ in range(H)]
    W_hx = [[0.0 for _ in range(M)] for _ in range(H)]
    b_h = [0.0 for _ in range(H)]

    for idx, (s, a, _sp) in enumerate(active_transitions):
        W_hx[idx][a] = 1.0
        if s == q0:
            # Active iff all neurons are 0 and x[a] == 1
            for m in range(H):
                W_hh[idx][m] = -1.0
            b_h[idx] = 0.0
        else:
            # Active iff state s is active (sum of its incoming neurons == 1) and x[a] == 1
            for m in state_neurons[s]:
                W_hh[idx][m] = 1.0
            b_h[idx] = -1.0

    # Binary classification logits: logit[0] = reject, logit[1] = accept
    accept_set = set(fsm.accept_states)
    w_accept = [0.0 for _ in range(H)]
    b_accept = 0.0
    if q0 in accept_set:
        # accept = 1 - sum_{s not in accept} I[s]
        b_accept = 1.0
        for s in range(fsm.num_states):
            if s != q0 and s not in accept_set:
                for m in state_neurons[s]:
                    w_accept[m] = -1.0
    else:
        for s in accept_set:
            for m in state_neurons[s]:
                w_accept[m] = 1.0

    w_reject = [-v for v in w_accept]
    b_reject = 1.0 - b_accept

    return {
        "W_hh": W_hh,
        "W_hx": W_hx,
        "b_h": b_h,
        "W_y": [w_reject, w_accept],
        "b_y": [b_reject, b_accept],
    }




def compile_divisible_by_3_padded() -> dict:
    """Exact 5-neuron {-1, 0, +1} ReLU RNN for divisible-by-3 with [0,0] HOLD-padding invariance.

    Fits directly into examples/regex/divisible_by_3.json (H=5) with 0 extra parameters:
      h[0]: (state=0, bit=1) -> state 1: ReLU(x[1] - h[0] - h[1] - h[2] - h[3] - h[4])
      h[1]: (state=1, PAD)   -> state 1: ReLU(h[0] + h[1] + h[3] - x[0] - x[1])
      h[2]: (state=1, bit=0) -> state 2: ReLU(h[0] + h[1] + h[3] + x[0] - 1)
      h[3]: (state=2, bit=0) -> state 1: ReLU(h[2] + h[4] + x[0] - 1)
      h[4]: (state=2, 1|PAD) -> state 2: ReLU(h[2] + h[4] - x[0])
    """
    return {
        "W_hh": [
            [-1.0, -1.0, -1.0, -1.0, -1.0],
            [1.0, 1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 1.0],
        ],
        "W_hx": [
            [0.0, 1.0],
            [-1.0, -1.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [-1.0, 0.0],
        ],
        "b_h": [0.0, 0.0, -1.0, -1.0, 0.0],
        "W_y": [
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0, -1.0, -1.0],
        ],
        "b_y": [0.0, 1.0],
    }


def eval_rnn_f64(weights: dict, seq: Sequence[Sequence[float]]) -> Tuple[List[float], List[float]]:
    """Run ReLU RNN forward pass in float64 and return (final_h, logits)."""
    W_hh = weights["W_hh"]
    W_hx = weights["W_hx"]
    b_h = weights["b_h"]
    W_y = weights["W_y"]
    b_y = weights["b_y"]
    H = len(b_h)
    h = [0.0] * H
    for x in seq:
        h_new = [0.0] * H
        for i in range(H):
            acc = b_h[i]
            for j in range(H):
                acc += W_hh[i][j] * h[j]
            for k, xk in enumerate(x):
                acc += W_hx[i][k] * xk
            h_new[i] = acc if acc > 0.0 else 0.0
        h = h_new
    logits = [
        b_y[o] + sum(W_y[o][j] * h[j] for j in range(H))
        for o in range(len(b_y))
    ]
    return h, logits


def eval_rnn_i64(weights: dict, seq: Sequence[Sequence[int]]) -> Tuple[List[int], List[int]]:
    """Run exact integer ReLU RNN forward pass (verifying exact f64 == i64 bridge)."""
    W_hh = [[int(round(v)) for v in row] for row in weights["W_hh"]]
    W_hx = [[int(round(v)) for v in row] for row in weights["W_hx"]]
    b_h = [int(round(v)) for v in weights["b_h"]]
    W_y = [[int(round(v)) for v in row] for row in weights["W_y"]]
    b_y = [int(round(v)) for v in weights["b_y"]]
    H = len(b_h)
    h = [0] * H
    for x in seq:
        h_new = [0] * H
        for i in range(H):
            acc = b_h[i]
            for j in range(H):
                acc += W_hh[i][j] * h[j]
            for k, xk in enumerate(x):
                acc += W_hx[i][k] * int(xk)
            h_new[i] = acc if acc > 0 else 0
        h = h_new
    logits = [
        b_y[o] + sum(W_y[o][j] * h[j] for j in range(H))
        for o in range(len(b_y))
    ]
    return h, logits


def emit_python_program(weights: dict) -> str:
    """Emit `nd patch`-compatible Python source for the compiled ReLU RNN."""
    W_hh = weights["W_hh"]
    W_hx = weights["W_hx"]
    b_h = weights["b_h"]
    W_y = weights["W_y"]
    b_y = weights["b_y"]
    H = len(b_h)
    M = len(W_hx[0]) if H > 0 else 0
    K = len(b_y)

    lines = [
        f"# Compiled Moore-FSM ReLU RNN (exact {{-1, 0, +1}} weights)",
        f"# Hidden dim: {H}, Input dim: {M}, Output dim: {K}",
        "def forward(input_sequence):",
        f"    h = [0.0] * {H}",
        "    for x in input_sequence:",
    ]
    for i in range(H):
        terms: List[str] = []
        for j, v in enumerate(W_hh[i]):
            if v != 0.0:
                terms.append(f"{int(v) if float(v).is_integer() else v}*h[{j}]")
        for k, v in enumerate(W_hx[i]):
            if v != 0.0:
                terms.append(f"{int(v) if float(v).is_integer() else v}*x[{k}]")
        if b_h[i] != 0.0:
            terms.append(f"{int(b_h[i]) if float(b_h[i]).is_integer() else b_h[i]}")
        if not terms:
            lines.append(f"        h{i} = 0")
        else:
            lines.append(f"        h{i} = max(0, {' + '.join(terms)})")
    lines.append(f"        h = [{', '.join(f'h{i}' for i in range(H))}]")
    lines.append("    logits = []")
    for o in range(K):
        terms = []
        for j, v in enumerate(W_y[o]):
            if v != 0.0:
                terms.append(f"{int(v) if float(v).is_integer() else v}*h[{j}]")
        if b_y[o] != 0.0 or not terms:
            terms.append(f"{int(b_y[o]) if float(b_y[o]).is_integer() else b_y[o]}")
        lines.append(f"    logits.append({' + '.join(terms)})")
    lines.append("    return logits")
    return "\n".join(lines) + "\n"


def splice_into_base(
    base: dict,
    compiled: dict,
    slots: Sequence[int],
    zero_slots: Sequence[int] = (),
    replace_output: bool = True,
) -> dict:
    """Zero-extra-parameter in-place splice of `compiled` into `base`'s hidden `slots`."""
    H_base = len(base["b_h"])
    H_patch = len(compiled["b_h"])
    if len(slots) != H_patch or len(set(slots)) != H_patch:
        raise ValueError(f"Expected {H_patch} unique slots, got {slots}")

    out = {
        "W_hh": [list(row) for row in base["W_hh"]],
        "W_hx": [list(row) for row in base["W_hx"]],
        "b_h": list(base["b_h"]),
        "W_y": [list(row) for row in base["W_y"]],
        "b_y": list(base["b_y"]),
    }

    for z in zero_slots:
        for j in range(H_base):
            out["W_hh"][z][j] = 0.0
            out["W_hh"][j][z] = 0.0
        out["W_hx"][z] = [0.0] * len(out["W_hx"][z])
        out["b_h"][z] = 0.0
        for o in range(len(out["W_y"])):
            out["W_y"][o][z] = 0.0

    # Zero cross-edges into/out of spliced slots
    for dst in slots:
        for j in range(H_base):
            out["W_hh"][dst][j] = 0.0
            out["W_hh"][j][dst] = 0.0

    for li, dst_i in enumerate(slots):
        for lj, dst_j in enumerate(slots):
            out["W_hh"][dst_i][dst_j] = compiled["W_hh"][li][lj]
        out["W_hx"][dst_i] = list(compiled["W_hx"][li])
        out["b_h"][dst_i] = compiled["b_h"][li]

    if replace_output:
        for o in range(len(out["W_y"])):
            out["W_y"][o] = [0.0] * H_base
            for li, dst_i in enumerate(slots):
                out["W_y"][o][dst_i] = compiled["W_y"][o][li]
        out["b_y"] = list(compiled["b_y"])
    else:
        for o in range(len(out["W_y"])):
            for li, dst_i in enumerate(slots):
                out["W_y"][o][dst_i] = compiled["W_y"][o][li]

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Moore FSM to exact {-1,0,+1} ReLU RNN")
    parser.add_argument("--task", choices=["divisible_by_3"], default="divisible_by_3")
    parser.add_argument("--emit-py", type=Path, default=None, help="Write nd-patchable Python program")
    parser.add_argument("--out-json", type=Path, default=None, help="Write weight JSON")
    parser.add_argument("--splice-into", type=Path, default=None, help="Optional base weight JSON to splice into")
    parser.add_argument("--slots", type=str, default="0,1,2,3", help="Comma-separated destination slots")
    parser.add_argument("--zero", type=str, default="", help="Comma-separated slots to zero")
    args = parser.parse_args()

    compiled = compile_moore_fsm(divisible_by_3_fsm())
    result = compiled
    if args.splice_into is not None:
        base = json.loads(args.splice_into.read_text())
        slots = [int(s) for s in args.slots.split(",") if s.strip()]
        zero_slots = [int(s) for s in args.zero.split(",") if s.strip()]
        result = splice_into_base(base, compiled, slots=slots, zero_slots=zero_slots, replace_output=True)

    if args.emit_py is not None:
        args.emit_py.write_text(emit_python_program(compiled))
    if args.out_json is not None:
        args.out_json.write_text(json.dumps(result, indent=2) + "\n")
    if args.emit_py is None and args.out_json is None:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
