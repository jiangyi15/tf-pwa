"""Anderson acceleration for the theta' fixed-point iteration.

The iteration is ``x_{k+1} = F(x_k)`` where ``F`` is one fit.  This script
takes the state used in the last fit (``x_k``) and its result (``F(x_k)``),
stores the pair, and writes the next state using Anderson mixing over the
last few residuals ``g = F(x) - x``.

Only the floating parameters (the keys of ``fit["error"]``) are extrapolated;
fixed parameters keep their fitted values.
"""

import argparse
import json
import os

import numpy as np


def load_json(path):
    with open(path) as f:
        return json.load(f)


def dump_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def _flat(dic):
    return dic["value"] if "value" in dic else dic


def parameter_keys(state, fit):
    keys = sorted(fit.get("error", {}))
    if not keys:
        state_values = _flat(state)
        fit_values = _flat(fit)
        keys = sorted(
            k for k in fit_values if state_values.get(k) != fit_values[k]
        )
    return keys


def values(dic, keys):
    flat = _flat(dic)
    return np.array([flat[k] for k in keys], dtype=float)


def anderson_candidate(history, scales):
    """Return (alpha, candidate_f_values) or (None, None)."""
    residuals = np.array(
        [np.array(h["f"]) - np.array(h["x"]) for h in history]
    )
    f_values = np.array([h["f"] for h in history], dtype=float)

    residuals = residuals / scales
    g0 = residuals[0]
    if len(residuals) < 2:
        return None, None

    # min ||g0 + sum_i a_i (g_i - g0)||, then a_0 = 1 - sum a_i
    matrix = (residuals[1:] - g0).T
    coefficient, *_ = np.linalg.lstsq(matrix, -g0, rcond=None)
    if not np.all(np.isfinite(coefficient)):
        return None, None

    alpha = np.concatenate([[1.0 - coefficient.sum()], coefficient])
    return alpha, alpha @ f_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state", required=True, help="theta' used in the fit"
    )
    parser.add_argument("--fit", required=True, help="fit result F(theta')")
    parser.add_argument("--history", default="anderson_history.json")
    parser.add_argument("--out", default="state_next.json")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument(
        "--trust",
        type=float,
        default=3.0,
        help="max |extrapolation| in units of the last fixed-point step",
    )
    args = parser.parse_args()

    state = load_json(args.state)
    fit = load_json(args.fit)
    keys = parameter_keys(state, fit)
    x = values(state, keys)
    f = values(fit, keys)

    started = os.path.exists(args.history)
    history = []
    if started:
        history = load_json(args.history)
        if history and history[-1].get("keys") != keys:
            history = []

    # the first call only records the starting point, it is not a
    # fixed-point pair (the toy parameters are not produced by F)
    if started:
        history.append({"x": x.tolist(), "f": f.tolist(), "keys": keys})
        history = history[-(args.depth + 1) :]

    next_x = f
    message = "plain (warm-up)"
    if len(history) >= 2:
        errors = np.array(
            [max(abs(fit.get("error", {}).get(k, 0.0)), 1e-8) for k in keys]
        )
        alpha, candidate = anderson_candidate(history, errors)
        if candidate is not None:
            step = np.linalg.norm(f - x)
            extrapolation = candidate - f
            extent = np.linalg.norm(extrapolation)
            limit = args.trust * step
            if extent > limit and extent > 0:
                candidate = f + extrapolation * (limit / extent)
                message = (
                    f"anderson (trust limited {extent / step:.2f}x"
                    f" -> {args.trust}x)"
                )
            else:
                ratio = extent / step if step > 0 else 0.0
                message = (
                    f"anderson depth={len(history) - 1}"
                    f" |extrapolation|/|step|={ratio:.2f}"
                )
            next_x = candidate
        else:
            message = "plain (least squares failed)"

    out = json.loads(json.dumps(fit))
    for key, value in zip(keys, next_x):
        out["value"][key] = float(value)
    dump_json(out, args.out)
    dump_json(history, args.history)
    print(message)


if __name__ == "__main__":
    main()
