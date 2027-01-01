#!/usr/bin/env python
"""Checks for CP particles in J/psi -> p pbar gamma.

Verifies:
  1. cp_swap_p exchanges p and pbar momenta (parity flips spatial parts).
     CP-conjugate particles p and pbar are treated as distinct, not as
     identical particles.
  2. The CP-symmetrized intensity is invariant under the CP-swapped event
     with align_ref="cm_rotation" and with inverse_helicity_cp both True/False.
  3. Using config.get_amplitude()(data), inverse_helicity_cp=True gives the
     reference result and inverse_helicity_cp=False gives a different result
     (wrong as expected).
  4. The top-level inverse_helicity_cp option is read and changes the result.

Run from any directory:
    python checks/cp_particles/check_cp_particles.py
"""

import os
import sys

import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tf_pwa.amp import cov_ten  # noqa: F401
from tf_pwa.angle import LorentzVector as lv
from tf_pwa.cal_angle import cp_swap_p
from tf_pwa.config_loader import ConfigLoader
from tf_pwa.particle import BaseParticle


def cfg_path(name):
    return os.path.join(HERE, name)


def boosted_p4(config, n, seed):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    p = config.generate_phsp_p(n)
    p = {BaseParticle(str(k)): np.asarray(v) for k, v in p.items()}
    rng = np.random.RandomState(seed)
    boost = (rng.random((n, 3)) * 2 - 1) * 0.3
    return {k: lv.boost(v, boost) for k, v in p.items()}


def get_momentum(p4, name):
    for k, v in p4.items():
        if str(k) == name:
            return np.asarray(v)
    raise KeyError(name)


def parity_neg(p):
    out = np.asarray(p).copy()
    out[..., 1:] *= -1
    return out


def check_cp_swap(p4, dg):
    p2 = cp_swap_p(p4, dg.outs, dg.identical_particles, dg.cp_particles)
    errors = {
        "p=-pbar": np.max(
            np.abs(
                get_momentum(p2, "p") - parity_neg(get_momentum(p4, "pbar"))
            )
        ),
        "pbar=-p": np.max(
            np.abs(
                get_momentum(p2, "pbar") - parity_neg(get_momentum(p4, "p"))
            )
        ),
        "gamma=-gamma": np.max(
            np.abs(
                get_momentum(p2, "gamma")
                - parity_neg(get_momentum(p4, "gamma"))
            )
        ),
    }
    return p2, errors


def chi2_ratio(a, b):
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    return float(np.sum((a / np.mean(a) - b / np.mean(b)) ** 2))


def amp_relative_diff(a, b):
    diff = tf.reduce_max(tf.abs(a - b)).numpy()
    scale = tf.reduce_max(tf.abs(a)).numpy()
    return float(diff / scale)


def main():
    base_cfg = ConfigLoader(cfg_path("config.yml"))
    params = base_cfg.get_params()
    p4 = boosted_p4(base_cfg, 200, 0)
    base_dg = base_cfg.get_amplitude().decay_group

    ok = True
    print("base inverse_helicity_cp:", base_dg.inverse_helicity_cp)
    if base_dg.inverse_helicity_cp is not True:
        ok = False

    names = [
        ("config.yml", True),
        (os.path.join("configs", "config_center_mass.yml"), True),
        (os.path.join("configs", "config_inverse_helicity_false.yml"), False),
    ]
    densities = {}
    for name, expect_cp_amp in names:
        cfg = ConfigLoader(cfg_path(name))
        cfg.set_params(params)
        amp_model = cfg.get_amplitude()
        dg = amp_model.decay_group
        p2, errors = check_cp_swap(p4, dg)
        swap_ok = all(v < 1e-10 for v in errors.values())
        ok = ok and swap_ok
        print(
            "{:42s} cp-swap {:9s} {}".format(
                name,
                "success" if swap_ok else "failed",
                {k: float(v) for k, v in errors.items()},
            )
        )

        data1 = cfg.data.cal_angle(p4)
        data2 = cfg.data.cal_angle(p2)
        a1 = cfg.get_amplitude()(data1).numpy()
        a2 = cfg.get_amplitude()(data2).numpy()
        chi2 = chi2_ratio(a1, a2)
        inv_ok = chi2 < 1e-8
        ok = ok and inv_ok
        print(
            "{:42s} cp-density {:8s} chi2={:.3e}".format(
                name, "success" if inv_ok else "failed", chi2
            )
        )
        densities[name] = a1

    base_amp = densities["config.yml"]
    false_name = os.path.join("configs", "config_inverse_helicity_false.yml")
    amp_diff = amp_relative_diff(base_amp, densities[false_name])
    amp_diff_ok = amp_diff > 1e-3
    ok = ok and amp_diff_ok
    print(
        "inverse_helicity_cp True/False result diff={:.3e} ({})".format(
            amp_diff,
            "wrong as expected" if amp_diff_ok else "UNEXPECTED SAME",
        )
    )
    chi2_inv = chi2_ratio(densities["config.yml"], densities[false_name])
    inv_diff_ok = chi2_inv > 1e-6
    ok = ok and inv_diff_ok
    print(
        "inverse_helicity_cp True/False chi2={:.3e} ({})".format(
            chi2_inv,
            "different as expected" if inv_diff_ok else "UNEXPECTED SAME",
        )
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
