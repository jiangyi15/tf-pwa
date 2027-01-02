# CP particles checks

Test process: \(J/\psi \to p \bar p \gamma\), with `cp_particles: [[p, pbar]]`
and `align_ref: cm_rotation`.

`config.yml` uses the `cm_rotation` reference and sets
`inverse_helicity_cp: True` on the top particle. Additional configs compare:

| config | purpose |
| ------ | ------- |
| `configs/config_center_mass.yml` | `align_ref: center_mass` reference |
| `configs/config_inverse_helicity_false.yml` | `inverse_helicity_cp: False` |

Run:

```bash
python checks/cp_particles/check_cp_particles.py
```

Here \(p\) and \(\bar p\) are CP-conjugate particles, not identical particles.
The check verifies that `cp_swap_p` actually swaps the CP-conjugate momenta
\(p \leftrightarrow \bar p\) (they are negated in space) and that the
CP-symmetrized result is invariant under the CP-transformed event. Using
`config.get_amplitude()(data)`, `inverse_helicity_cp: True` gives the
reference result, while `inverse_helicity_cp: False` gives a different result
and is reported as **wrong as expected**.
