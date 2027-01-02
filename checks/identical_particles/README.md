# Comparation of different way for identical particles

The script `compare_amplitude.py` compare different way of identical particles
in (`configs/*.yml`) based on `configs/config3.yml`.

The results are shown in the table.

| configs                | consistent with references |
| ---------------------- | -------------------------- |
| config3.yml            | as references              |
| config3_2.yml          | No                         |
| config3_3.yml          | Yes                        |
| config_covten.yml      | Yes                        |
| config3_constrains.yml | Yes                        |
| config3_cm_rotation.yml | Yes                       |
| config3_2_cm_rotation.yml | Yes                     |

`check_cm_rotation.py` additionally checks the `cm_rotation` reference with
identical particles: it matches the `center_mass` amplitude reference, and in
the polarized `config3_4` setup it is parity covariant (unlike `center_mass`).
