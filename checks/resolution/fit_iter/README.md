# Iterative method for resolution

See the [parent README](../README.md) for the toy model, detector model and
resolution setup. This note only describes the iterative fit itself.

## 1. Resolution formula

The probability density of the reconstructed value is

<!-- prettier-ignore -->
$$
P(m';\theta) = \int |A|^2 (m;\theta) T(m, m')\, dm
= \int |A|^2 (m;\theta) \frac{|A|^2 (m';\theta)}{|A|^2 (m';\theta)} T(m, m')\, dm.
$$

Allowing a separate parameter set $\theta'$ on the true side gives

<!-- prettier-ignore -->
$$
P(m';\theta,\theta') = \int |A|^2 (m;\theta') \frac{|A|^2 (m';\theta)}{|A|^2 (m';\theta')} T(m, m')\, dm.
$$

The negative log-likelihood is then

<!-- prettier-ignore -->
$$
- \ln L(\theta,\theta') =
\sum \ln \frac{|A|^2 (m';\theta)}{\int P(m';\theta,\theta')\, dm'}
+ \sum \ln \int \frac{|A|^2 (m;\theta')}{|A|^2 (m';\theta')} T(m, m')\, dm.
$$

The minimum in $\theta$ is the same as the original one when the constraint
$\theta = \theta'$ is imposed.

When $\theta \neq \theta'$ is allowed, an iteration can be used to find the
fixed point $\theta = \theta'$ that also satisfies
$\partial L(\theta,\theta')/\partial\theta = 0$. At each step $\theta'$ is held
fixed, so the second term does not depend on $\theta$ and can be dropped from
that fit. For large enough samples,
$\sum \ln L \rightarrow \int P(\theta_\text{true}) \ln P(m,\theta,\theta')\, dm$,
so the fixed point is the same minimum as the original likelihood; this follows
directly from differentiating the integral.

## 2. Dealing with the normalization

The normalization requires

<!-- prettier-ignore -->
$$
\int P(m';\theta,\theta')\, dm'
= \int\!\!\int |A|^2 (m;\theta') \frac{|A|^2 (m';\theta)}{|A|^2 (m';\theta')} T(m, m')\, dm\, dm'
$$

and has two common approximations.

Using signal MC,

<!-- prettier-ignore -->
$$
\int P(m';\theta,\theta')\, dm'
\approx \sum_{ (m,m') \sim |A|^2 (m;\theta') T(m, m')} \frac{1}{|A|^2 (m';\theta')} |A|^2 (m';\theta).
$$

Here the MC weight is $\frac{1}{|A|^2 (m';\theta')}$.

Using phase-space MC,

<!-- prettier-ignore -->
$$
\int P(m';\theta,\theta')\, dm'
\approx \sum_{ (m,m') \sim T(m, m')} \frac{|A|^2 (m;\theta')}{|A|^2 (m';\theta')} |A|^2 (m';\theta).
$$

Here the MC weight is $\frac{|A|^2 (m;\theta')}{|A|^2 (m';\theta')}$.

Both methods give weights that are independent of the fitted parameters.

## 3. Example workflow

The example is driven by the scripts in this directory:

| File | Purpose |
| --- | --- |
| `fit_iter.sh` | Run the fixed-point loop: update the PHSP weights, refit, save `final_params_<i>.json`. |
| `for_fit_iter.sh` | Repeat the full toy study over `fit_results/<j>/`. |
| `update_weight_iter.py` | Write `phsp_weight_iter.dat` from the current parameters. |
| `config_iter.yml` | Fit configuration using the iterated PHSP weights. |
| `plot_fit_results.py` | Plot a fitted parameter across toys. |

A single pass of the loop is

```bash
python update_weight_iter.py final_params.json
python ../../../fit.py -c config_iter.yml -i ./final_params.json
cp final_params.json final_params_<i>.json
```

`fot_fit_iter.sh` generates a toy, runs the detector simulation, runs the loop
above, and copies the result into `fit_results/<j>/` so the spread over toys can
be studied.

Fit result from one test:

| Parameter | Input | Output | Toy spread (std) |
| --------- | ----- | ------ | ---------------- |
| mass (MeV)  | 1800 | $1816.9 \pm 3.6$ | 13 |
| width (MeV) | 100  | $125.9 \pm 6.4$  | 25 |

The fitted uncertainties are much smaller than the spread observed across toys,
which is the effect noted in the limitations below.

## 4. Limitations

1. With a finite sample, the result differs from the original (non-iterated) fit.
2. The fixed-point iteration may be unstable and slow to converge.
3. The uncertainties do not include the effect of $\theta'$; this requires a
   separate systematic uncertainty on the fixed $\theta'$.
