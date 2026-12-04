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

At $\theta=\theta'$ the likelihood reduces to the original one, so the
$\theta$-minimum is the original minimum. When $\theta\neq\theta'$ is allowed,
we can use an iteration method to find the fixed point of $\theta=\theta'$ and
$\partial L/\partial\theta=0$. In the large-sample limit
$\sum\ln L\rightarrow\int P_\text{true}\ln P(m;\theta,\theta')\,dm$, and the
fixed point is the same minimum as the original likelihood; this follows by
differentiating the integral. Because the fit holds $\theta'$ fixed, the
second term does not depend on $\theta$ and can be dropped for any sample
size.

### Large-sample limit

For $N_\text{data}\to\infty$ the NLL per event converges to

<!-- prettier-ignore -->
$$
E(\theta,\theta') =
\int P_\text{true}(m')\,
\ln\frac{N(\theta,\theta')}{P(m';\theta,\theta')}\,dm'
$$

(up to a constant), where $P(m';\theta,\theta')$ is the extended density and
$N=\int P\,dm'$. At $\theta=\theta'=\theta_\text{true}$ the model reproduces
the truth, $P=P_\text{true}$ and $N=1$, so
$E=-\int P_\text{true}\ln P_\text{true}$, the minimum. Differentiating,

<!-- prettier-ignore -->
$$
\partial_\theta E = \frac{\partial_\theta N}{N}
- \int P_\text{true}\,\partial_\theta\ln P\,dm',
$$

<!-- prettier-ignore -->
$$
\partial_{\theta'} E = \frac{\partial_{\theta'} N}{N}
- \int P_\text{true}\,\partial_{\theta'}\ln P\,dm'.
$$

The first is the fixed-point condition. For the second, $N=\int P\,dm'$ gives
$\partial_{\theta'}N=\int\partial_{\theta'}P\,dm'$; at the solution this equals
$\int P_\text{true}\,\partial_{\theta'}\ln P\,dm'$, so
$\partial_{\theta'}E=0$. The normalisation derivative cancels the explicit
$\theta'$ term, and the fixed point coincides with the true minimum in the
large-sample limit.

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
| `anderson_iter.py` | Anderson acceleration of the $\theta'$ fixed point. |
| `config_iter.yml` | Fit configuration using the iterated PHSP weights. |
| `plot_fit_results.py` | Plot a fitted parameter across toys. |

A single pass of the default (Anderson) loop is

```bash
python update_weight_iter.py state.json
python ../../../fit.py -c config_iter.yml -i ./state.json
cp final_params.json final_params_<i>.json
python anderson_iter.py --state state.json --fit final_params.json \
    --history anderson_history.json --out state_next.json
mv state_next.json state.json
```

Set `METHOD=plain` for the plain fixed-point iteration; the default is
Anderson.

### Anderson acceleration

Let $x_k=\theta'$ and $F(x_k)=\theta$ be one fit, with residual
$g_k=F(x_k)-x_k$. Anderson combines the last $m+1$ results,

<!-- prettier-ignore -->
$$
x_{k+1}=\sum_i \alpha_i F(x_{k-m+i}),
\qquad
\min_{\sum_i\alpha_i=1}\Bigl\|\sum_i \alpha_i g_{k-m+i}\Bigr\|,
$$

with $m=2$ by default and a trust region that limits the extrapolation to a
few times the last fixed-point step.

`for_fit_iter.sh` generates a toy, runs the detector simulation, runs the loop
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
