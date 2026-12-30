# Clustered weighting: the design effect

This document answers one question: **given a dataset whose residuals are
correlated within observing nights, does splitting the uncertainty into a random
and a systematic component change the fit, or is a single sigma per observation
enough?** The answer is a single number computed from two tables the pipeline
already produces.

## 1. Setting and notation

A dataset consists of $M$ observing nights. Night $j$ contains $k_j$
observations. The total number of observations is

$$
N=\sum_{j=1}^{M} k_j .
$$

Each observation is modelled as a common location $\mu$ plus a night-specific
offset plus independent noise:

$$
x_{ji} = \mu + \eta_j + \varepsilon_{ji},
\qquad
\eta_j \sim \mathcal{N}\!\left(0,\sigma_{\text{sys}}^2\right),
\qquad
\varepsilon_{ji} \sim \mathcal{N}\!\left(0,\sigma_{\text{rand}}^2\right),
$$

with every $\eta_j$ and $\varepsilon_{ji}$ drawn independently. The night offset
$\eta_j$ is drawn **once per night** and shared by all $k_j$ observations in it;
that is what makes them correlated.

| Symbol | Meaning | Type |
|---|---|---|
| $M$ | number of observing nights | integer |
| $k_j$ | number of observations in night $j$ | integer |
| $N$ | total number of observations | integer |
| $\mu$ | common location the fit estimates | scalar |
| $\eta_j$ | systematic offset of night $j$ | random variable |
| $\varepsilon_{ji}$ | random error of observation $i$ in night $j$ | random variable |
| $\sigma_{\text{rand}}$ | within-night standard deviation | scalar |
| $\sigma_{\text{sys}}$ | night-to-night standard deviation | scalar |
| $\rho$ | intraclass correlation | scalar |
| $D$ | design effect | scalar |
| $n_{\text{eff}}$ | effective independent measurements per night | scalar |

The two tables supply $\sigma_{\text{rand}}$ and $\sigma_{\text{sys}}$ directly:

- `transit_error_components_ground_based` reports, per dataset and per axis,
  the **random** component as the pooled within-night root-mean-square about each
  night's own mean, and the **systematic** component as the sample standard
  deviation of the night means.
- `observation_nights` reports $N$ and $M$ per dataset, hence $k=N/M$.

## 2. The covariance of one night

Write the $k$ observations of one night as the vector $\mathbf{x}$. Its
covariance follows from the model above:

$$
\mathbf{C}
= \sigma_{\text{rand}}^2 \mathbf{I}_k
+ \sigma_{\text{sys}}^2 \mathbf{1}_k \mathbf{1}_k^{\top},
$$

where $\mathbf{I}_k$ is the $k\times k$ identity and $\mathbf{1}_k$ the vector of
ones. The first term is diagonal: independent noise. The second is a rank-one
matrix of ones: one offset shared by every observation in the night. Every
off-diagonal entry equals $\sigma_{\text{sys}}^2$, so every pair of observations
in the night is correlated.

The **intraclass correlation** is the fraction of the total variance that is
shared:

$$
\rho
= \frac{\sigma_{\text{sys}}^2}{\sigma_{\text{rand}}^2+\sigma_{\text{sys}}^2}.
$$

It lies in $[0,1]$. At $\rho=0$ the observations are independent; at $\rho=1$
they are perfectly correlated and the night carries one number, not $k$.

## 3. The information in one night

The fit estimates $\mu$ from the night's observations. The Fisher information
about $\mu$ is

$$
I_{\text{true}}
= \mathbf{1}_k^{\top}\mathbf{C}^{-1}\mathbf{1}_k .
$$

The inverse of $\mathbf{C}$ follows from the Sherman–Morrison formula, since
$\mathbf{C}$ is a scaled identity plus a rank-one update:

$$
\mathbf{C}^{-1}
= \frac{1}{\sigma_{\text{rand}}^2}
\left[
\mathbf{I}_k
- \frac{\sigma_{\text{sys}}^2}{\sigma_{\text{rand}}^2+k\,\sigma_{\text{sys}}^2}
\mathbf{1}_k\mathbf{1}_k^{\top}
\right].
$$

Substituting and using $\mathbf{1}_k^{\top}\mathbf{I}_k\mathbf{1}_k=k$ and
$\mathbf{1}_k^{\top}\mathbf{1}_k\mathbf{1}_k^{\top}\mathbf{1}_k=k^2$:

$$
I_{\text{true}}
= \frac{k}{\sigma_{\text{rand}}^2+k\,\sigma_{\text{sys}}^2}.
$$

Now compare this with what a **diagonal** scheme claims. A diagonal scheme
assigns each observation the marginal variance $\sigma_{\text{rand}}^2+
\sigma_{\text{sys}}^2$ and treats the observations as independent, so it claims

$$
I_{\text{diag}}
= \frac{k}{\sigma_{\text{rand}}^2+\sigma_{\text{sys}}^2}.
$$

The ratio of the claimed information to the true information is the **design
effect**:

$$
D
= \frac{I_{\text{diag}}}{I_{\text{true}}}
= \frac{\sigma_{\text{rand}}^2+k\,\sigma_{\text{sys}}^2}
       {\sigma_{\text{rand}}^2+\sigma_{\text{sys}}^2}
= 1+(k-1)\rho .
$$

This is the central result. $D$ is the factor by which a diagonal scheme
overstates the information in one night. Equivalently, the night carries

$$
n_{\text{eff}} = \frac{k}{D}
= \frac{k\left(\sigma_{\text{rand}}^2+\sigma_{\text{sys}}^2\right)}
       {\sigma_{\text{rand}}^2+k\,\sigma_{\text{sys}}^2}
$$

independent measurements rather than $k$.

### The two limits

The behaviour at the ends of the range is what makes $D$ interpretable, and both
limits are checked by substitution:

- As $\sigma_{\text{sys}}\to 0$, $\rho\to 0$ and $D\to 1$, so
  $n_{\text{eff}}\to k$. The observations are independent and a diagonal scheme
  is correct.
- As $\sigma_{\text{sys}}\to\infty$, $\rho\to 1$ and $D\to k$, so
  $n_{\text{eff}}\to 1$. The night carries a single measurement and a diagonal
  scheme overstates its information $k$-fold.

For $k=8$ and $\sigma_{\text{rand}}=1$, the intermediate values are:

| $\sigma_{\text{sys}}$ | $\rho$ | $D$ | $n_{\text{eff}}$ |
|---|---|---|---|
| $0$ | $0.000$ | $1.000$ | $8.000$ |
| $0.1$ | $0.010$ | $1.069$ | $7.482$ |
| $1$ | $0.500$ | $4.500$ | $1.778$ |
| $10$ | $0.990$ | $7.931$ | $1.009$ |
| $\infty$ | $1.000$ | $8.000$ | $1.000$ |

## 4. What the design effect predicts

Three consequences follow, and each is a quantity the pipeline already measures.

### 4.1 The formal error is too small by $\sqrt{D}$

The variance of the estimate of $\mu$ is the inverse information. A diagonal
scheme reports $1/I_{\text{diag}}$ where the truth is $1/I_{\text{true}}$, so its
reported standard deviation is too small by

$$
\frac{\sigma_{\text{reported}}}{\sigma_{\text{true}}}
= \sqrt{\frac{I_{\text{true}}}{I_{\text{diag}}}}
= \frac{1}{\sqrt{D}} .
$$

This is the quantity the true-to-formal error ratio measures. A ratio of
$\sqrt{D}$ is the signature of a diagonal scheme applied to clustered data.

### 4.2 The reduced chi-squared is blind to the correlation

If the diagonal scheme uses the correct **marginal** variance
$\sigma_{\text{rand}}^2+\sigma_{\text{sys}}^2$, then each squared normalised
residual has expectation one, so

$$
\mathbb{E}\!\left[\chi^2\right] = 2N
\quad\text{and}\quad
\mathbb{E}\!\left[\chi^2_\nu\right] = 1 .
$$

The reduced chi-squared therefore **passes** even though the weights are wrong.
This is the trap: the statistic that is normally used to validate a weighting
scheme cannot detect this error, because the error is in the correlation
structure and not in the marginal scale.

### 4.3 The Ljung–Box statistic is not blind

The correlation is visible in the ordering of the residuals. Within a night the
residuals share $\eta_j$, so consecutive residuals are positively correlated.
The Ljung–Box statistic on the marginal-normalised residuals detects this and
rejects.

A simulation of the model above with $M=200$ nights, $k=8$,
$\sigma_{\text{rand}}=1$, $\sigma_{\text{sys}}=1.5$ ($\rho=0.692$, $D=5.85$)
confirms both statements. Over 20000 replicates, with 20 lags and a 5% critical
value of $31.4$:

| Scheme | mean $\chi^2_\nu$ | median Ljung–Box $Q$ | fraction rejecting at 5% |
|---|---|---|---|
| diagonal, marginal variance | $0.999$ | $1694$ | $1.000$ |
| full covariance, whitened | $1.000$ | $19.3$ | $0.053$ |

The diagonal scheme passes the chi-squared test and fails the Ljung–Box test on
every replicate. The full-covariance scheme passes both. **The pair of tests, not
either alone, decides whether the component scheme is needed.**

### 4.4 A descaled diagonal scheme over-corrects

A common remedy is to inflate the sigma by a factor $f$ chosen to absorb the
correlation. If the scheme assigns $f\left(\sigma_{\text{rand}}^2+
\sigma_{\text{sys}}^2\right)^{1/2}$ to every observation, then

$$
\mathbb{E}\!\left[\chi^2_\nu\right] = \frac{1}{f^2} .
$$

Two choices appear in the pipeline. Descaling by $\sqrt{k}$ — the per-timeframe
scheme — assumes $\rho=1$ and gives $f^2=k$. Descaling by $k^{1/4}$ — the hybrid
geometric scheme — is the geometric mean of the per-file and per-timeframe
weights and gives $f^2=\sqrt{k}$. Both over-correct whenever $\rho<1$, and the
correct factor is $f^2=D$, which depends on $\rho$ and not on $k$ alone.

## 5. Worked example: the ground-based collection

The two tables give, for each of the 22 ground-based datasets, $N$, $M$,
$\sigma_{\text{rand}}$ and $\sigma_{\text{sys}}$. Two datasets are excluded
because $k\le 1$: `Stone (2000)` and the 116-observation `Stone & Harris (2000)`
set have one observation per night, so the within-night scatter is undefined and
the decomposition cannot be formed. The remaining 20 datasets hold
$N=12376$ observations over $M=1356$ nights.

### 5.1 Correcting the systematic term for sampling noise

The tabulated systematic component is the standard deviation of the night means.
A night mean is not the night's true offset: it also carries the average of $k$
random errors, whose variance is $\sigma_{\text{rand}}^2/k$. Hence

$$
\mathbb{E}\!\left[s_{\text{tab}}^2\right]
= \sigma_{\text{sys}}^2 + \frac{\sigma_{\text{rand}}^2}{k},
$$

so the unbiased estimate is

$$
\hat{\sigma}_{\text{sys}}^2
= \max\!\left(s_{\text{tab}}^2-\frac{\sigma_{\text{rand}}^2}{k},\,0\right).
$$

A simulation with $\sigma_{\text{rand}}=1$, $\sigma_{\text{sys}}=1.5$, $k=8$ over
one million nights gives $\mathbb{E}[s_{\text{tab}}^2]=2.377$ against the
predicted $2.375$, and the corrected value $2.252$ against the true $2.250$. The
correction matters only where $k$ is small; for the ground-based sample it moves
the $N$-weighted mean $\rho$ from $0.415$ to $0.387$.

### 5.2 The per-dataset design effect

With $\hat{\sigma}_{\text{sys}}$ from §5.1, $\rho$ and $D$ follow from §2 and §3.
The datasets are listed in decreasing $D$:

| Dataset | $N$ | $M$ | $k$ | $\sigma_{\text{rand}}$ | $\sigma_{\text{sys}}$ | $\rho$ | $D$ | $n_{\text{eff}}$ |
|---|---|---|---|---|---|---|---|---|
| Qiao et al. (2007) | 943 | 20 | 47.2 | 0.038 | 0.039 | 0.509 | 24.5 | 1.93 |
| Yan et al. (2024) | 1918 | 34 | 56.4 | 0.024 | 0.021 | 0.417 | 24.1 | 2.34 |
| Veiga & Vieira Martins (1998) | 759 | 35 | 21.7 | 0.053 | 0.170 | 0.912 | 19.9 | 1.09 |
| Yan et al. (2020) | 1006 | 22 | 45.7 | 0.035 | 0.026 | 0.341 | 16.2 | 2.82 |
| Yan et al. (2021) | 1135 | 13 | 87.3 | 0.027 | 0.013 | 0.175 | 16.1 | 5.44 |
| Zhang et al. (2021) | 2299 | 51 | 45.1 | 0.042 | 0.030 | 0.326 | 15.4 | 2.93 |
| Zhang et al. (2022) | 604 | 14 | 43.1 | 0.038 | 0.024 | 0.269 | 12.3 | 3.50 |
| Qiao et al. (2014) | 1095 | 39 | 28.1 | 0.057 | 0.043 | 0.348 | 10.4 | 2.69 |
| Veiga et al. (1996) | 423 | 30 | 14.1 | 0.078 | 0.099 | 0.606 | 8.94 | 1.58 |
| Wang et al. (2017) | 755 | 15 | 50.3 | 0.011 | 0.005 | 0.138 | 7.79 | 6.46 |
| Vieira Martins et al. (2004) | 65 | 4 | 16.25 | 0.102 | 0.095 | 0.443 | 7.76 | 2.09 |
| Table Mountain Obs. (2012) | 200 | 82 | 2.44 | 0.020 | 0.053 | 0.875 | 2.26 | 1.08 |
| Walker & Harrington (1988) | 56 | 15 | 3.73 | 0.016 | 0.017 | 0.449 | 2.23 | 1.68 |
| Yu et al. (2019) | 34 | 3 | 11.3 | 0.057 | 0.026 | 0.106 | 2.10 | 5.41 |
| Walker et al. (1978) | 28 | 9 | 3.11 | 0.061 | 0.068 | 0.479 | 2.01 | 1.55 |
| Observers (1990) | 5 | 2 | 2.50 | 0.047 | 0.065 | 0.603 | 1.90 | 1.31 |
| Harrington & Walker (1984) | 114 | 38 | 3.00 | 0.044 | 0.036 | 0.243 | 1.49 | 2.02 |
| Yizhakevych et al. (2016) | 9 | 5 | 1.80 | 0.393 | 0.546 | 0.578 | 1.46 | 1.23 |
| Stone & Harris (2000) | 874 | 872 | 1.00 | 0.109 | 0.140 | 0.397 | 1.00 | 1.00 |
| Chanturia & Kisseleva (2006) | 54 | 53 | 1.02 | 0.641 | 0.418 | 0.000 | 1.00 | 1.02 |

The two datasets at $D=1$ are the ones with one observation per night: with
$k\approx 1$ there is nothing to correlate, and a diagonal scheme is correct for
them. Every other dataset has $D>1$.

### 5.3 The pooled verdict

Pooling over the 20 decomposable datasets, the effective number of independent
measurements is

$$
N_{\text{eff}} = \sum_{j} \frac{N_j}{D_j} = 1902,
$$

against $N=12376$ nominal observations. The pooled design effect is

$$
D_{\text{pooled}} = \frac{N}{N_{\text{eff}}} = 6.51,
\qquad
\sqrt{D_{\text{pooled}}} = 2.55 .
$$

Only $15.4\%$ of the nominal information is real. The $N$-weighted mean of the
per-dataset $D$ is $14.96$ and the median is $7.77$; the range is $1.00$ to
$24.5$. Fifteen of the twenty datasets, holding $91\%$ of the observations, have
$D>2$; eleven, holding $89\%$, have $D>5$.

### 5.4 The prediction against the measured fits

The pipeline has already run three ground-based weighting schemes. Each assigns a
sigma that is the marginal sigma times a factor $f$, so §4.4 predicts
$\chi^2_\nu=1/f^2$ averaged over the observations:

| Scheme | $f$ | predicted $\chi^2_\nu$ | measured $\chi^2_\nu$ |
|---|---|---|---|
| Per file (`id`) | $1$ | $1.000$ | $0.996$ |
| Per timeframe (`timeframe`) | $\sqrt{k}$ | $0.110$ | $0.125$ |
| Scaled hybrid geometric (`hybrid_geometric_v2`) | $k^{1/4}$ | $0.233$ | $0.100$ |

The per-file prediction is confirmed to three digits. The two descaled schemes
are predicted to over-correct, and both do. The hybrid's measured value is below
its prediction because the geometric mean of two weights is not exactly the
$k^{1/4}$ scaling when the per-file sigma varies between datasets; the direction
and the order of magnitude are what the design effect predicts.

The measured Ljung–Box statistics tell the same story. With 20 lags the 5%
critical value is $31.4$, and all three schemes are far above it:

| Scheme | Ljung–Box $Q$ |
|---|---|
| Per file | $37260$ |
| Per timeframe | $3058$ |
| Scaled hybrid geometric | $4544$ |

Every scheme leaves the within-night correlation in the residuals, which is
exactly what §4.3 says a diagonal scheme must do.

## 6. The decision rule

The design effect turns the question into a threshold on a computed number.

**Compute $D$ per dataset from the two tables.** If $D\approx 1$ for every
dataset, the observations are effectively independent, a diagonal scheme is
correct, and the component scheme adds a full weight matrix for no gain.

**If $D\gg 1$ for the datasets that dominate the fit, the component scheme is
required.** The threshold is not arbitrary: $D$ is the factor by which the
diagonal scheme's formal errors are too small, so a dataset with $D=4$ has
formal errors understated by a factor of two. A useful working rule is to require
the component scheme wherever $D$ exceeds the tolerance the study sets on the
formal-error ratio, squared.

**Confirm with the pair of tests.** A component scheme is doing its job when
$\chi^2_\nu\approx 1$ **and** the Ljung–Box statistic is consistent with white
noise. A diagonal scheme that passes chi-squared but fails Ljung–Box is the
signature of unmodelled correlation, and no choice of diagonal sigma can fix it:
inflating the sigma to pass chi-squared leaves the correlation untouched.

### 6.1 The rule applied to the three collections

The same computation on the other two collections, using the components the
final ephemeris already configures. For a single collection with one $k$ and one
$\rho$, $D=1+(k-1)\rho$ applies directly:

| Collection | $k$ | $\rho$ | $D$ | Verdict |
|---|---|---|---|---|
| Voyager 2, RA | $4.07$ | $0.917$ | $3.81$ | component scheme required |
| Voyager 2, Dec | $4.07$ | $0.670$ | $3.06$ | component scheme required |
| Gaia, along-scan | $15.6$ | $0.999$ | $15.5$ | component scheme required |
| Gaia, across-scan | $15.6$ | $0.449$ | $7.5$ | component scheme required |

The ground-based collection is not one $k$ and one $\rho$: it is 20 datasets with
different cadences and different error budgets. $D$ is nonlinear in $k$, so the
pooled value is not $1+(\bar{k}-1)\bar{\rho}$ — that expression gives $4.15$ from
$\bar{k}=9.13$ and $\bar{\rho}=0.387$, which is not the pooled design effect. The
pooled value is the information-weighted one from §5.3, $D_{\text{pooled}}=6.51$,
and the per-dataset values in §5.2 are what the rule is applied to.

The Voyager 2 study is the empirical confirmation. It is the one collection where
both a diagonal and a component scheme were fitted, and the component scheme is
the only one whose $\chi^2_\nu$ is of order one:

| Voyager 2 scheme | $\chi^2_\nu$ | Ljung–Box $Q$ | Ljung–Box $p$ |
|---|---|---|---|
| Per file | $0.576$ | $173.2$ | $2.1\times10^{-26}$ |
| Per timeframe | $0.244$ | $75.3$ | $2.4\times10^{-8}$ |
| Scaled hybrid geometric | $0.127$ | $88.9$ | $1.2\times10^{-10}$ |
| Fixed $1.0\sigma$ | $0.044$ | $236.0$ | $7.5\times10^{-39}$ |
| **Fixed components** | $\mathbf{0.849}$ | $\mathbf{37.9}$ | $\mathbf{9.1\times10^{-3}}$ |

Every diagonal scheme fails Ljung–Box at overwhelming significance: the largest
$p$ among them is $2.4\times10^{-8}$, and the nominal-sigma schemes are rejected
at $10^{-26}$ and beyond. The component scheme is also rejected, at
$p=9.1\times10^{-3}$, but its $p$ is larger than the best diagonal scheme's by a
factor of $4\times10^{5}$, and it is the only scheme whose $\chi^2_\nu$ is of
order one. This is the design effect's prediction realised on real data: $D=3.8$
in RA and $3.1$ in Dec, and the component scheme is the one that removes most of
the correlation the diagonal schemes leave behind.

## 7. Validity and assumptions

**The model is one shared offset per night.** If the systematic error varies
within a night — a drift, or a change of conditions — the rank-one covariance is
wrong and $D$ understates the correlation. The decomposition measures the
night-mean spread, so it captures only the part of the systematic error that is
constant within a night.

**The nights must be the clustering the weighting uses.** $D$ is defined for a
specific partition. The ground-based tables use the 8 h gap, which is the
weighting config's `gap_threshold_hours`, so the nights in `observation_nights`
are the timeframes the weighting assigns one sigma per. A different gap gives a
different $D$.

**The two components must be measured on the same residuals.** Both tables read
the pre-fit residuals of the same collection, so they describe the same scatter.
Mixing a pre-fit component with a post-fit one would compare two different
residual series.

**The bias correction assumes the random component is independent within a
night.** That is the definition of the random component, so the correction is
consistent with the model. Where $k$ is large the correction is negligible; where
$k\approx 1$ the systematic term is undefined and $D=1$ by construction.

**The chi-squared blindness is specific to the marginal variance.** If the
diagonal scheme uses a sigma that is not the marginal variance — for instance the
random component alone — then the test does detect an error, but it detects the
*scale* error and not the correlation. With $\sigma_{\text{assigned}}=
\sigma_{\text{rand}}$ the expectation is

$$
\mathbb{E}\!\left[\chi^2_\nu\right]
= \frac{\sigma_{\text{rand}}^2+\sigma_{\text{sys}}^2}{\sigma_{\text{rand}}^2}
= 1+\frac{\sigma_{\text{sys}}^2}{\sigma_{\text{rand}}^2},
$$

which a simulation with $\sigma_{\text{rand}}=1$, $\sigma_{\text{sys}}=1.5$
confirms at $3.25$. That is a different number from $D=5.85$ for the same
parameters, so the chi-squared test flags the wrong sigma but still says nothing
about the correlation. The blindness in §4.2 is specific to a scheme that gets the
scale right and the correlation wrong, which is the case the component scheme
addresses.

## 8. Summary

| Quantity | Definition | Interpretation |
|---|---|---|
| $\rho$ | $\sigma_{\text{sys}}^2/(\sigma_{\text{rand}}^2+\sigma_{\text{sys}}^2)$ | fraction of a night's variance that is shared |
| $D$ | $1+(k-1)\rho$ | factor by which a diagonal scheme overstates the information in one night |
| $n_{\text{eff}}$ | $k/D$ | independent measurements a night actually carries |
| $1/\sqrt{D}$ | $\sqrt{I_{\text{true}}/I_{\text{diag}}}$ | factor by which a diagonal scheme's formal error is too small |
| $N_{\text{eff}}$ | $\sum_j N_j/D_j$ | effective independent measurements in the collection |
| $\chi^2_\nu$ | — | blind to the correlation when the marginal scale is right |
| Ljung–Box $Q$ | — | detects the correlation; the test that decides |

The decision is made on $D$. For the ground-based collection $D_{\text{pooled}}=
6.51$, so a diagonal scheme understates the formal errors by a factor of $2.55$
and retains only $15\%$ of the nominal information. The component scheme is
required, and the Voyager 2 study — where both were fitted — confirms it: the
component scheme is the only one whose $\chi^2_\nu$ is of order one, and its
Ljung–Box $p$ exceeds the best diagonal scheme's by a factor of $4\times10^{5}$.
