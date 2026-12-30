# Goodness of Fit for Weighted Least Squares

## 1. Setting and notation

Consider a least-squares estimation problem in which $N$ observations are made, each consisting of a pair of scalar components. The observations are collected into a single vector of residuals

$$
\mathbf{r} \in \mathbb{R}^{2N},
$$

whose entries are the differences between the observed and the modelled quantities, arranged so that the two components of observation $i$ occupy positions $2i-1$ and $2i$.

Each observation carries an assigned uncertainty. These uncertainties are encoded in a symmetric positive-definite **weight matrix**

$$
\mathbf{W} \in \mathbb{R}^{2N \times 2N},
$$

which is the inverse of the assigned covariance matrix $\mathbf{C}_{\text{assigned}}$:

$$
\mathbf{W} = \mathbf{C}_{\text{assigned}}^{-1}.
$$

The weight matrix is the mathematical statement of the assumption that the assigned uncertainties are correct. Because $\mathbf{W}$ is positive definite, it admits a Cholesky factorisation

$$
\mathbf{W} = \mathbf{L}\mathbf{L}^{\top}
$$

with $\mathbf{L}$ lower triangular.

The estimation determines $p$ free parameters. The number of degrees of freedom is therefore

$$
\nu = 2N - p,
$$

the number of scalar components minus the number of quantities estimated from them.

### Summary of symbols

| Symbol | Meaning |
|---|---|
| $N$ | number of observations, each contributing two scalar components |
| $2N$ | total number of scalar residual components |
| $p$ | number of free parameters estimated by the fit |
| $\nu = 2N - p$ | degrees of freedom |
| $\mathbf{r}$ | residual vector, of length $2N$ |
| $\mathbf{C}_{\text{assigned}}$ | covariance matrix implied by the assigned uncertainties |
| $\mathbf{W}$ | weight matrix, $\mathbf{W} = \mathbf{C}_{\text{assigned}}^{-1}$ |
| $\mathbf{L}$ | lower-triangular Cholesky factor, $\mathbf{W} = \mathbf{L}\mathbf{L}^{\top}$ |
| $\mathbf{z}$ | whitened residual vector, $\mathbf{z} = \mathbf{L}^{\top}\mathbf{r}$ |
| $\chi^2_{\text{obs}}$ | realised value of the chi-squared statistic |
| $X$ | random variable representing chi-squared under the null hypothesis |
| $R$ | reduced chi-squared, $R = \chi^2_{\text{obs}} / \nu$ |
| $\kappa$ | scale factor relating assigned to true uncertainties |
| $P$ | probability value |

## 2. The whitened residuals

Define the **whitened residual vector**

$$
\mathbf{z} = \mathbf{L}^{\top}\mathbf{r}.
$$

This transformation is the natural coordinate system for the problem. Its purpose is to convert a problem with correlated, heteroscedastic residuals into one with uncorrelated residuals of unit variance.

To see this, suppose the assigned covariance is correct, so that the residuals have covariance $\mathbf{C}_{\text{assigned}}$. Then

$$
\operatorname{Cov}(\mathbf{z})
= \mathbf{L}^{\top} \operatorname{Cov}(\mathbf{r}) \mathbf{L}
= \mathbf{L}^{\top} \mathbf{C}_{\text{assigned}} \mathbf{L}
= \mathbf{L}^{\top} \left(\mathbf{L}\mathbf{L}^{\top}\right)^{-1} \mathbf{L}
= \mathbf{L}^{\top} \mathbf{L}^{-\top} \mathbf{L}^{-1} \mathbf{L}
= \mathbf{I}.
$$

Thus, **if and only if the assigned uncertainties are correct**, the components of $\mathbf{z}$ are uncorrelated and of unit variance. This is the central fact on which everything that follows rests: the correctness of the weights is exactly the statement $\operatorname{Cov}(\mathbf{z}) = \mathbf{I}$.

## 3. The chi-squared statistic

The **chi-squared statistic** is the squared Euclidean norm of the whitened residual vector:

$$
\chi^2 = \|\mathbf{z}\|^2 = \mathbf{z}^{\top}\mathbf{z} = \mathbf{r}^{\top}\mathbf{L}\mathbf{L}^{\top}\mathbf{r} = \mathbf{r}^{\top}\mathbf{W}\mathbf{r}.
$$

The last expression is the form in which the statistic is usually computed, since it requires only the weight matrix and not its factorisation.

Writing the sum explicitly,

$$
\chi^2 = \sum_{j=1}^{2N} z_j^2.
$$

The realised value computed from a particular data set is denoted $\chi^2_{\text{obs}}$.

## 4. Distribution under the null hypothesis

The **null hypothesis** $H_0$ is the statement that the assigned uncertainties are correct, that is, $\operatorname{Cov}(\mathbf{z}) = \mathbf{I}$.

Under $H_0$, each $z_j$ has mean zero and unit variance. If in addition the residuals are normally distributed, then the $z_j$ are independent standard normal variables, and the sum of their squares follows a chi-squared distribution:

$$
X \sim \chi^2_{\nu},
$$

where $X$ is the random variable representing the statistic across hypothetical repetitions of the experiment, and $\chi^2_\nu$ denotes the chi-squared distribution with $\nu$ degrees of freedom.

The subtraction of $p$ in $\nu = 2N - p$ accounts for the fact that the residuals are not free: they satisfy $p$ linear constraints imposed by the fit, which removes $p$ degrees of freedom from the sum.

The mean and variance of this distribution are

$$
\mathbb{E}[X] = \nu,
\qquad
\operatorname{Var}[X] = 2\nu.
$$

The standard deviation is therefore $\sqrt{2\nu}$, and the relative standard deviation is

$$
\frac{\sqrt{2\nu}}{\nu} = \sqrt{\frac{2}{\nu}}.
$$

This quantity governs how sharply the test can discriminate. For $\nu = 812$ it equals $0.0496$, so the statistic has a relative width of about five per cent.

## 5. The reduced chi-squared

Because $\mathbb{E}[X] = \nu$, the raw statistic has no fixed target: it grows with the number of observations. Dividing by $\nu$ rescales the expectation to unity, which gives a quantity that can be compared against a fixed reference.

The **reduced chi-squared** is

$$
R = \frac{\chi^2_{\text{obs}}}{\nu}.
$$

It is a realised number, not a random variable. The corresponding random variable is $X/\nu$, which has mean $1$ and standard deviation $\sqrt{2/\nu}$.

Under $H_0$ one expects $R \approx 1$. The interpretation of departures is:

- $R > 1$: the residuals are larger than the assigned uncertainties permit. The assigned uncertainties are too small, and the observations are **over-weighted**.
- $R < 1$: the residuals are smaller than the assigned uncertainties permit. The assigned uncertainties are too large, and the observations are **under-weighted**.

The second case is the one that arises in practice when uncertainties are inflated to absorb unmodelled systematic error.

## 6. The probability value

The **probability value** is the probability, computed under $H_0$, that the statistic would be at least as extreme as the value actually observed. Which tail constitutes "extreme" depends on the direction of the suspected failure.

### 6.1 The lower tail

The lower-tail probability is

$$
P_{\text{lower}} = \Pr\left(X \le \chi^2_{\text{obs}} \,\middle|\, H_0\right) = F_{\chi^2_\nu}\!\left(\chi^2_{\text{obs}}\right),
$$

where $F_{\chi^2_\nu}$ is the cumulative distribution function of the chi-squared distribution with $\nu$ degrees of freedom. Equivalently, in integral form,

$$
P_{\text{lower}} = \int_0^{\chi^2_{\text{obs}}} f_{\chi^2_\nu}(x)\,\mathrm{d}x,
$$

with $f_{\chi^2_\nu}$ the corresponding probability density function.

A small value of $P_{\text{lower}}$ indicates that the observed statistic is unusually small, which is evidence that the assigned uncertainties are too large.

### 6.2 The upper tail

The upper-tail probability is

$$
P_{\text{upper}} = \Pr\left(X \ge \chi^2_{\text{obs}} \,\middle|\, H_0\right) = 1 - F_{\chi^2_\nu}\!\left(\chi^2_{\text{obs}}\right).
$$

A small value of $P_{\text{upper}}$ indicates that the observed statistic is unusually large, which is evidence that the assigned uncertainties are too small, or that the model does not describe the data.

### 6.3 Relation to the reduced statistic

Because division by the positive constant $\nu$ is a strictly increasing transformation, it does not alter the probability of the event:

$$
\Pr\left(X \le \chi^2_{\text{obs}}\right)
= \Pr\left(\frac{X}{\nu} \le \frac{\chi^2_{\text{obs}}}{\nu}\right)
= \Pr\left(\frac{X}{\nu} \le R\right).
$$

The two formulations are therefore interchangeable. The reduced statistic $R$ is a rescaled axis, not a separate distribution.

### 6.4 Interpretation

The probability value answers the question: *if the assigned uncertainties were correct, how often would a fit scatter this well or this badly?* It is a statement about the sampling distribution of the statistic, not about the truth of $H_0$. In particular, $P$ is not the probability that the weights are correct; assigning such a probability would require a prior distribution over the competing hypotheses.

## 7. Estimating the scale error

The probability value establishes *whether* the assigned uncertainties are wrong. A separate calculation establishes *by how much*.

### 7.1 Definition of the scale factor

Suppose the true uncertainties are a common factor $\kappa$ times the assigned ones:

$$
\sigma_{\text{assigned}} = \kappa \, \sigma_{\text{true}}.
$$

The whitened residual is the residual divided by the assigned uncertainty, so

$$
z_{\text{assigned}} = \frac{r}{\sigma_{\text{assigned}}}
= \frac{r}{\kappa\,\sigma_{\text{true}}}
= \frac{1}{\kappa}\, z_{\text{true}}.
$$

Because the statistic is quadratic in the residuals, the scale error enters squared:

$$
\chi^2_{\text{obs}} = \sum_j \left(\frac{z_{\text{true},j}}{\kappa}\right)^2
= \frac{1}{\kappa^2}\sum_j z_{\text{true},j}^2
= \frac{\chi^2_{\text{true}}}{\kappa^2}.
$$

### 7.2 Solving for the scale factor

Calibration means that the corrected statistic has the expectation required by its distribution, $\mathbb{E}[\chi^2_{\text{true}}] = \nu$. Substituting the relation above,

$$
\frac{\chi^2_{\text{obs}}}{\kappa^2} = \nu,
$$

and solving,

$$
\kappa = \sqrt{\frac{\nu}{\chi^2_{\text{obs}}}}.
$$

Since $R = \chi^2_{\text{obs}}/\nu$, this may be written

$$
\kappa = \frac{1}{\sqrt{R}}.
$$

### 7.3 The correction to apply

The factor $\kappa$ describes the error that is present. The factor that must be applied to remove it is its reciprocal:

$$
\frac{1}{\kappa} = \sqrt{\frac{\chi^2_{\text{obs}}}{\nu}} = \sqrt{R}.
$$

Multiplying every assigned uncertainty by $\sqrt{R}$ produces a calibrated fit:

$$
\chi^2_{\text{obs}} \cdot R = \chi^2_{\text{obs}} \cdot \frac{\chi^2_{\text{obs}}}{\nu}
\quad\text{replaced by}\quad
\frac{\chi^2_{\text{obs}}}{\left(\sqrt{R}\right)^2} = \frac{\chi^2_{\text{obs}}}{R} = \nu.
$$

The square root appears because the statistic is quadratic in the residuals: undoing a squared scale error requires a square root.

### 7.4 Direction of the correction

The two factors carry opposite information and must not be confused:

- $\kappa > 1$ means the assigned uncertainties are too large, so the observations are under-weighted. The correction $\sqrt{R} = 1/\kappa < 1$ shrinks them.
- $\kappa < 1$ means the assigned uncertainties are too small, so the observations are over-weighted. The correction $\sqrt{R} = 1/\kappa > 1$ inflates them.

In both cases the correction factor is $\sqrt{R}$, and in both cases it moves the assigned uncertainties toward the true ones.

## 8. Worked example

The following values are taken from a fit of $N = 411$ observations with $p = 10$ estimated parameters, so that

$$
\nu = 2(411) - 10 = 812.
$$

The realised statistic is $\chi^2_{\text{obs}} = 467.41$.

**Reduced chi-squared.**

$$
R = \frac{467.41}{812} = 0.5756.
$$

Since $R < 1$, the assigned uncertainties are too large and the observations are under-weighted.

**Probability value.** The lower-tail probability is

$$
P_{\text{lower}} = F_{\chi^2_{812}}(467.41) = 1.29 \times 10^{-24}.
$$

The statistic lies far below its expectation of $812$. Measured in units of the standard deviation $\sqrt{2\nu} = 40.30$,

$$
\frac{\chi^2_{\text{obs}} - \nu}{\sqrt{2\nu}} = \frac{467.41 - 812}{40.30} = -8.55,
$$

so the observed value is $8.55$ standard deviations below the mean.

**Scale factor.** The error present is

$$
\kappa = \sqrt{\frac{812}{467.41}} = 1.3180,
$$

confirming that the assigned uncertainties are about $32$ per cent too large. The correction to apply is

$$
\frac{1}{\kappa} = \sqrt{0.5756} = 0.7587.
$$

Multiplying the assigned uncertainties by $0.7587$ gives

$$
\frac{467.41}{0.7587^2} = 812.00 = \nu,
$$

which is the calibrated value.

## 9. Validity of the null distribution

The derivation of the null distribution in Section 4 assumes that the $2N$ scalar components are mutually independent. In many observation sets this assumption fails: observations are acquired in groups, and residuals within a group are correlated.

The effect of such correlation is specific and worth stating precisely. If the marginal variances are correct but the components are correlated, then

$$
\mathbb{E}[\chi^2] = \nu
\qquad\text{but}\qquad
\operatorname{Var}[\chi^2] > 2\nu.
$$

The mean is preserved, so the reduced chi-squared remains an unbiased estimate of the scale error and the correction factor $\sqrt{R}$ of Section 7 remains valid. The variance, however, is inflated, so the null distribution $\chi^2_\nu$ is too narrow and the probability values of Section 6 are overstated: they indicate more confidence than the data support.

The practical consequence is that the *direction* of the diagnosis and the *magnitude* of the correction are robust, while the probability values should be read as an indication of overwhelming significance rather than as precise quantities.

## 10. Summary

For a fit with $N$ observations, $p$ parameters and $\nu = 2N - p$ degrees of freedom:

| Quantity | Definition | Interpretation |
|---|---|---|
| $\chi^2_{\text{obs}}$ | $\mathbf{r}^{\top}\mathbf{W}\mathbf{r}$ | realised statistic; expectation $\nu$ under $H_0$ |
| $R$ | $\chi^2_{\text{obs}}/\nu$ | realised statistic rescaled to expectation $1$ |
| $P_{\text{lower}}$ | $F_{\chi^2_\nu}(\chi^2_{\text{obs}})$ | evidence that uncertainties are too large |
| $P_{\text{upper}}$ | $1 - F_{\chi^2_\nu}(\chi^2_{\text{obs}})$ | evidence that uncertainties are too small |
| $\kappa$ | $\sqrt{\nu/\chi^2_{\text{obs}}}$ | factor by which assigned uncertainties exceed the true ones |
| $1/\kappa$ | $\sqrt{R}$ | factor to multiply the assigned uncertainties by |

The two quantities $R$ and $\chi^2_{\text{obs}}$ are the same statistic before and after division by its expectation. The probability value is the cumulative distribution function of the null distribution evaluated at the realised statistic. The correction factor is the square root of the reduced statistic, because the statistic is quadratic in the residuals.
