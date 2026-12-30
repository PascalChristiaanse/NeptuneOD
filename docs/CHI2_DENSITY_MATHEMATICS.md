# The Probability Density Function of the Chi-Squared Statistic

## 1. Setting and notation

A weighted least-squares fit produces a residual vector $\mathbf{r}$ of length $2N$, where $N$ is the number of observations and each observation contributes two scalar components. The assigned uncertainties define a weight matrix $\mathbf{W}$, and the goodness-of-fit statistic is the quadratic form

$$
\chi^2_{\text{obs}} = \mathbf{r}^{\top} \mathbf{W} \mathbf{r}.
$$

Under the null hypothesis $H_0$ that the assigned uncertainties are correct, this statistic is a draw from a chi-squared distribution with $\nu$ degrees of freedom. The question this document answers is: **what is the probability density function of that distribution, and how is the cumulative distribution function obtained from it?**

The companion document `CHI2_GOODNESS_OF_FIT_MATHEMATICS.md` derives the statistic itself and its use as a test. This document concerns only the density and the integral that turns it into a probability.

### Summary of symbols

| Symbol | Meaning | Type |
|---|---|---|
| $N$ | number of observations, each contributing two scalar components | integer |
| $p$ | number of free parameters estimated by the fit | integer |
| $\nu = 2N - p$ | degrees of freedom | integer |
| $a = \nu/2$ | shape parameter of the gamma distribution | real |
| $X$ | the chi-squared statistic regarded as a random variable | random variable |
| $x$ | a value at which the density is evaluated | real, $x > 0$ |
| $\chi^2_{\text{obs}}$ | the realised value of $X$ computed from the data | real |
| $f_\nu(x)$ | probability density function of $X$ | function |
| $F_\nu(x)$ | cumulative distribution function of $X$ | function |
| $\Gamma(a)$ | the gamma function evaluated at $a$ | real |
| $\gamma(a, t)$ | the lower incomplete gamma function | function |
| $P(a, t)$ | the regularised lower incomplete gamma function, $P = \gamma/\Gamma$ | function |
| $t$ | the integration variable after the substitution $t = x/2$ | real, $t > 0$ |

The subscript $\nu$ on $f_\nu$ and $F_\nu$ denotes the degrees of freedom of the distribution. It is a label identifying which member of the family is meant, not an operation applied to the function.

## 2. The density

The chi-squared distribution with $\nu$ degrees of freedom has probability density function

$$
f_\nu(x) = \frac{1}{2^{\nu/2}\,\Gamma\!\left(\tfrac{\nu}{2}\right)}\, x^{\nu/2 - 1}\, e^{-x/2},
\qquad x > 0,
$$

and $f_\nu(x) = 0$ for $x \le 0$. Writing $a = \nu/2$ for the shape parameter, this is

$$
f_\nu(x) = \frac{1}{2^{a}\,\Gamma(a)}\, x^{a - 1}\, e^{-x/2}.
$$

Three features of this expression matter for computation.

**The support is the positive half-line.** The density is zero at and below zero, so every integral below runs from $0$.

**The normalising constant is enormous.** For $\nu = 812$ the shape parameter is $a = 406$, and

$$
2^{a}\,\Gamma(a) = \exp\!\left(a \ln 2 + \ln\Gamma(a)\right) = \exp(2311.913105),
$$

which is approximately $10^{1004}$. This exceeds the largest double-precision floating-point number, roughly $1.8 \times 10^{308}$. The constant therefore cannot be represented, and neither can $x^{a-1}$ for moderate $x$: at $x = 400$ the factor $x^{405}$ is about $10^{1054}$. Both overflow, and their ratio is perfectly finite. The density must be evaluated in logarithmic form.

**The density is concentrated.** Its mean is $\nu$ and its standard deviation is $\sqrt{2\nu}$, so for $\nu = 812$ the mass lies within about $812 \pm 40$. The density at the mean is $9.90 \times 10^{-3}$, and the product of that height with the standard deviation is $0.3994$, close to the value $1/\sqrt{2\pi} = 0.3989$ that a normal density attains. The distribution is very nearly normal in this regime, which Section 7 examines.

## 3. Evaluating the density without overflow

Because the constant and the power both overflow while their ratio does not, the density is computed as the exponential of a sum of logarithms:

$$
\ln f_\nu(x) = (a - 1)\ln x - \frac{x}{2} - \left[a \ln 2 + \ln\Gamma(a)\right].
$$

Every term on the right is of moderate magnitude, so the sum is representable and $f_\nu(x) = \exp(\ln f_\nu(x))$ is finite wherever the density itself is finite. The term $\ln\Gamma(a)$ is the logarithm of the gamma function, available directly as a library function and equal to $2030.495350$ at $a = 406$.

This form is exact, not an approximation. It is the same function, rearranged so that no intermediate quantity overflows.

## 4. The cumulative distribution function

The cumulative distribution function is the integral of the density:

$$
F_\nu(x) = \int_0^{x} f_\nu(u)\,\mathrm{d}u
= \frac{1}{2^{a}\,\Gamma(a)} \int_0^{x} u^{a-1} e^{-u/2}\,\mathrm{d}u.
$$

Substituting $t = u/2$, so that $\mathrm{d}u = 2\,\mathrm{d}t$ and the upper limit becomes $x/2$, gives

$$
F_\nu(x) = \frac{1}{2^{a}\,\Gamma(a)} \int_0^{x/2} (2t)^{a-1} e^{-t}\, 2\,\mathrm{d}t
= \frac{2^{a}}{2^{a}\,\Gamma(a)} \int_0^{x/2} t^{a-1} e^{-t}\,\mathrm{d}t,
$$

and the powers of two cancel exactly:

$$
F_\nu(x) = \frac{1}{\Gamma(a)} \int_0^{x/2} t^{a-1} e^{-t}\,\mathrm{d}t.
$$

The remaining integral is the **lower incomplete gamma function**

$$
\gamma(a, t) = \int_0^{t} s^{a-1} e^{-s}\,\mathrm{d}s,
$$

so that

$$
F_\nu(x) = \frac{\gamma\!\left(a, \tfrac{x}{2}\right)}{\Gamma(a)} = P\!\left(a, \tfrac{x}{2}\right),
$$

where $P$ is the regularised lower incomplete gamma function. This is the form every numerical library evaluates, and it is why the chi-squared cumulative distribution function is a one-line call rather than a quadrature.

The substitution has a second reading. The integrand $t^{a-1}e^{-t}/\Gamma(a)$ is the density of a gamma distribution with shape $a$ and unit rate, so the chi-squared cumulative distribution function at $x$ equals the gamma cumulative distribution function at $x/2$. The factor of two in the exponent of the chi-squared density is exactly what the substitution removes.

## 5. Worked example

Take $\nu = 812$, so $a = 406$, and evaluate at the observed statistic of the per-file weighting scheme, $\chi^2_{\text{obs}} = 467.4104673369635$.

The logarithmic normalisation is

$$
a \ln 2 + \ln\Gamma(a) = 406 \times 0.693147 + 2030.495350 = 281.417755 + 2030.495350 = 2311.913105.
$$

The density at the observed value is then

$$
\ln f_\nu(\chi^2_{\text{obs}}) = 405 \times \ln(467.4105) - \frac{467.4105}{2} - 2311.913105
= 2489.619166 - 233.705234 - 2311.913105 = -55.999173,
$$

giving

$$
f_\nu(\chi^2_{\text{obs}}) = 4.784847 \times 10^{-25}.
$$

The cumulative distribution function is

$$
F_\nu(\chi^2_{\text{obs}}) = P\!\left(406, \tfrac{467.4105}{2}\right) = P(406, 233.7052) = 1.288127 \times 10^{-24}.
$$

Two checks confirm these numbers. First, integrating the density numerically from $0$ to $\chi^2_{\text{obs}}$ reproduces the same value, $1.288127 \times 10^{-24}$, to ten significant figures. Second, integrating the density over the band $\nu \pm 12\sqrt{2\nu}$, that is from $328.4$ to $1295.6$, gives $1.000000000000$ with a residual mass of $1.5 \times 10^{-13}$ outside it, confirming that the density is normalised and that the band contains essentially all of the probability.

The same computation for the fixed-components scheme, $\chi^2_{\text{obs}} = 689.1914107300719$, gives

$$
F_\nu(\chi^2_{\text{obs}}) = P(406, 344.5957) = 6.883765 \times 10^{-4}.
$$

## 6. When the density underflows

For a statistic far below the mean the lower tail is smaller than a double can hold. The fixed $1.0\sigma$ scheme gives $\chi^2_{\text{obs}} = 36.102003279778245$, and

$$
F_\nu(\chi^2_{\text{obs}}) = P(406, 18.0510) = 0
$$

in double precision. The value is not zero. Evaluated at forty significant digits it is

$$
F_\nu(\chi^2_{\text{obs}}) = 10^{-382.1217},
$$

and for the fixed $1.5\sigma$ scheme, $\chi^2_{\text{obs}} = 19.662064411014757$, it is $10^{-485.7052}$.

The underflow is a property of the representation, not of the mathematics. It matters because a reported probability of zero asserts that the event is impossible, whereas the true statement is that the event is extraordinarily unlikely. A table that prints `0.00e+00` for such a row is wrong in a way a reader cannot detect. The correct rendering is an upper bound, $< 10^{-300}$, or the logarithm of the probability.

## 7. Validity and assumptions

**The density is exact; the normal approximation is not.** For large $\nu$ the chi-squared distribution approaches a normal distribution with mean $\nu$ and variance $2\nu$, and at $\nu = 812$ the density at the mean agrees with that normal density to a relative difference of $2.1 \times 10^{-4}$. The approximation degrades in the tails, and it degrades asymmetrically. At $x = 700$ the exact density is $0.78$ times the normal one; at $x = 900$ it is $1.06$ times. Using the normal approximation for a tail probability is therefore unsafe even when it is accurate at the centre: at $\chi^2_{\text{obs}} = 467.4105$ the normal approximation gives $6.1 \times 10^{-18}$ against the exact $1.29 \times 10^{-24}$, an error of six orders of magnitude.

**The cube-root transform is far better.** The Wilson–Hilferty approximation states that $X/\nu$ raised to the power $1/3$ is approximately normal with mean $1 - 2/(9\nu)$ and variance $2/(9\nu)$. At $\nu = 812$ this reproduces the exact cumulative distribution function to a factor $1.002$ at $\chi^2_{\text{obs}} = 689.19$ and to seven significant figures at the mean. It remains a factor $1.32$ off at $\chi^2_{\text{obs}} = 467.41$, so it is a diagnostic aid rather than a substitute for the exact evaluation.

**The degrees of freedom must be correct.** The density depends on $\nu$ only through $a = \nu/2$. Using $2N$ in place of $2N - p$ shifts the distribution slightly and biases every tail probability; the derivation of $\nu = 2N - p$ is in the companion document.

**The statistic must be the exact quadratic form.** The density describes $\mathbf{r}^{\top}\mathbf{W}\mathbf{r}$. If the weight matrix is not diagonal and the statistic is computed as a componentwise sum of squared normalised residuals, the quantity being evaluated is not the one this density describes, and the probabilities are meaningless.

## 8. Summary

| Quantity | Expression | Interpretation |
|---|---|---|
| Density | $f_\nu(x) = \dfrac{x^{a-1} e^{-x/2}}{2^{a}\Gamma(a)}$, $a = \nu/2$ | Probability density of the statistic under $H_0$ |
| Log-density | $\ln f_\nu(x) = (a-1)\ln x - \tfrac{x}{2} - \left[a\ln 2 + \ln\Gamma(a)\right]$ | The form that does not overflow |
| Cumulative distribution | $F_\nu(x) = P\!\left(a, \tfrac{x}{2}\right)$ | Probability that $X \le x$ under $H_0$ |
| Mean | $\mathbb{E}[X] = \nu$ | The statistic has no fixed target until divided by $\nu$ |
| Variance | $\operatorname{Var}(X) = 2\nu$ | Relative width $\sqrt{2/\nu}$, about five per cent at $\nu = 812$ |
| Mode | $\nu - 2$ | Where the density peaks |
| Peak height | $f_\nu(\nu-2) \approx 1/\sqrt{4\pi\nu}$ | Close to a normal density of the same variance |
