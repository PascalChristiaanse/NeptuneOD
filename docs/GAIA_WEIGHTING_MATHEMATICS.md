# Gaia weighting: rotations and algebra

For each observation, let $x=(\Delta\alpha,\Delta\delta)^T$ be its
small-angle offset in the $(\mathrm{RA},\mathrm{Dec})$ coordinates, and let
$\psi$ be the Gaia scan position angle. The scan-frame offset is
$y=(\Delta\mathrm{AL},\Delta\mathrm{AC})^T=T x$, where

$$
T(\psi,\delta)=
\begin{pmatrix}
\sin\psi\cos\delta & \cos\psi\\
\cos\psi\cos\delta & -\sin\psi
\end{pmatrix}.
$$

The $\cos\delta$ converts the RA longitude increment to a tangent-plane
eastward offset. Covariances transform as $C_{\rm scan}=T C_{\rm RA,Dec}T^T$;
back in RA/Dec, $C_{\rm RA,Dec}=T^{-1}C_{\rm scan}T^{-T}$, and weights are
inverse covariances.

## Strategies

- **`gaia_archive`** uses the cached archive weight matrix $W=C^{-1}$
  directly (including within-transit correlations), or just its diagonal.
  Its `scale` applies $W\leftarrow sW$.
- **`gaia_components`** separately rescales cached random and systematic
  covariances. For either component $C$, the scan-axis factors form
  $S=\operatorname{diag}(s_{\rm AL},s_{\rm AC})$; each observation has
  $D_k=T_k^{-1}ST_k$, and the matrix becomes $C'=DCD^T$, with all $D_k$
  placed in a block-diagonal $D$. It then uses
  $W=(C'_{\rm random}+C'_{\rm systematic})^{-1}$. If scan angles are
  unavailable, factors are applied directly to RA/Dec axes.
- **`fixed_scan`** assumes fixed scan-frame standard deviations and uses
  $C_{\rm scan}=\operatorname{diag}(\sigma_{\rm AL}^2,\sigma_{\rm AC}^2)$.
  Since this is a precision (inverse-covariance) transform, each RA/Dec weight
  block is
  $W_k=T_k^T\operatorname{diag}(\sigma_{\rm AL}^{-2},
  \sigma_{\rm AC}^{-2})T_k$.
- **`fixed_scan_components`** models independent random noise and one shared
  systematic offset per transit. For a transit with $n$ observations, its
  RA/Dec random covariance is block diagonal, with blocks
  $T_k^{-1} C_{\rm rand,scan}T_k^{-\mathsf T}$, where
  $C_{\rm rand,scan}=\operatorname{diag}(\sigma_{\rm component,AL}^2,
  \sigma_{\rm component,AC}^2)$ with $\mathrm{component}=\mathrm{random}$. Its
  shared systematic covariance is
  $\mathbf{1}_{n\times n}\otimes
  \left[\frac1n\sum_k T_k^{-1} C_{\rm sys,scan}T_k^{-\mathsf T}\right]$, where
  $C_{\rm sys,scan}=\operatorname{diag}(\sigma_{\rm component,AL}^2,
  \sigma_{\rm component,AC}^2)$ with $\mathrm{component}=\mathrm{systematic}$.
  The sum of both components is inverted jointly per
  transit, producing off-diagonal weights.

Here $T_k=T(\psi_k,\delta_k)$. Missing scan angles trigger the strategy's
documented RA/Dec fallback where available.

## How the fixed-scan systematic covariance is built

For each observation $k$ in a transit, the scan-frame systematic covariance
is rotated into RA/Dec. In the covariance model, those per-observation
covariances are averaged and the average is used for every observation pair in
that transit:

$$
\begin{aligned}
C_{\mathrm{sys,scan}}
&=
\begin{pmatrix}
\sigma_{\mathrm{sys,AL}}^2 & 0 \\
0 & \sigma_{\mathrm{sys,AC}}^2
\end{pmatrix}, \\
C_k
&= T_k^{-1} C_{\mathrm{sys,scan}} T_k^{-\mathsf T}, \\
\bar{C}_{\mathrm{sys}}
&= \frac{1}{n}\sum_{k=1}^{n} C_k, \\
C_{\mathrm{sys,transit}}
&= \mathbf{1}_{n\times n}\otimes\bar{C}_{\mathrm{sys}}.
\end{aligned}
$$

The factor $1/n$ forms an average; it does not divide the configured
uncertainties by $n$. The all-ones matrix makes the systematic component
fully correlated between observations in that transit. Each transit is
constructed separately, so this model does not correlate different transits.

Because $T_k$ includes the $\cos\delta_k$ factor, it is not generally
orthogonal; covariance back-transformation therefore uses $T_k^{-1}$, not
$T_k^{\mathsf T}$. The `fixed_scan_components` implementation applies this
inverse transform to both random and systematic covariances. The `fixed_scan`
weight equation uses transposes, correctly, because it transforms the inverse
covariance (weight matrix), not the covariance.
