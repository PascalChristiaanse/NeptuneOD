# The weights the Voyager 2 schemes assign

## The question

Eight weighting schemes are fitted to the same Voyager 2 observations, and the
study asks how much the Triton ephemeris depends on which one is used. Before any
fit is compared there is a simpler question: what does each scheme do to the
data? This figure answers it. It plots the 1σ each scheme assigned to each
observation, so the eight schemes can be compared as weighting rules rather than
through the solutions they produce.

The figure is
`results/weighting_sensitivity_voyager/figures/weights_comparison/weighting_sensitivity_voyager_weights_comparison.pdf`.
The numbers quoted below come from the two tables in
`results/weighting_sensitivity_voyager/tables/` and from the filtered
collections the figure reads.

The seven schemes other than `reported` were measured at commit `20657ca`, before
the eighth existed; the reported scheme's fit was run after it. The sigmas each
scheme assigns are read from the collections and are current for all eight.

## What is plotted

One mark per observation per scheme: the 1σ, in arcseconds, that the scheme
assigned to that observation's right ascension (top row) or declination (bottom
row), against the epoch of the observation. Eight schemes, eight colours, 411
observations each.

The sample is the Voyager 2 subset of the final ephemeris' observation
collection: 411 observations between 1988-05-09 and 1989-09-24, a 503-day arc
that crosses the 1989-08-25 encounter. Two further Voyager 2 rows were rejected
by the fit and carry no weight, so they do not appear.

The σ is the marginal value $\sqrt{\operatorname{diag}(W^{-1})}$ that the access
layer derives from the weight matrix the fit used, not $1/\sqrt{w}$. The two
agree when the matrix is diagonal and differ when it is not: for the
fixed-components scheme, whose weights are correlated within a tracking pass, the
marginal σ is 0.653″ against a diagonal 0.197″, a factor 3.3. The marginal value
is the one the fit used, so it is the one plotted.

Nothing is averaged or binned in the left column. The right column is the
distribution of the same 411 values per scheme, in 60 log-spaced bins spanning
the row's smallest σ — 0.0055″ in RA, 0.0050″ in Dec — to the row's largest,
which the reported scheme sets: 13.3″ in RA, against 6.0″ in Dec where the fixed
1.5σ scheme still holds the top. The bins are shared by all eight schemes in a
row, so the factor per bin is 1.14 in RA and 1.12 in Dec. The height is the
fraction of observations in the bin, not a density.

## How to read it

The left column puts epoch on a linear axis and σ on a logarithmic one. A
horizontal run of dots means the scheme assigned the same σ to a stretch of
observations; a vertical scatter means it assigned a different σ to each. The
right column shares the row's σ axis, so a scheme's outline can be read across to
the scatter it came from. Its horizontal axis is the fraction of observations,
also logarithmic, running from 0.8/411 to 1.05: the left edge sits just below one
observation in 411, so a bin holding a single observation is the leftmost thing
that can be drawn.

The colours are the Okabe–Ito palette in its fixed order, and the legend below
the axes gives the mapping. Eight schemes is exactly the palette's length, so the
eighth takes its last entry, black, and no colour repeats. The month labels on
the epoch axis are German abbreviations ("okt", "apr"), a locale artifact of the
machine that drew the figure; the years are unaffected.

## What it shows

The schemes split into three families, and the split is in resolution before it
is in scale. Five schemes assign a σ that is constant or nearly so. The per-file
scheme (dark blue) assigns one σ per observation file, and Voyager 2 arrives as a
single file, so its 411 points form one horizontal line across the whole arc:
0.459″ in RA and 0.248″ in Dec. The fixed-components scheme (yellow) has the same
shape for a different reason: its σ is a fixed quadrature total, 0.653″ in RA and
0.306″ in Dec, identical for every observation. The three fixed schemes (pink,
orange, sky blue) have two levels each, 0.5″/1.0″/1.5″ before the encounter and
2.0″/4.0″/6.0″ after it, so their points form two bands with a step at
1989-08-25. The per-timeframe (vermillion) and hybrid (green) schemes assign a
different σ to nearly every tracking pass: 101 distinct values each in RA, spread
over 0.005–6.00″ and 0.071–2.36″.

The reported scheme (black) is the third family: it assigns a different σ to
nearly every *observation*, not every pass. It inverts the uncertainty the
Jacobson (1991) table publishes, so its σ is the paper's own error estimate
rather than anything derived from the residuals. Over the 411 scored rows it
takes 402 distinct values in RA and 33 in Dec, 403 distinct pairs. The table
quotes both columns to two significant figures — 37 distinct values in
`sigma_alpha cos(delta)` and 35 in `sigma_delta` — so the Dec column stays
coarse, while the RA one is de-projected by `cos(delta)` and therefore varies
continuously with declination. Its RA range is 1.14–13.3″ and its Dec range
1.04–5.36″.

That range is wider than any other scheme's, and the width is not noise. Nine of
the 411 rows sit at declination +65° to +69°, far from Triton's −18°, and the
table reports 3.9–5.4″ in Dec for them against 1.0–3.2″ for the rest; de-projecting
the RA sigma by `cos(delta)` ≈ 0.37 turns their 0.0011–0.0014° into 9.6–13.3″.
The scheme is the only one that responds to the table's own statement that those
measurements are worse.

The distributions make the same point in one dimension. The per-file and
fixed-components outlines are single spikes: one bin holds all 411 observations,
so the fraction is 1.000. The fixed schemes put 0.978 in the pre-encounter bin
and 0.022 in the post-encounter one, which is 402 and 9 observations. The
per-timeframe outline is the widest of the residual-derived schemes, peaking at
0.109 in RA and 0.148 in Dec and filling 43 and 39 bins; the hybrid peaks higher,
at 0.156 and 0.212, and fills 26 and 23. The reported outline is wider still in
RA: its 402 distinct values are spread over a factor 12, so it fills most of the
row's bins without any single one dominating. A scheme that assigns one σ per
pass spreads its observations over many bins; a scheme that assigns one σ to
everything puts them in one.

The per-timeframe scheme reaches the floor. Its smallest RA σ is 0.0055″ and its
smallest Dec σ is 0.0050″, the 0.005″ floor every scheme shares, and 29 of the
411 observations get an RA σ below 0.1″. These are mostly passes with a single
observation, where the RMS of the pass is the absolute value of that one
residual: 52 of the 101 scored passes hold one observation, and for those the
assigned σ equals the absolute value of the pre-fit residual to machine precision
in RA. The scheme is not estimating a scale there; it is adopting the residual as
its own uncertainty. The reported scheme never approaches the floor: its smallest
σ is 1.04″, two hundred times the floor, because the table's smallest quoted
uncertainty is 0.00029°.

The hybrid is the geometric mean of the per-file and per-timeframe sigmas, and
the figure shows the consequence. Its σ is $\sqrt{\sigma_{\text{idv2}}\,
\sigma_{\text{tf}}}$ exactly, with $\sigma_{\text{idv2}} = 0.927$″ in RA for
every observation, so it inherits the per-timeframe structure but is pulled
toward a common level: its RA range is 0.071–2.36″ against the per-timeframe
0.005–6.00″, and its peak bin holds 0.156 of the observations against 0.109.

## What it means

The eight schemes are not eight settings of one dial. Five of them — per file,
fixed components, and the three fixed multipliers — assign a σ that is constant
or nearly so, and differ only in the level. Two of them — per timeframe and
hybrid — assign a σ per tracking pass, and differ in how far that σ is allowed to
travel. The eighth — reported — assigns a σ per observation, and is the only one
whose σ comes from outside the pipeline. The choice between the families changes
the shape of the weighting; the choice within the fixed family changes only its
scale, by a factor 3 from 0.5″ to 1.5″.

That distinction is what the fit inherits. A scheme that assigns one σ to
everything cannot down-weight a bad pass. A scheme that assigns one σ per pass
can, and the per-timeframe scheme does so aggressively, giving a
single-observation pass a σ equal to its own residual. The reported scheme can
down-weight a bad *observation*, which is finer still, but only where the table
says the observation is bad — it cannot respond to a residual. The figure
therefore predicts which schemes should fit well and which should not: the
per-timeframe scheme can drive the residual scatter down pass by pass, the
reported scheme can only do so where Jacobson (1991) already flagged the
measurement, and the fixed schemes cannot respond to the data at all.

The figure also rules out a reading of the fixed schemes as data-driven. Their
bands are flat between the encounter and step by exactly 4× at it, which is the
pre/post-encounter structure written into the config, not a property of the
residuals. Whatever the fixed schemes achieve, they achieve by choosing a level
in advance. The reported scheme is the opposite case: its bands are not flat, and
every step in them is a step the paper took.

## What it does not show

It does not show whether the sigmas are honest. A σ can be plotted and still be
wrong by a factor of five; the test is whether the residuals it normalizes have
unit variance, and that is in the tables, not here. The goodness-of-fit table
gives the reduced chi-squared per scheme, from 0.024 for fixed 1.5σ to 0.849 for
fixed components, and the calibration table gives the factor by which each
scheme's sigmas must be multiplied to reach 1: 0.156 for fixed 1.5σ, 0.211 for
fixed 1.0σ, 0.357 for scaled hybrid geometric, 0.494 for per timeframe, 0.759 for
per file, 0.921 for fixed components. Every one of those seven assigns sigmas
larger than its post-fit residuals support, and the fixed schemes do so by the
largest factor.

The reported scheme is the eighth row of both tables. It is the second most
over-weighted of the eight: reduced chi-squared 0.032, a sigma correction of
0.178, so the table's own uncertainties are about 5.6 times larger than the
post-fit residuals support — only fixed 1.5σ, at 0.156, is more so. Its Ljung-Box
statistic is 642, the highest of the eight, which says the residuals it normalizes
are strongly correlated in epoch order — the table's per-observation sigmas do
not capture the pass-to-pass structure the fixed-components scheme models
explicitly. The paper's errors are honest about the *relative* quality of the
measurements (the high-declination rows get the largest sigmas) but not about
their absolute scale.

It does not show the correlation structure. The plotted σ is marginal, so the
fixed-components band at 0.653″ in RA is not the weight the fit applied to a
single observation: the within-pass systematic correlates the observations of a
pass, and the diagonal of the inverse is 0.197″. A reader who takes the yellow
band as "the uncertainty on one Voyager 2 RA measurement" overstates it by a
factor 3.3.

It does not show the other observatories. The figure selects Voyager 2 only. The
ground-based and Gaia observations keep the weighting the final ephemeris uses in
all eight fits, so they are identical across the schemes and cannot contribute to
any difference the study measures.

It does not show the two rejected observations, and it cannot show what a scheme
would have assigned to them. For the reported scheme that is a real gap: the two
rows the fit discarded are among the worst the table rates — first and fifth of
413 in RA — so the scheme's most aggressive down-weighting is exactly what the
figure cannot display.

## Summary

The figure shows the quantity the eight fits inherit. Five schemes assign a
constant σ — one value for the whole Voyager 2 file, one quadrature total for the
component scheme, and three pre/post-encounter levels for the fixed multipliers —
and differ only in scale, from 0.248″ to 1.5″ in Dec. Two schemes assign a σ per
tracking pass and differ in how far it travels: the per-timeframe scheme reaches
the 0.005″ floor on single-observation passes, and the hybrid stays within
0.071–2.36″ because it is the geometric mean of the per-timeframe and per-file
sigmas. The eighth assigns a σ per observation, from the table's own quoted
uncertainty, and is the only scheme that can tell one Voyager 2 measurement from
another without looking at a residual. The figure says what each scheme does to
the data. Whether the result is calibrated is a separate question, answered by
the tables, and the answer there is that all eight assign sigmas larger than
their post-fit residuals support — the reported scheme by the second largest
factor.
