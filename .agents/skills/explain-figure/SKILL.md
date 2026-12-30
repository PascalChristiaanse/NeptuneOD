---
name: explain-figure
description: 'Use when writing the academic prose that reads a finished figure or a set of figures: what it plots, what it shows, what it means, and what it does not show. Triggers on "explain this figure", "write up the figure", "analyse the figure", "what does this figure show", "figure discussion", "results section for these figures", "explain-figure".'
---

# Explain a figure

The output is a **document**, not a chat reply. It must stand alone: a reader who
has the figure in front of them follows the argument without the conversation that
produced it.

Two files in `docs/`:

- `<TOPIC>_ANALYSIS.md` — the analysis, opened in the `neptuneod-markdown` canvas.
- `<TOPIC>_ANALYSIS.tex` — the same analysis as LaTeX body text, with the figure
  float. Ready to paste into a chapter.

The markdown and the `.tex` say the same thing. The `.tex` is not a summary.

`docs/` is tracked and `results/` is not, so the document is committed material
that cites artifacts which are not. Name the artifact by its path and its
`git_commit`; do not assume the reader has the file.

This skill is about *reading a figure and writing it up*. Making the figure is
`add-figure`; deriving the mathematics behind it is `explain-math`.

## 1. Fix the scope

One question per document. A set of figures belongs in one document only when the
figures answer the same question from different angles — the five systematics
diagnostics of one body, the same diagnostic for three bodies. Otherwise split it.

State the question in one sentence before writing. If you cannot, the scope is not
fixed yet.

## 2. Look before writing

This step cannot be skipped. A figure described from its config alone is a
description of the code, not of the plot, and the two disagree more often than not.

For each figure, in this order:

1. **Open it.** `open_canvas canvasId="neptuneod-figure" instanceId="fig-<figure>"
   input={"path": "results/<stage>/figures/<figure>/<stage>_<figure>.fig"}`. Look at
   the panels, the axes, the annotations, the guides.
2. **Read `config.yaml`** in the same directory. It says what the figure *is*: the
   plotter, the unit, the thresholds, the annotation settings, the input paths.
3. **Read `metadata.yaml`** for the `git_commit`. The document names the state of
   the code it describes.
4. **Read `run.log`** for the inputs actually loaded and the run that produced the
   file. It does not carry the sample size; that comes from the table or the
   annotation.
5. **Find the table** in `results/<stage>/tables/` that quantifies the same thing.
   The figure shows shape; the table carries the numbers. Quote the table rather
   than reading a value off the plot.
6. **`pdftotext` the PDF** to confirm the annotations say what they appear to say.
   A label read at 100 dpi is a guess.

A claim that is not visible in the figure, or in a table or log the figure was
drawn from, does not go in the document.

## 3. Structure

1. **The question** — what the figure is for, in one paragraph.
2. **What is plotted** — the quantity, the axes, the unit, the sample, the
   reduction. Not a caption restatement: the reader needs to know what one mark on
   the page represents, and what was averaged, binned or whitened to produce it.
3. **How to read it** — what the panels, colours, bands, guides and annotations
   encode, and which of them are conventions rather than data.
4. **What it shows** — the observation, most important first. Each claim tied to a
   visible feature or a quoted number.
5. **What it means** — the interpretation, and the alternative it rules out.
6. **What it does not show** — the confounds, the sample limits, the reading that
   would change if a number moved.
7. **Summary** — a short paragraph, not a bullet list.

For a set: one section per figure, then a synthesis section that says only what the
set says *together* and no single figure says alone. If the synthesis repeats the
per-figure sections, delete it.

## 4. Tone

Scientific and accessible. The test for every word is whether a reader outside the
subfield would have to look it up, and whether a simpler word would have said the
same thing. A word chosen because it sounds impressive is a word removed.

| Instead of | Write |
|---|---|
| utilise, employ, leverage | use |
| demonstrate, elucidate, evidence (verb) | show |
| approximately, on the order of | about, roughly |
| a majority of, a plethora of | most, many |
| owing to the fact that, in light of the fact that | because |
| prior to, subsequent to | before, after |
| it is worth noting that, it should be emphasised that | (delete) |
| interestingly, remarkably, notably | (delete, or say why it matters) |
| robust, novel, powerful, compelling | (say what it survives, or delete) |
| significant | only when a test says so; otherwise "large" or "clear" |
| exhibits a tendency to | tends to |

The rules that matter more than the table:

- **One idea per sentence.** Two "and"s and a "which" is three sentences.
- **No nominalisation.** "We measure the offset", not "a measurement of the offset
  is performed".
- **No hedging chains.** "may possibly suggest" is "suggests" or "does not".
- **Active voice where the actor matters.** "The fit removes the annual term", not
  "the annual term is removed by the fit".
- **Define a term once, then reuse it.** Do not rotate synonyms for variety; in
  technical prose a synonym reads as a different thing.
- **Every number gets a unit and a comparison.** "0.67" means nothing; "0.67,
  against 0.12 in the other component" means something.
- **Prose, not bullets.** A thesis section is paragraphs. Bullets are for
  inventories, not for argument.
- **Say the conclusion, then support it.** Do not build to a reveal.

The difference, on the Triton periodogram:

> It is worth noting that the periodogram exhibits a highly significant peak at
> approximately 363 days, which is indicative of the presence of an annual
> systematic. Furthermore, the across-scan component demonstrates a markedly
> reduced peak power, thereby suggesting that the systematic is predominantly
> aligned with the along-scan direction.

> The along-scan residuals peak at 361 d with a power of 0.67 and a false-alarm
> probability of $9\times10^{-11}$: a year-long signal that noise does not
> produce. The across-scan residuals peak at 432 d with a power of 0.12 and a
> false-alarm probability of 0.91, which is what a noise realisation looks like.
> The systematic is along-scan.

The second says the same thing in fewer words, and every claim in it can be checked
against the figure and the table.

## 5. Numbers

- Quote the table when a table exists.
- Compute when it does not, and say in the document where the number came from:
  which artifact, which reduction. Add no persistent script.
- Never quote a number that was not read or computed.
- Check the direction of every comparison by substituting a case whose answer is
  known. A reciprocal error is invisible on inspection and obvious on substitution.

**The figure and the table can disagree, and that is not a bug.** They are separate
rules with separate configs, so a figure may sample a finer grid, use a different
threshold, or reduce a different subset. The Triton periodogram peaks at 363 d in
the figure and 361 d in the table, because the figure samples 800 frequencies per
decade and the table uses the default 50. Quote the table for the number, the
figure for the shape, and when the two differ, say which one you are quoting and
why they differ. Do not silently pick one.

## 6. The `.tex` fragment

Written by hand — there is no pandoc here. It contains:

- `\begin{figure}` with `\includegraphics` pointing at the figure PDF, a `\caption`
  that states what is plotted, and `\label{fig:<topic>}`.
- The prose as LaTeX body text: `\section` / `\subsection`, `$...$` for symbols,
  `\%` and `\_` escaped.
- `\input{}` of the existing table `.tex` when the analysis quotes one. The table
  already has an owner; do not re-typeset it. A table config with one writer style
  writes `<name>.tex`; one with several writes `<name>_<style>.tex`.

## 7. Render

Write both files, then open the markdown:

```
open_canvas canvasId="neptuneod-markdown" instanceId="fig-<topic>" input={"path": "docs/<TOPIC>_ANALYSIS.md"}
```

The path is workspace-relative. Reuse the same `instanceId` to refresh an existing
panel.

The markdown canvas serves only `/content` and `/`, so an embedded `![](path)`
image does not render — the request 404s. Reference the figure by path; the figure
is viewed in the figure canvas. The renderer also reads `_..._` as emphasis, so a
path with underscores inside `![](...)` is mangled even before it 404s.

Report both file paths. Do not paste the document into the reply.

## Never

- A claim that is not visible in the figure or in a table or log behind it.
- A caption restated as prose.
- A word chosen for its sound.
- A number that was not read or computed.
- A bullet list where an argument belongs.
- A commit without explicit approval.
