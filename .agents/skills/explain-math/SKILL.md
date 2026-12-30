---
name: explain-math
description: 'Use when writing a mathematical derivation or statistical explanation as a self-contained textbook-style document: explaining what a statistic means, deriving a correction factor, stating what an estimator should satisfy, or answering "what should we expect and why". Triggers on "explain the math", "write this out properly", "derive X", "what does this statistic mean", "textbook explanation", "explain-math".'
---

# Explain the math

A derivation is a **document**, not a chat reply and not a debugging log. It must
stand alone: a reader with the prerequisite background follows it without the
conversation that produced it.

The output is one markdown file in `docs/`, named `<TOPIC>_MATHEMATICS.md`, opened
in the `neptuneod-markdown` canvas. `docs/GAIA_WEIGHTING_MATHEMATICS.md` is the
existing example of the form.

This skill is about *how to write it correctly*. The mathematics itself is the
subject matter.

## 1. Fix the scope

One concept per document. If the request spans two ideas, split it or say which
one you are doing.

Before writing, state in one sentence what quantity is being explained and what
question it answers. If you cannot, the scope is not fixed yet.

## 2. Notation

Most errors in a derivation are notation errors, not algebra errors. These rules
are not stylistic.

**One symbol, one meaning, for the whole document.** Never reuse a symbol for a
different object in a later section, even if the context makes it "obvious".

**Separate the random variable from the realised value.** This is the single most
common failure. Write $X$ for the random variable and $x_{\text{obs}}$ for the
number computed from the data, and keep them distinct in every sentence. A
distribution's label is not a value: $\chi^2_\nu$ names a distribution with $\nu$
degrees of freedom, it does not mean "chi-squared divided by $\nu$". If a symbol
could be read as either, rename it.

**Define every symbol before first use**, in a table if there are more than a
handful. The table states the symbol, its meaning, and its type where that is not
obvious (scalar, vector, matrix, random variable).

**Spell out every abbreviation at first use.** No acronym appears before its
expansion. If an abbreviation is used only twice, do not introduce it.

**State what each subscript denotes.** $\sigma_{\text{assigned}}$ and
$\sigma_{\text{true}}$ are self-documenting; $\sigma_1$ and $\sigma_2$ are not.

## 3. Structure

The skeleton, in order:

1. **Setting and notation** — the problem, the objects, the symbol table.
2. **The object defined** — the quantity under discussion, derived from first
   principles rather than asserted.
3. **Its distribution or properties** — mean, variance, what it should satisfy
   under the stated hypothesis.
4. **The derived quantity** — the correction factor, the estimator, the test.
   Show the algebra, not just the result.
5. **Worked example** — real numbers, substituted step by step.
6. **Validity and assumptions** — what breaks the result, and what survives when
   it breaks.
7. **Summary** — a table of the quantities and their interpretations.

State assumptions where they are used, not in a disclaimer at the end.

## 4. Verify before writing

Every number in the document must be computed, not recalled. Every algebraic step
must be checked by substitution.

- **Compute the numbers.** Run the calculation. A number that was not computed
  does not go in the document.
- **Check the direction of every correction factor** by substituting a case whose
  answer you know. A reciprocal error is invisible on inspection and obvious on
  substitution.
- **Simulate any claim about a distribution.** If you assert a mean, a variance,
  or a tail probability, draw from it and confirm.
- **Check the algebra symbolically** where it is not trivial, or substitute
  numbers into both sides.

If a check fails, the document is wrong, not the check.

## 5. Write

- Prose between equations, not a wall of symbols. Each display equation is
  introduced by a sentence saying what it is for.
- Display math for anything that is referenced later; inline math for symbols.
- Bold for the term being defined.
- No hedging. "This is" or "this is not", not "this might be".
- No debugging narrative. The reader does not need the wrong turns, the failed
  attempts, or the corrections made along the way. State the correct result.

## 6. Render

Write the file, then open it:

```
open_canvas canvasId="neptuneod-markdown" instanceId="math-<topic>" input={"path": "docs/<TOPIC>_MATHEMATICS.md"}
```

The path is workspace-relative. Reuse the same `instanceId` to refresh an
existing panel.

Report the file path. Do not paste the whole document into the reply.

## Never

- The debugging journey. No "I first thought X, but actually Y". State Y.
- An unverified number, or an algebraic step asserted without derivation.
- A symbol used for two things, or a random variable confused with its
  realisation.
- An abbreviation before its expansion.
- A commit without explicit approval.
