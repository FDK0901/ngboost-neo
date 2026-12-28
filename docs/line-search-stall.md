# The line search stall: findings

NGBoost's line search can reach a state in which it finds no step that lowers
the loss, takes a step anyway, and does the same in the iterations that follow.
This page records what was measured about it. Nothing here is changed in
ngboost-neo: its line search is the reference's, line for line.

**Decision (2026-12-28).** The behaviour stays as the reference has it. No change
is proposed to the reference either. Whether to stop such fits early will be
decided after a real use case has been fitted and its rankings and segments
compared; the section "What to look at in a real use case" lists what to check.

## What happens

The reference's `line_search` first doubles the scale of the step while the loss
falls, then halves it until one of two things is true:

```python
if norm < self.tol:                          # the step is shorter than tol (mean row norm)
    break
if np.isfinite(loss) and loss < loss_init:   # the step lowers the loss
    break
scale = scale * 0.5
```

When no step longer than `tol` lowers the loss, the search ends on the first
test and returns that scale, whether the step lowers the loss or not. The fit
then moves by `learning_rate` times the step. Two things can follow:

- The small step moves a few rows, the next trees are different, and the fit
  goes on. A run of such iterations then ends by itself.
- Every later iteration ends in the same way. The fit adds trees up to
  `n_estimators` and gains nothing: the step scale in `scalings` stays tiny and
  the training loss creeps up.

It was first seen here with NegativeBinomial in histogram mode (2,000 rows,
learning rate 0.05): from iteration 64 the scale is near 4e-6 and the training
loss is higher after each of the remaining 235 iterations.

## It is not special to one distribution

An example with the reference's release 0.7.1, which `tree_method="exact"`
reproduces bit for bit:

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from ngboost_neo import NGBClassifier

X, Y = load_breast_cancer(return_X_y=True)
model = NGBClassifier(n_estimators=1000, learning_rate=0.1, verbose=False, random_state=0).fit(X, Y)
losses = np.array(model.evals_result["train"]["LOGSCORE"])
print((np.diff(losses) > 0).sum(), losses.argmin())   # 969, 79
```

The training loss is lowest at iteration 79 and higher after 969 of the 1,000
iterations. Histogram mode behaves alike (916 of 1,000).

Measured on the reference (its `master` at commit `26960cb`, whose `line_search`
is that of 0.7.1) with diabetes, 3,000 rows of California housing, breast cancer
and wine, ten pairs of data set and distribution, a quarter of the rows held
out. A "failed search" is one that ended without a step that lowers the loss.

| | default settings (500 iterations, learning rate 0.01), 5 splits | long fits (2,000 iterations, learning rate 0.05), 2 splits |
|---|---|---|
| fits that ran to the end | 46 (4 on wine raise "The fit diverged") | 19 (1 raises) |
| fits with a failed search | 5 | 19 |
| runs of failed searches that ended in a successful one | 1, of 5 iterations | 307: median 8, 90 % of at most 162, longest 1123 |
| runs that lasted to the end of the fit | 4: of 88, 152, 233 and 355 iterations | 15: median 354, longest 1975 |

In eight long fits looked at for this, the held-out loss was lowest long before
the first failed search (iterations 22 to 324, against 123 to 1202), so a fit
that stops on a validation set does not get there.

## Why a search fails

The trees are fitted to the natural gradients of the rows, and a leaf predicts
their mean. A few rows with very large natural gradients (a parameter that the
data barely identify has a metric entry near the 1e-8 added to the diagonal)
can dominate the leaves they fall in. At the first failed search of seven fits:

- in four the loss did fall along the step, and the next halving, just below
  `tol`, would have lowered it;
- in three the loss rose along the step at any scale.

## What the paper and the history say

The paper describes the line search as "successive halving of ρ (starting with
ρ = 1) until the scaled gradient update results in a lower overall loss relative
to the previous iteration". It has no step that does not lower the loss and no
rule to end a fit: the number of stages is chosen on a validation set. The exit
at `tol` has been in the reference's code since its first commit (2018-07-18:
`if new_loss < loss_init or norm < 1e-5: break`), as the guard that ends the
halving. So the stall is a by-product of that guard. The paper neither intends
nor forbids it, and the same goes for any rule that would stop it.

## Remedies that were tried

All on a copy of the reference, compared with the unchanged reference.

**Refuse a step that raises the loss, and end the fit.** Too early. One fit with
the default settings (diabetes, Gamma) had five failed searches in a row, went
on, and lowered both its training and its held-out loss afterwards. Long fits
on California housing have runs of up to 34 failed searches and go on each
time, their training loss falling from -0.64 to -0.86 and -0.93.

**Go on halving below `tol` while the loss falls along the step.** The fits then
take 80 to 160 very short steps without progress and end at the same training
loss.

**End the fit after 100 failed searches in a row, and change nothing else.** A
fit that ends this way is the first part of the unchanged fit, bit for bit; a
fit with fewer than 100 in a row does not change. It ends 17 of the 65 fits
above early (3 with the default settings, 14 long ones). It does not make a
stalled fit progress, and it does nothing about failed searches that come one
at a time (NegativeBinomial on 2,000 synthetic rows has 19 of them in 400
iterations, one of which raises the training loss by 0.21).

| fit (training rows; iterations × learning rate) | iterations | training loss | held-out loss | seconds |
|---|---|---|---|---|
| diabetes, Normal (331; 2000 × 0.05) | 2000 → 1012 | 3.6299 → 3.6319 | 42.815 → 42.631 | 6.0 → 2.3 |
| diabetes, LogNormal (331; 2000 × 0.05) | 2000 → 949 | 3.8626 → 3.8769 | 18.526 → 17.638 | 6.8 → 2.7 |
| diabetes, Laplace (331; 2000 × 0.05) | 2000 → 368 | 4.4556 → 4.5593 | 6.646 → 6.318 | 6.5 → 0.9 |
| diabetes, Gamma (331; 2000 × 0.05) | 2000 → 223 | 5.1875 → 5.2735 | 5.733 → 5.585 | 6.3 → 0.6 |
| California housing, Normal and LogNormal (3000; 1500 × 0.1) | unchanged | | | |
| breast cancer, Bernoulli (426; 2000 × 0.1) | 2000 → 144 | 0.0115 → 0.0115 | 0.1881 → 0.1877 | 3.5 → 0.3 |

(Unchanged reference → with the rule. The reference's later iterations can
still lower the training loss, as for Laplace, while the held-out loss rises.)

## Rankings and segments

This is the reason nothing was changed. On the held-out quarter, for the 17
fits that the rule of 100 ends early:

- The 3 fits with the default settings: the same AUC, the same predicted class
  for every row, a rank correlation of 1.0000 between the two models'
  probabilities.
- The 14 long fits: the rank correlation of the predicted mean with the target
  (the AUC for breast cancer) is higher with the rule in 8, lower in 2 (by
  0.0022 at most) and equal in 4; the largest gain is 0.026.
- The two models order the rows differently, though. In 5 of the 14, between
  5 % and 33 % of the held-out rows are in another decile of the predicted mean,
  and the top decile shares 73 % to 97 % of its rows. (The test sets are small:
  111 rows for diabetes.)

So such a rule does not make rankings worse where it was measured, but a
project with segments built on a long fit would see rows move when it fits
again, and code that counts on `n_estimators` trees would get fewer.

## What to look at in a real use case

1. Does the fit get there at all? With all the rows in every iteration, count
   the iterations after which the training loss was not lower, and their runs:

   ```python
   losses = np.asarray(next(iter(model.evals_result["train"].values())))
   stuck = np.diff(losses) >= 0
   print(stuck.sum(), "of", len(stuck), "| lowest loss at iteration", losses.argmin(),
         "| smallest scale", min(model.scalings))
   ```

   (With `minibatch_frac` below 1 the loss of one batch is not comparable with
   that of the next; look at `scalings` then.)
2. Where is the validation loss lowest, against the first long run? If early
   stopping ends the fit before it, nothing below matters.
3. If the fit goes through long runs: the predictions at the iteration where a
   run of 100 begins (`max_iter=`) against those of the whole fit, on held-out
   data. For rankings, the rank correlation with the target and between the two;
   for segments, the share of rows that keep their decile and the overlap of the
   top one.
4. The cost: the time of the iterations that gain nothing, and the trees they
   add to every prediction.
