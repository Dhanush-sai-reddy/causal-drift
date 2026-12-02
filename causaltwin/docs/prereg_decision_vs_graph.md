# Preregistration — Decision vs Graph on Causal Chambers

Committed BEFORE the first run.

## Question
Does a method's graph-recovery score predict whether its recommended fix works?

## Fixed design
- Learn the correlation baseline's graph on Chambers with the SAME KS+Bonferroni
  pipeline, but replace the KS statistic with a pooled observational correlation
  threshold (the actual failure mode the 108/108 arm exposes).
- Score that graph against the authors' 42-edge ground truth: directed F1 / SHD.
- Place next to: its decision outcome on the real v_mic arm (observed 1.0000
  failure over 108 rows) and our graph score (0.9880 / SHD 1) with our fix.
- No threshold tuning; the correlation graph uses |r| >= 0.1 on pooled rows,
  fixed here before the run.

## Ship rule (fixed)
Claim "decent graph score, bad decision" ONLY IF the correlation baseline's
directed F1 >= 0.5. Otherwise state "wrong on both" and do not oversell.
No post-run threshold changes.

## Not in scope
- No "spurious edge" overlay for v_mic — we have no ground truth for the
  baseline's edge. We report the observed arm outcome only.
- No claim of "novel" or "first".
