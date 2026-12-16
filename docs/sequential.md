# Sequential decisions: causality and evaluation

Three quantities must not be confused:

* **Learned target**: what the policy outputs, e.g. the order `o[t]` or the
  first-hour storage level. It is fixed by a hard equality.
* **Optimized operating action**: what the optimizer chooses given the targets,
  e.g. expedites, hour-2 power or surplus/shortage. It is free recourse.
* **Realized next state**: what actually happens, e.g. inventory after demand,
  which feeds the next decision.

## Information sets

A policy may use only information available when its target is decided.
`examples/logistics.py` documents the chronology of each period. Its feature at
day `t` holds yesterday's demand, today's leading indicator and the calendar,
never day `t`'s demand. Tests enforce this:

* `test_logistics_features_are_causal`: changing demand from day `t` onwards leaves
  the features of days `≤ t` unchanged.
* `test_logistics_shared_prefix_leaves_early_targets_unchanged`: two paths with a
  shared history and different unobserved suffixes get identical early orders.
* `test_logistics_hidden_state_reset_and_batch_independence`: the GRU starts from
  a zero state for every trajectory, and batching does not leak between paths.
* Feature normalization is fitted on training paths only.

## Full-path training vs closed-loop evaluation

Training solves one QP per **full path**, with orders fixed by the policy. The
recourse (expedites, backlogs) in that QP is chosen knowing the **whole** demand
path. That is perfect foresight for the free decisions, so its value is *not* the
cost of an implementable policy. The target gradient of the full-path value is a
useful training signal. It generally differs from the gradient of the realized
closed-loop cost, because the recourse anticipates future demand.

The example therefore also runs a **stage-by-stage** closed-loop evaluation.
Each period, a separate cuOpt stage model (`build_stage_layer`) chooses that
period's expedites from the realized state and today's demand only, with a linear
cost-to-go proxy for backlog. The realized next state is passed on, and true costs
are summed. Reported metrics are kept separate (256 held-out paths, seed 0,
30 epochs, RTX 500 Ada):

| metric | value |
|---|---|
| full-path held-out cost (perfect-foresight recourse, **not implementable**) | 173.30 |
| closed-loop held-out cost, GRU policy | 176.81 |
| closed-loop held-out cost, constant-order baseline | 211.78 |
| backlog units per path, GRU / baseline | 0.74 / 1.36 |

The closed-loop cost is never below the full-path cost for the same orders
(`test_logistics_closed_loop_state_feedback_and_ordering`).

## Hydrogen chronology

The first-hour storage target sees only the first-hour price. Hour-2 power is
recourse that legitimately sees the realized hour-2 price. The four-path
benchmark (369.75, targets 600 kg and 460 kg) is the best **non-anticipative**
policy. It is verified independently with a coupled cuOpt scenario-tree QP; the
learned policy reaches about 370.3.
