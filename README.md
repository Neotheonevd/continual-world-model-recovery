# What Continual World Models Forget in Closed-Loop Control

This project studies when updating an action-conditioned world model makes a previously solvable task harder. It distinguishes errors on fixed predictions, failure under a chosen recovery policy, and loss of every feasible continuation.

- [Latest manuscript](DRAFT.md)
- [Research question and derivations](CLOSED-LOOP-QUESTION.md)
- [Closed-loop audits](RECOVERY-RESULTS.md) and [visual results](VISUAL-RESULTS.md)
- [Reproduction instructions](REPRODUCE.md) and [run integrity checks](analysis/record_check.json)
- [Current research state](STATE.md) and [research log](LOG.md)

![Paired model-swapping and exact recoverability results](analysis/recovery_findings.png)

Each archived run includes its plan, seed-level configuration, source snapshot and status. The public benchmark protocol and locally derived metrics distinguish exact physically feasible actions from successful choices found by a finite search. Model checkpoints, downloaded third-party dependencies and live runtime logs are stored in the local experiment workspace.
