# S50 Protect the decision rule when a probabilistic constraint is too weak

S47b's exact-set KL allows lower energy, but fails the survival margin on independently sampled mixed-action states. It controls total unsafe probability. A globally low unsafe mass can still contain the single highest-scoring action. Test an explicit best-safe versus best-unsafe margin, with no penalty for relative scores within the safe set. Train with the same 256 examples and memory coverage as the full and set-distillation controls.

Keep the natural and mixed-action hold-outs, the survival tolerance of two points against complete distillation, and the separate energy objective. Instrument predicted unsafe mass and the fraction of greedy decisions taking an unsafe action at the first step. This diagnostic addresses a particular activation and label mismatch, not a claim of generality. Four fresh seeds, replay capacity and training budgets unchanged from S47b.
