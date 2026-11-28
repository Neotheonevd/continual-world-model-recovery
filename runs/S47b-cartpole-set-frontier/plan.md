# S47 Match coverage of mixed safe and unsafe actions

S45 had only 6–11 training-buffer points per 256 examples at which the five-force action set contained multiple safe and at least one unsafe action. Test whether the coarsened objective's weak protection is due to this coverage. Admit up to 128 such examples into the common 256-example buffer. Both full and set-level distillation use exactly the same buffer. Train from the same prior and allow no phase-specific policy hint. Compare natural starts with a separate independent set of 128 states that have both multiple safe forces and some unsafe forces.

The two-point survival margin and lower-energy objective from S45 remain unchanged. Use four fresh seeds. This study probes a specified structural prerequisite, so report actual memory and evaluation coverage and do not infer natural-field frequency from enriched starts.
