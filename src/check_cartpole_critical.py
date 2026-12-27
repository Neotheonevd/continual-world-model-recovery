"""CPU regression checks. Run python src/check_cartpole_critical.py from the repository."""
import numpy as np
import torch

import balance
import cartpole
from cartpole_critical import (CFG, T, Cohort, fork, gradients, score_pairs, reach,
                               projection, compare_scales)
from critical_margin import correct, select
from types import SimpleNamespace


def check():
    torch.set_num_threads(2)
    seed, rollout_seed = 907, 907333
    net, base, v, d, _, _ = fork(seed)
    old = CFG["old_regimes"][0]
    env = cartpole.create(old)
    try:
        assert reach.verify([env], seed) <= 1e-12
        cohort = Cohort(net, base, env, CFG["mpc_trials_per_regime"], rollout_seed)
        with torch.no_grad():
            reference = cartpole.control(net, base, "cartpole", [old], rollout_seed, "cpu")
        assert abs(reference["mpc_final"] - (1.-cohort.ok.mean())) < 1.e-12
        for frozen in (False, True):
            first, lost, gained = cohort.rollout(base, frozen, all_starts=True)
            assert not lost.any() and not gained and np.all(first == T)
        # Batched suffix calculation must agree with separate physical rollouts
        # from the same prefixes and indexed random draws.
        needed = np.zeros((T, cohort.n), bool)
        for i in range(3):
            needed[15+i, cohort.ids[i]] = True
        for frozen in (False, True):
            b = cohort.labels(needed, frozen)
            assert not (b & ~needed).any()
            for t, i in zip(*np.where(needed)):
                env.state = cohort.states[t, i][cartpole.ORDER].copy()
                env.steps_beyond_terminated = None
                action = -cohort.act[t, i]
                for j in range(t, T):
                    _, _, dead, _, _ = env.step(int(action > 0))
                    if dead or j == T-1:
                        break
                    state = np.asarray(env.state)[cartpole.ORDER][None]
                    action = cohort.plan(base, j+1, state, np.array([i]), frozen)[0]
                assert b[t, i] == dead
        cohort.margins(v, d)
        t, i = [u[:12] for u in np.where(np.isfinite(cohort.m))]
        args = cohort.pairs(t, i)
        jac = gradients(net, base, v, *args)
        np.testing.assert_allclose((jac @ d).numpy(),cohort.dm[t,i],atol=2.e-5,rtol=1.e-4)
        args64 = [a.double() for a in args]
        def gap(a):
            return score_pairs(net, base, v.double()+a*d.double(), *args64).numpy()
        np.testing.assert_allclose((gap(1e-5)-gap(-1e-5))/2e-5,cohort.dm[t,i],atol=2.e-5,rtol=1.e-4)
        z, log = projection(cohort, np.zeros_like(needed), v, d,
                            SimpleNamespace(max_rows=192,strength=.1,floor=.0001))
        assert torch.equal(z, d) and log["gap"] == 0
        x, cert = correct([-1.], [.2], [[1.]], [1.], 1, .1)
        assert np.isclose(x[0], -.15) and cert["gap"] < 1e-8
        y = np.zeros((100,3), int)
        y[:,2] = 1
        chosen, gate = select(y,[0,1,2])
        assert chosen == 1 and not gate["accepted"][2]
        print("PASS: C12/Gymnasium, paired draws, fork labels, JVP/finite differences, QP and gate")
    finally:
        env.close()


if __name__ == "__main__":
    check()
