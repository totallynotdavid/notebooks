import unittest

import numpy as np
from molecular_dynamics import tight_binding as tb

P = tb.POTASSIUM
ARGS = (P.a, P.xi, P.r0, P.p, P.q)


def irregular_cluster():
    rng = np.random.default_rng(2)
    return tb.regular_simplex(4, 4.4) + rng.normal(scale=0.15, size=(4, 3))


class Forces(unittest.TestCase):
    def test_force_is_minus_the_energy_gradient(self):
        pos = irregular_cluster()
        _, f = tb.energy_and_forces(pos, *ARGS)
        h = 1e-5
        for i in range(4):
            for k in range(3):
                up, down = pos.copy(), pos.copy()
                up[i, k] += h
                down[i, k] -= h
                e_up, _ = tb.energy_and_forces(up, *ARGS)
                e_down, _ = tb.energy_and_forces(down, *ARGS)
                self.assertAlmostEqual(f[i, k], -(e_up - e_down) / (2 * h), places=7)

    def test_total_force_is_zero(self):
        _, f = tb.energy_and_forces(irregular_cluster(), *ARGS)
        np.testing.assert_allclose(f.sum(axis=0), 0.0, atol=1e-12)


class Energy(unittest.TestCase):
    def test_dimer_minimum_sits_at_the_analytical_distance(self):
        # For N = 2 the minimum of A e^{-p x} - xi e^{-q x} satisfies
        # e^{-(p-q) x} = q xi / (p A), with x = r / r0 - 1.
        x = -np.log(P.q * P.xi / (P.p * P.a)) / (P.p - P.q)
        expected = P.r0 * (1 + x)
        d = np.linspace(3.5, 5.0, 3001)
        e = [tb.energy_per_atom(tb.regular_simplex(2, r)) for r in d]
        self.assertAlmostEqual(d[np.argmin(e)], expected, delta=1e-3)

    def test_more_neighbours_bind_more_per_atom(self):
        # The second-moment square root makes bonding grow with coordination.
        minima = []
        for n in (2, 3, 4):
            d = np.linspace(3.5, 5.5, 400)
            minima.append(min(tb.energy_per_atom(tb.regular_simplex(n, r)) for r in d))
        self.assertGreater(minima[0], minima[1])
        self.assertGreater(minima[1], minima[2])


class Dynamics(unittest.TestCase):
    def test_total_energy_is_conserved_during_vibration(self):
        rng = np.random.default_rng(4)
        pos = tb.regular_simplex(4, 4.3) + rng.normal(scale=0.1, size=(4, 3))
        vel = rng.normal(scale=0.01, size=(4, 3))
        vel -= vel.mean(axis=0)
        ke, pe = tb.integrate(pos, vel, dt=0.5, n_steps=2000)
        total = ke + pe
        self.assertLess(np.max(np.abs(total - total[0])), 1e-4)  # eV
        self.assertGreater(np.ptp(pe), 10 * 1e-4)  # the cluster does vibrate


if __name__ == "__main__":
    unittest.main()
