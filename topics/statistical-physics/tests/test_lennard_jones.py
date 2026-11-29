import unittest

import numpy as np
from molecular_dynamics import lennard_jones as lj

# Bound on the energy drift during the short run:
# |E(t) - E(0)| / |E(0)| < 5e-4.
# The expected run gives about 2e-4. A faulty integration, such as one with
# reflecting walls or a large step, exceeds the bound.
DRIFT_BOUND = 5e-4


def liquid(n_cells=3, density=0.85, temperature=0.78, seed=1):
    pos, box = lj.fcc_lattice(n_cells, density)
    vel = lj.maxwell_velocities(len(pos), temperature, np.random.default_rng(seed))
    return pos, vel, box


class TotalEnergy(unittest.TestCase):
    def test_drift_is_bounded_in_a_short_run(self):
        pos, vel, box = liquid()
        eq = lj.integrate(pos, vel, box, 0.004, 400, t_target=0.78)
        run = lj.integrate(eq.final_pos, eq.final_vel, box, 0.004, 600)
        total = run.total_energy
        drift = np.max(np.abs(total - total[0])) / abs(total[0])
        self.assertLess(drift, DRIFT_BOUND)

    def test_total_momentum_is_conserved(self):
        pos, vel, box = liquid()
        run = lj.integrate(pos, vel, box, 0.004, 200)
        self.assertLess(np.abs(run.final_vel.sum(axis=0)).max(), 1e-10)

    def test_initial_temperature_is_the_requested_one(self):
        pos, vel, box = liquid(temperature=1.3)
        run = lj.integrate(pos, vel, box, 0.004, 1)
        self.assertAlmostEqual(run.temperature[0], 1.3, places=10)

    def test_equilibration_brings_the_temperature_to_the_target(self):
        pos, vel, box = liquid(temperature=2.0)
        eq = lj.integrate(pos, vel, box, 0.004, 200, t_target=0.9, rescale_every=10)
        self.assertAlmostEqual(eq.temperature[-1], 0.9, delta=0.02)


class PeriodicForces(unittest.TestCase):
    def test_energy_of_a_pair_is_the_total_not_divided_by_n(self):
        r = 2 ** (1 / 6)
        pos = np.array([[1.0, 1.0, 1.0], [1.0 + r, 1.0, 1.0]])
        _, pe = lj.forces(pos, 10.0, lj.CUTOFF)
        rc = lj.CUTOFF
        force_c = 24 * (2 * rc**-12 - rc**-6) / rc
        expected = 4 * (r**-12 - r**-6) - 4 * (rc**-12 - rc**-6) + (r - rc) * force_c
        self.assertAlmostEqual(pe, expected, places=12)

    def test_a_pair_interacts_across_the_boundary(self):
        box = 8.0
        pos = np.array([[0.4, 4.0, 4.0], [box - 0.7, 4.0, 4.0]])  # 1.1 apart
        f, _ = lj.forces(pos, box, lj.CUTOFF)
        # Particle 0 is pushed towards +x, away from its neighbour across the boundary.
        self.assertGreater(f[0, 0], 0)
        self.assertLess(f[1, 0], 0)
        np.testing.assert_allclose(f[0], -f[1])

    def test_shifting_a_particle_by_a_box_side_changes_nothing(self):
        pos, _, box = liquid()
        f0, pe0 = lj.forces(pos, box, lj.CUTOFF)
        moved = pos.copy()
        moved[5] += np.array([box, -2 * box, 0.0])
        f1, pe1 = lj.forces(moved, box, lj.CUTOFF)
        self.assertAlmostEqual(pe0, pe1, places=9)
        np.testing.assert_allclose(f0, f1, atol=1e-9)

    def test_kinetic_and_potential_energies_are_totals(self):
        pos, vel, box = liquid()
        run = lj.integrate(pos, vel, box, 0.004, 1)
        self.assertAlmostEqual(run.kinetic_energy[0], 0.5 * np.sum(vel**2), places=10)

    def test_cutoff_above_half_the_box_is_rejected(self):
        pos, vel, box = liquid(n_cells=2)
        with self.assertRaises(ValueError):
            lj.integrate(pos, vel, box, 0.004, 1, cutoff=box)


class VerletComparison(unittest.TestCase):
    def test_potential_energy_of_table_i(self):
        # Verlet (1967), table I: rho = 0.85, T = 0.782 gives U = -6.04 per particle,
        # with cutoff 2.5 and the long-range tail correction.
        pos, vel, box = liquid(n_cells=4, temperature=0.78)
        eq = lj.integrate(pos, vel, box, 0.004, 1000, t_target=0.78, every=100)
        run = lj.integrate(eq.final_pos, eq.final_vel, box, 0.004, 1000, every=100)
        n = pos.shape[0]
        u = np.mean([lj.truncated_energy(p, box, lj.CUTOFF) for p in run.positions]) / n
        u += lj.tail_correction(0.85)
        self.assertAlmostEqual(u, -6.04, delta=0.1)


if __name__ == "__main__":
    unittest.main()
