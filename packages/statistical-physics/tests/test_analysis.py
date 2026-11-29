import unittest

import numpy as np
from molecular_dynamics import analysis


class Diffusion(unittest.TestCase):
    def test_msd_of_ballistic_motion(self):
        rng = np.random.default_rng(0)
        vel = rng.normal(size=(30, 3))
        time = np.arange(21) * 0.1
        frames = time[:, None, None] * vel[None]
        msd = analysis.mean_squared_displacement(frames)
        np.testing.assert_allclose(msd, time[:11] ** 2 * np.sum(vel**2, axis=1).mean())

    def test_diffusion_recovers_the_einstein_slope(self):
        time = np.linspace(0, 10, 101)
        d, intercept = analysis.diffusion_coefficient(
            time, 6 * 0.037 * time + 0.2, 2, 10
        )
        self.assertAlmostEqual(d, 0.037, places=12)
        self.assertAlmostEqual(intercept, 0.2, places=10)

    def test_random_walk_gives_the_expected_d(self):
        # Gaussian steps of variance 2 D dt per axis give MSD = 6 D t.
        rng = np.random.default_rng(3)
        d_true, dt = 0.05, 0.1
        steps = rng.normal(scale=np.sqrt(2 * d_true * dt), size=(400, 200, 3))
        frames = np.cumsum(steps, axis=0)
        msd = analysis.mean_squared_displacement(frames)
        time = dt * np.arange(msd.size)
        d, _ = analysis.diffusion_coefficient(time, msd, 1, time[-1])
        self.assertAlmostEqual(d, d_true, delta=0.005)


class RadialDistribution(unittest.TestCase):
    def test_ideal_gas_gives_g_equal_to_one(self):
        rng = np.random.default_rng(5)
        box = 8.0
        frames = rng.uniform(0, box, size=(60, 200, 3))
        r, g = analysis.g_of_r(frames, box, n_bins=20)
        self.assertEqual(r.size, 20)
        np.testing.assert_allclose(g[5:], 1.0, atol=0.05)

    def test_simple_cubic_lattice_has_pairs_only_at_its_distances(self):
        box = 8.0
        grid = np.arange(4) * 2.0
        pos = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)
        r, g = analysis.g_of_r(pos[None], box, n_bins=80)
        # First neighbours sit at 2 and second neighbours at 2 sqrt(2).
        # No pair is closer than 2.
        self.assertEqual(g[r < 1.9].sum(), 0.0)
        self.assertGreater(g[np.abs(r - 2.0) < 0.05].max(), 5.0)
        self.assertGreater(g[np.abs(r - 2 * np.sqrt(2)) < 0.05].max(), 5.0)
        self.assertEqual(g[(r > 2.1) & (r < 2.7)].sum(), 0.0)


if __name__ == "__main__":
    unittest.main()
