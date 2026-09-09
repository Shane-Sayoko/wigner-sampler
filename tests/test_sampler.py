"""Regression tests for mode selection and the abacus-fd mass convention."""
import unittest
from unittest.mock import patch

import numpy as np
from ase import Atoms, units

from wigner_sampler.sampler import AMU, ANGSTROM, H_BAR, WignerSampler


class WignerSamplerTests(unittest.TestCase):
    def setUp(self):
        self.atoms = Atoms('HCO', positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        self.frequencies = np.array([-119, -89, -22, -12, -10, 91, 380, 700, 900.])
        # Mix coordinates belonging to unequal atomic masses in an orthonormal
        # mode basis, as in a mass-weighted dynamical-matrix eigensystem.
        basis = np.eye(9)
        basis[[0, 6]] = (basis[[0, 6]] + np.array([1, -1])[:, None] * basis[[6, 0]]) / np.sqrt(2)
        self.modes = basis.reshape(9, 3, 3)

    def make_sampler(self, frequencies=None, modes=None):
        return WignerSampler(
            self.atoms,
            self.frequencies if frequencies is None else frequencies,
            self.modes if modes is None else modes,
        )

    def test_positive_rigid_residual_is_excluded(self):
        sampler = self.make_sampler()
        self.assertEqual(sampler.excluded_idx, list(range(6)))
        self.assertEqual(sampler.valid_idx, [6, 7, 8])

    def test_unsorted_frequencies_keep_matching_eigenvectors(self):
        permutation = np.array([7, 3, 8, 0, 6, 5, 1, 4, 2])
        sampler = self.make_sampler(self.frequencies[permutation], self.modes[permutation])
        np.testing.assert_array_equal(sampler.frequencies[sampler.valid_idx], [380, 700, 900])
        np.testing.assert_allclose(sampler.modes[sampler.valid_idx], self.modes[6:])

    def test_low_positive_internal_modes_are_sampled(self):
        frequencies = np.array([-6, -5, -4, -3, -2, -1, 10, 20, 30.])
        self.assertEqual(self.make_sampler(frequencies).valid_idx, [6, 7, 8])

    def test_remaining_nonpositive_frequency_is_rejected(self):
        for remaining in (-1., 0.):
            with self.subTest(remaining=remaining), self.assertRaisesRegex(ValueError, 'Non-positive'):
                self.make_sampler(np.array([-7, -6, -5, -4, -3, -2, remaining, 100, 200]))

    def test_mass_weighted_modes_keep_orthonormality_and_input(self):
        original = self.modes.copy()
        sampler = self.make_sampler()
        np.testing.assert_allclose(sampler.modes, original, atol=1e-15)
        matrix = sampler.modes.reshape(9, 9)
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(9), atol=1e-15)
        np.testing.assert_array_equal(self.modes, original)

    def test_generate_applies_inverse_mass_weighting_once(self):
        sampler = self.make_sampler()
        q, p = 2e-24, 3e-22
        with patch('numpy.random.normal', side_effect=[q, p, 0., 0., 0., 0.]):
            sample = sampler.generate()
        roots = np.sqrt(self.atoms.get_masses()[:, None] * AMU)
        displacement_m = (sample.positions - self.atoms.positions) * ANGSTROM
        velocity_ms = sample.get_velocities() * units.fs * 1e5
        np.testing.assert_allclose(displacement_m * roots, self.modes[6] * q, atol=1e-38)
        np.testing.assert_allclose(velocity_ms * roots, self.modes[6] * p, atol=1e-36)

    def test_wigner_widths_survive_mode_normalization(self):
        sampler = self.make_sampler()
        with patch('numpy.random.normal', side_effect=lambda mean, sigma: sigma):
            sample = sampler.generate()
        roots = np.sqrt(self.atoms.get_masses()[:, None] * AMU)
        q_vector = ((sample.positions - self.atoms.positions) * ANGSTROM * roots).ravel()
        p_vector = (sample.get_velocities() * units.fs * 1e5 * roots).ravel()
        basis = sampler.modes.reshape(9, 9)[sampler.valid_idx]
        omega = sampler.omegas[sampler.valid_idx]
        np.testing.assert_allclose(basis @ q_vector, np.sqrt(H_BAR / (2 * omega)), rtol=1e-12)
        np.testing.assert_allclose(basis @ p_vector, np.sqrt(H_BAR * omega / 2), rtol=1e-12)

    def test_incomplete_or_nonfinite_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, '3N'):
            self.make_sampler(self.frequencies[6:], self.modes[6:])
        bad = self.frequencies.copy()
        bad[0] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.make_sampler(bad)
        bad_modes = self.modes.copy()
        bad_modes[0] = 0
        with self.assertRaisesRegex(ValueError, 'nonzero'):
            self.make_sampler(modes=bad_modes)


if __name__ == '__main__':
    unittest.main()
