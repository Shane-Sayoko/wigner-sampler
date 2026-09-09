"""Test the per-species velocity association in native STRU output."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from ase import Atoms

from wigner_sampler.generator import _restore_per_atom_velocities


class NativeVelocityTests(unittest.TestCase):
    def test_interleaved_atoms_follow_native_species_order(self):
        atoms = Atoms('CHCH')
        velocity = np.arange(12, dtype=float).reshape(4, 3) * 0.001
        atoms.set_velocities(velocity)
        # Native STRU groups species, while input atoms may be interleaved.
        native = '''ATOMIC_SPECIES
C 12 C.upf
H 1 H.upf

ATOMIC_POSITIONS
Direct

C
0.0
2
0.1 0.2 0.3 1 0 1 v 0 0 0 mag 0.0
0.4 0.5 0.6 1 1 1 v 0 0 0 mag 0.0

H
0.0
2
0.7 0.8 0.9 1 1 1 v 0 0 0 mag 0.0
0.2 0.3 0.4 0 1 0 v 0 0 0 mag 0.0
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'STRU'
            path.write_text(native)
            _restore_per_atom_velocities(path, atoms)
            actual = [line.split() for line in path.read_text().splitlines() if ' v ' in line]
            before = [line.split() for line in native.splitlines() if ' v ' in line]
            for row, original, atom_index in zip(actual, before, [0, 2, 1, 3]):
                self.assertEqual(row[:7], original[:7])
                self.assertEqual(row[10:], original[10:])
                np.testing.assert_allclose(np.array(row[7:10], dtype=float), velocity[atom_index])

    def test_inconsistent_species_count_fails_before_rewriting(self):
        atoms = Atoms('CH')
        atoms.set_velocities(np.zeros((2, 3)))
        native = 'ATOMIC_POSITIONS\nDirect\nC\n0\n2\n0 0 0 1 1 1 v 0 0 0\n'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'STRU'
            path.write_text(native)
            with self.assertRaisesRegex(ValueError, 'atom count'):
                _restore_per_atom_velocities(path, atoms)
            self.assertEqual(path.read_text(), native)


if __name__ == '__main__':
    unittest.main()
