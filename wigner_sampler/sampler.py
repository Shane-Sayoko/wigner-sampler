import numpy as np
from ase import units
from scipy import constants

# Physical constants (SI)
H_BAR = constants.hbar            
AMU = constants.atomic_mass      
ANGSTROM = 1e-10                 
C_LIGHT = constants.c            
K_B = constants.k                

class WignerSampler:
    """Sample a nonlinear molecule from mass-weighted abacus-fd eigenvectors.

    The complete 3N mode set is required. The six lowest signed frequencies
    are excluded as rigid motions; the remaining frequencies must be positive.
    """
    def __init__(self, atoms, frequencies, modes, temperature=0.0):
        self.atoms = atoms
        self.masses = atoms.get_masses()
        self.eq_coords = atoms.get_positions() 
        self.frequencies = np.asarray(frequencies, dtype=float)
        self.temperature = temperature

        nmodes = 3 * len(atoms)
        if self.frequencies.shape != (nmodes,) or nmodes <= 6:
            raise ValueError("Provide all 3N modes of a nonlinear molecule (3N > 6).")
        if not np.isfinite(self.frequencies).all():
            raise ValueError("Frequencies must be finite.")

        # Keep original mode indices so sorting cannot detach an eigenvector
        # from its frequency. No fixed frequency cutoff is applied.
        order = np.argsort(self.frequencies, kind='stable')
        self.excluded_idx = order[:6].tolist()
        self.valid_idx = order[6:].tolist()
        if np.any(self.frequencies[self.valid_idx] <= 0):
            raise ValueError("Non-positive vibrational frequency remains after excluding the six lowest modes.")

        # abacus-fd already diagonalizes the mass-weighted dynamical matrix.
        # Normalize without multiplying by sqrt(mass) a second time; generate()
        # applies the inverse mass weighting once to coordinates and velocities.
        self.modes = np.array(modes, dtype=float, copy=True)
        if self.modes.shape != (nmodes, len(atoms), 3):
            raise ValueError("Modes must have shape (3N, N, 3).")
        if not np.isfinite(self.modes).all():
            raise ValueError("Mode eigenvectors must be finite.")
        norms = np.linalg.norm(self.modes.reshape(nmodes, -1), axis=1)
        if np.any(norms == 0):
            raise ValueError("Mode eigenvectors must be nonzero.")
        self.modes /= norms[:, None, None]

        self.omegas = 2 * np.pi * C_LIGHT * (self.frequencies * 100.0)
        
    def generate(self, mode='uncorrelated'):
        """Generates a new sampled Atoms object."""
        Qs = np.zeros(len(self.frequencies))
        Ps = np.zeros(len(self.frequencies))
        
        for i in self.valid_idx:
            omega = self.omegas[i]
            
            # Wigner variance
            sigma_Q2 = H_BAR / (2.0 * omega)
            sigma_P2 = (H_BAR * omega) / 2.0
            
            # Temperature correction factor = coth(hbar*omega / 2kT)
            factor = 1.0
            if self.temperature > 1e-6:
                beta = 1.0 / (K_B * self.temperature)
                x = 0.5 * H_BAR * omega * beta
                factor = (np.exp(x) + np.exp(-x)) / (np.exp(x) - np.exp(-x)) if x < 50 else 1.0
                sigma_Q2 *= factor
                sigma_P2 *= factor
            
            sigma_Q = np.sqrt(sigma_Q2)
            sigma_P = np.sqrt(sigma_P2)
            
            # 1. Sample displacement Q
            Q = np.random.normal(0, sigma_Q)
            
            # 2. Sample momentum P
            if mode == 'correlated':
                e_avg = 0.5 * H_BAR * omega * factor
                pot = 0.5 * (omega**2) * (Q**2)
                if pot > e_avg:
                    Q *= np.sqrt(e_avg / pot)
                    pot = e_avg
                P = np.sqrt(2.0 * (e_avg - pot)) * (1 if np.random.random() > 0.5 else -1)
            else:
                P = np.random.normal(0, sigma_P)
                
            Qs[i], Ps[i] = Q, P
            
        # 3. Inverse transformation
        disp_m = np.zeros_like(self.eq_coords)
        velo_ms = np.zeros_like(self.eq_coords)
        m_factors = np.sqrt(self.masses[:, None] * AMU)
        
        for k in self.valid_idx:
            disp_m += (self.modes[k] * Qs[k]) / m_factors
            velo_ms += (self.modes[k] * Ps[k]) / m_factors
        
        new_atoms = self.atoms.copy()
        new_atoms.set_positions(self.eq_coords + (disp_m / ANGSTROM))
        new_atoms.set_velocities((velo_ms / 1e5) / units.fs)
        
        return new_atoms
