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
    """Core sampler supporting zero/finite temperature and correlated/uncorrelated modes."""
    def __init__(self, atoms, frequencies, modes, temperature=0.0):
        self.atoms = atoms
        self.masses = atoms.get_masses()
        self.eq_coords = atoms.get_positions() 
        self.frequencies = frequencies
        self.temperature = temperature
        
        # Internal orthonormalization
        self.modes = []
        m_factors = np.sqrt(self.masses[:, None] * AMU)
        for k in range(len(modes)):
            e_k = modes[k] * m_factors
            norm = np.linalg.norm(e_k)
            if norm > 1e-30:
                e_k /= norm
            self.modes.append(e_k)
        self.modes = np.array(self.modes)
        
        self.omegas = 2 * np.pi * C_LIGHT * (frequencies * 100.0)
        self.valid_idx = [i for i, f in enumerate(frequencies) if f > 50.0]
        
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
