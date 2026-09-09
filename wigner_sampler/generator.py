import os
import shutil
from pathlib import Path
import numpy as np
from ase.io import read, write
from .reader import AbacusVibReader
from .sampler import WignerSampler

# UNIT_V handling
try:
    from ase.io.abacus import UNIT_V
except ImportError:
    UNIT_V = 222.718


def _restore_per_atom_velocities(path, atoms):
    """Restore velocity fields using the atom indices within each species.

    Some ASE ABACUS writers restart the velocity index at zero for each
    species. Keep ASE's native structure output, but fill the velocity fields
    from the matching atoms. ``atoms`` must already carry native STRU velocity
    units, as passed to the ASE writer.
    """
    path = Path(path)
    lines = path.read_text().splitlines(keepends=True)
    header = next(i for i, line in enumerate(lines) if line.strip() == 'ATOMIC_POSITIONS')
    cursor = header + 1

    def next_data_line():
        nonlocal cursor
        while cursor < len(lines):
            index = cursor
            cursor += 1
            if lines[index].strip() and not lines[index].lstrip().startswith('#'):
                return index
        raise ValueError('Incomplete ATOMIC_POSITIONS in generated STRU.')

    next_data_line()  # Retain ASE's coordinate-system declaration.
    symbols = np.asarray(atoms.get_chemical_symbols())
    velocities = atoms.get_velocities()
    written = set()
    while len(written) < len(atoms):
        species = lines[next_data_line()].strip()
        indices = np.flatnonzero(symbols == species).tolist()
        next_data_line()  # Species magnetization.
        count = int(lines[next_data_line()].strip())
        if not indices or count != len(indices) or written.intersection(indices):
            raise ValueError('Unexpected species or atom count in generated STRU.')
        for atom_index in indices:
            line_index = next_data_line()
            fields = lines[line_index].split()
            velocity_index = fields.index('v')
            if len(fields) < velocity_index + 4:
                raise ValueError('Incomplete velocity field in generated STRU.')
            fields[velocity_index + 1:velocity_index + 4] = [
                format(value, '.17g') for value in velocities[atom_index]
            ]
            lines[line_index] = ' '.join(fields) + '\n'
        written.update(indices)
    path.write_text(''.join(lines))


def generate_trajectories(
    input_dir=".",
    output_dir=".",
    num_samples=100,
    temp=0.0,
    mode='uncorrelated',
    kpt_dir=None
):
    """
    Generate FSSH trajectories.
    
    Args:
        input_dir (str): Directory containing vibration.log, INPUT, STRU.
        output_dir (str): Directory where 'Trajs' folder will be created.
        num_samples (int): Number of trajectories to generate.
        temp (float): Temperature for Wigner sampling.
        mode (str): 'uncorrelated' or 'correlated'.
        kpt_dir (str): Optional directory containing KPT template.
    """
    vib_log = os.path.join(input_dir, "vibration.log")
    input_template = os.path.join(input_dir, "INPUT")
    stru_template = os.path.join(input_dir, "STRU")
    
    target_root = os.path.join(output_dir, "Trajs")
    if not os.path.exists(target_root):
        os.makedirs(target_root)

    print(f"Loading equilibrium structure and vibration data from {input_dir}...")
    
    # 1. Initialize Sampler
    atoms = read(stru_template, format='abacus', verbose=True)
    pp = atoms.info.get('pp')
    basis = atoms.info.get('basis')
    
    freqs, modes = AbacusVibReader.read_vibration_log(vib_log)
    sampler = WignerSampler(atoms, freqs, modes, temperature=temp)

    # 2. Check templates
    if not os.path.exists(input_template):
        raise FileNotFoundError(f"INPUT template not found: {input_template}")
    
    kpt_template = None
    if kpt_dir:
        kpt_template = os.path.join(kpt_dir, "KPT")
        if not os.path.exists(kpt_template):
            print(f"Warning: KPT template not found in {kpt_dir}. Skipping KPT generation.")
            kpt_template = None

    # 3. Generate Trajectories
    print(f"Generating {num_samples} trajectories in {target_root}...")
    for i in range(1, num_samples + 1):
        traj_dir = os.path.join(target_root, f"Traj_{i}")
        if not os.path.exists(traj_dir):
            os.makedirs(traj_dir)

        # A. Sample STRU
        sample_atoms = sampler.generate(mode=mode)
        stru_path = os.path.join(traj_dir, "STRU")
        
        write_atoms = sample_atoms.copy()
        write_atoms.set_velocities(sample_atoms.get_velocities() / UNIT_V)
        write(stru_path, write_atoms, format='abacus', pp=pp, basis=basis, init_vel=True)
        _restore_per_atom_velocities(stru_path, write_atoms)

        # B. Copy INPUT
        shutil.copy(input_template, os.path.join(traj_dir, "INPUT"))

        # C. Copy KPT (If requested and exists)
        if kpt_template:
            shutil.copy(kpt_template, os.path.join(traj_dir, "KPT"))

    print(f"Successfully generated {num_samples} trajectories.")
