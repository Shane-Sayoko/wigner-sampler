# Wigner Sampler for ABACUS

A Python package to generate initial conditions (coordinates and velocities) for FSSH (Fewest Switches Surface Hopping) trajectories using Wigner sampling based on ABACUS vibration analysis.

## Normal-mode convention

Provide the complete **3N modes of a nonlinear molecule** from `abacus-fd`.
The sampler sorts the signed frequencies and excludes the **six lowest** as
the translational/rotational modes. It samples the remaining `3N - 6` modes,
including positive frequencies below 50 cm⁻¹. Original mode/frequency pairs
are retained when the input is unsorted. Any non-positive frequency remaining
after the six exclusions is rejected; imaginary frequencies are never converted
to their absolute values.

This rule assumes that the rigid motions are the six lowest modes. Inspect
the frequency spectrum and mode character before sampling; sorting alone does
not establish that a geometry is a minimum. Linear molecules require a different
rigid-mode count and are outside this fixed-six rule.

`abacus-fd` supplies eigenvectors of its **mass-weighted dynamical matrix**.
These vectors are normalized without an additional multiplication by
`sqrt(mass)`. Inverse mass weighting is applied once when converting sampled
normal coordinates and momenta into atomic displacements and velocities.
Do not supply Cartesian (already inverse-mass-weighted) eigenvectors.

Native STRU output retains the velocity of each corresponding atom, including
when ASE groups multiple species. The generator restores these fields to avoid
ASE versions that incorrectly restart the velocity index for each species.
The existing STRU velocity-unit conversion is unchanged.

## Installation

You can install this package locally using pip:

```bash
cd fssh-sample
pip install .
```

## Usage

After installation, the `wigner-sampler` command will be available in your terminal.

### Command Line Interface

```bash
wigner-sampler -i ./input_dir -o ./output_dir -n 100 -t 300 -k ./kpt_dir
```

**Arguments:**
*   `-i, --input`: Directory containing `vibration.log`, `INPUT`, and `STRU` (default: `.`).
*   `-o, --output`: Directory to generate the `Trajs` folder (default: `.`).
*   `-n, --num`: Number of samples to generate (default: `100`).
*   `-t, --temp`: Temperature in Kelvin (default: `0.0`).
*   `-m, --mode`: Sampling mode: `uncorrelated` (default) or `correlated`.
*   `-k, --kpt`: (Optional) Directory containing the `KPT` template. If omitted, no KPT files are generated.

### Python API

You can also use the library in your Python scripts:

```python
from wigner_sampler.generator import generate_trajectories

generate_trajectories(
    input_dir="./data",
    output_dir="./results",
    num_samples=50,
    temp=0.0,
    mode='uncorrelated'
)
```

## Tests

With the package dependencies installed, run:

```bash
python -m unittest discover -s tests -v
```
