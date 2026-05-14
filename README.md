# Wigner Sampler for ABACUS

A Python package to generate initial conditions (coordinates and velocities) for FSSH (Fewest Switches Surface Hopping) trajectories using Wigner sampling based on ABACUS vibration analysis.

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
