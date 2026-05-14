import argparse
import sys
import os

# Add parent directory to sys.path to allow importing wigner_sampler

from .generator import generate_trajectories

def main():
    parser = argparse.ArgumentParser(description="Wigner Sampling Tool for FSSH Trajectories")
    parser.add_argument("-i", "--input", default=".", help="Directory containing vibration.log, INPUT, STRU (default: .)")
    parser.add_argument("-o", "--output", default=".", help="Directory to generate Trajs folder (default: .)")
    parser.add_argument("-n", "--num", type=int, default=100, help="Number of samples (default: 100)")
    parser.add_argument("-t", "--temp", type=float, default=0.0, help="Temperature in Kelvin (default: 0.0)")
    parser.add_argument("-m", "--mode", choices=['uncorrelated', 'correlated'], default='uncorrelated', 
                        help="Sampling mode (default: uncorrelated)")
    parser.add_argument("-k", "--kpt", help="Optional directory containing KPT template. If not provided, KPT is not generated.")

    args = parser.parse_args()

    try:
        generate_trajectories(
            input_dir=args.input,
            output_dir=args.output,
            num_samples=args.num,
            temp=args.temp,
            mode=args.mode,
            kpt_dir=args.kpt
        )
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
