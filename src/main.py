#!/usr/bin/env python3
"""
Chua's Circuit Chaos-based Random Number Generator - CLI

Usage:
    python main.py generate [options]    Generate random bits/bytes
    python main.py visualize [options]   Visualize Chua circuit attractor
    python main.py test [options]        Run randomness quality tests
    python main.py info                  Show circuit information
"""

import argparse
import sys
import time
from pathlib import Path


def cmd_generate(args):
    """Generate random sequence and export."""
    from generator import ChuaRandomGenerator, save_bits_to_file
    from new_generator import ConditionedChuaRNG

    print("=" * 60)
    print("Chua's Circuit Random Number Generator")
    print("=" * 60)

    # Create generator
    if args.conditioned:
        print(f"Mode: Conditioned ({args.conditioning_method})")
        if args.seed:
            rng = ConditionedChuaRNG(
                n_scroll=args.n_scroll,
                initial_state=(float(args.seed), 0.0, 0.0),
                conditioning_ratio=args.conditioning_ratio,
            )
        else:
            rng = ConditionedChuaRNG.create_with_time_seed(
                n_scroll=args.n_scroll,
                conditioning_ratio=args.conditioning_ratio,
            )
    else:
        print("Mode: Raw (no conditioning)")
        if args.seed:
            rng = ChuaRandomGenerator(
                n_scroll=args.n_scroll,
                initial_state=(float(args.seed), 0.0, 0.0),
            )
        else:
            rng = ChuaRandomGenerator.create_with_time_seed(n_scroll=args.n_scroll)

    print(f"n-scroll: {args.n_scroll}")
    print(f"Output: {args.num_bits:,} bits ({args.num_bits // 8:,} bytes)")
    print("-" * 60)

    # Generate bits
    start_time = time.time()

    if args.conditioned:
        bits = rng.generate_bits(args.num_bits, method=args.conditioning_method)
    else:
        method_map = {
            "xor": rng.generate_bits_xor,
            "sign": rng.generate_bits_sign,
            "lsb": rng.generate_bits_lsb,
            "derivative": rng.generate_bits_derivative,
        }
        bits = method_map[args.method](args.num_bits)

    gen_time = time.time() - start_time
    print(f"Generated in {gen_time:.2f}s ({args.num_bits / gen_time / 1000:.1f} kbps)")

    # Statistics
    ones = sum(bits)
    zeros = args.num_bits - ones
    print(f"Ones: {ones:,} ({100 * ones / args.num_bits:.2f}%)")
    print(f"Zeros: {zeros:,} ({100 * zeros / args.num_bits:.2f}%)")

    # Export
    if args.output:
        output_path = Path(args.output)

        if args.format == "binary":
            save_bits_to_file(bits, str(output_path), format="binary")
            print(f"\nSaved to: {output_path} (binary)")
        elif args.format == "text":
            save_bits_to_file(bits, str(output_path), format="text")
            print(f"\nSaved to: {output_path} (text)")
        elif args.format == "hex":
            byte_data = ChuaRandomGenerator._bits_to_bytes(bits)
            with open(output_path, "w") as f:
                f.write(byte_data.hex())
            print(f"\nSaved to: {output_path} (hex)")
    else:
        # Print sample to stdout
        sample_len = min(64, args.num_bits)
        print(f"\nSample ({sample_len} bits): {''.join(map(str, bits[:sample_len]))}")


def cmd_visualize(args):
    """Visualize Chua circuit attractor."""
    from circuit import ChuaCircuit
    from visualize import (
        plot_attractor_2d_projections,
        plot_attractor_3d,
        plot_bifurcation_diagram,
        plot_lyapunov_exponents,
        plot_n_scroll_structure,
        plot_poincare_section,
        plot_time_series,
    )

    print("=" * 60)
    print("Chua's Circuit Visualization")
    print("=" * 60)

    circuit = ChuaCircuit(n_scroll=args.n_scroll)
    print(f"n-scroll: {args.n_scroll}")
    print(
        f"Parameters: α={circuit.alpha}, β={circuit.beta}, a={circuit.a}, b={circuit.b}"
    )
    print(f"Threshold: 2ac = {2 * circuit.a * circuit.c:.4f}")
    print("-" * 60)

    # Initial state
    if args.seed:
        initial_state = [float(args.seed), 0.0, 0.0]
    else:
        initial_state = [0.1, 0.0, 0.0]

    # Simulate
    print(f"Simulating {args.steps:,} steps (dt={args.dt})...")
    trajectory = circuit.simulate(
        initial_state=initial_state,
        num_steps=args.steps,
        dt=args.dt,
        transient_steps=args.transient,
    )
    print(f"Trajectory shape: {trajectory.shape}")

    # Create visualizations
    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    if args.type in ["3d", "all"]:
        print("\nGenerating 3D attractor plot...")
        save_path = (
            str(save_dir / f"attractor_3d_{args.n_scroll}scroll.png")
            if save_dir
            else None
        )
        plot_attractor_3d(
            trajectory,
            title=f"Chua's Circuit {args.n_scroll}-Scroll Attractor",
            show=not args.no_show,
            save_path=save_path,
        )

    if args.type in ["2d", "all"]:
        print("\nGenerating 2D projections plot...")
        save_path = (
            str(save_dir / f"projections_2d_{args.n_scroll}scroll.png")
            if save_dir
            else None
        )
        plot_attractor_2d_projections(
            trajectory,
            title=f"Chua's Circuit {args.n_scroll}-Scroll - 2D Projections",
            show=not args.no_show,
            save_path=save_path,
        )

    if args.type in ["time", "all"]:
        print("\nGenerating time series plot...")
        save_path = (
            str(save_dir / f"timeseries_{args.n_scroll}scroll.png")
            if save_dir
            else None
        )
        plot_time_series(
            trajectory,
            dt=args.dt,
            title=f"Chua's Circuit {args.n_scroll}-Scroll - Time Series",
            show=not args.no_show,
            save_path=save_path,
        )

    if args.type in ["structure", "all"]:
        print("\nGenerating n-scroll structure plot...")
        save_path = (
            str(save_dir / f"structure_{args.n_scroll}scroll.png") if save_dir else None
        )
        plot_n_scroll_structure(
            circuit,
            trajectory,
            show=not args.no_show,
            save_path=save_path,
        )

    if args.type in ["poincare", "all"]:
        print("\nGenerating Poincaré section plot...")
        save_path = (
            str(save_dir / f"poincare_{args.n_scroll}scroll.png") if save_dir else None
        )
        plot_poincare_section(
            trajectory,
            show=not args.no_show,
            save_path=save_path,
        )

    if args.type == "bifurcation":
        print("\nGenerating bifurcation diagram (this may take a while)...")
        save_path = str(save_dir / "bifurcation.png") if save_dir else None
        plot_bifurcation_diagram(
            show=not args.no_show,
            save_path=save_path,
        )

    if args.type == "lyapunov":
        print("\nComputing Lyapunov exponents...")
        save_path = (
            str(save_dir / f"lyapunov_{args.n_scroll}scroll.png") if save_dir else None
        )
        plot_lyapunov_exponents(
            circuit,
            show=not args.no_show,
            save_path=save_path,
        )

    if save_dir:
        print(f"\nPlots saved to: {save_dir}")


def cmd_test(args):
    """Run randomness quality tests."""
    import numpy as np

    from generator import ChuaRandomGenerator
    from new_generator import ConditionedChuaRNG
    from new_nist_suite import NIST90BTestSuite
    from nist_suite import NISTTestSuite

    print("=" * 60)
    print("Randomness Quality Test")
    print("=" * 60)

    # Create generator
    if args.conditioned:
        print(f"Mode: Conditioned ({args.conditioning_method})")
        rng = ConditionedChuaRNG.create_with_time_seed(
            n_scroll=args.n_scroll,
            conditioning_ratio=args.conditioning_ratio,
            dt=args.dt,
        )
    else:
        print("Mode: Raw (no conditioning)")
        rng = ChuaRandomGenerator.create_with_time_seed(
            n_scroll=args.n_scroll, dt=args.dt
        )

    print(f"n-scroll: {args.n_scroll}")
    print(f"dt (time step): {args.dt}")
    print(f"Test bits: {args.num_bits:,}")
    print("-" * 60)

    # Generate bits
    print("\nGenerating random bits...")
    start_time = time.time()

    if args.conditioned:
        bits = rng.generate_bits(args.num_bits, method=args.conditioning_method)
    else:
        bits = rng.generate_bits_xor(args.num_bits)

    gen_time = time.time() - start_time
    print(f"Generated in {gen_time:.2f}s")

    # Basic statistics
    ones = np.sum(bits)
    print(f"Ones: {ones:,} ({100 * ones / args.num_bits:.2f}%)")

    # Run tests based on suite selection
    if args.suite in ["800-22", "all"]:
        print("\n" + "=" * 60)
        print("NIST SP 800-22 Rev.1a Statistical Tests")
        print("=" * 60)

        suite_22 = NISTTestSuite(significance_level=0.01)
        results_22 = suite_22.run_all_tests(bits)

        # Print results
        passed_count = 0
        total_count = 0

        for test_name, result in results_22.items():
            if isinstance(result, dict) and "passed" in result:
                status = "✓ PASS" if result["passed"] else "✗ FAIL"
                p_value = result.get("p_value", 0)

                if isinstance(p_value, (list, tuple)):
                    p_str = ", ".join(f"{p:.6f}" for p in p_value[:3])
                    if len(p_value) > 3:
                        p_str += "..."
                else:
                    p_str = f"{p_value:.6f}"

                print(f"{test_name:35s} | p={p_str:20s} | {status}")

                total_count += 1
                if result["passed"]:
                    passed_count += 1

        print("-" * 60)
        print(f"Result: {passed_count}/{total_count} tests passed")

    if args.suite in ["800-90b", "all"]:
        print("\n" + "=" * 60)
        print("NIST SP 800-90B Min-Entropy Estimation")
        print("=" * 60)

        suite_90b = NIST90BTestSuite()
        results_90b = suite_90b.run_all_estimators(bits, is_binary=True)

        for name, result in results_90b.items():
            if name == "final_min_entropy":
                continue
            if isinstance(result, dict):
                entropy = result.get("min_entropy", 0)
                desc = result.get("description", name)
                print(f"{desc:35s} | {entropy:10.6f} bits/sample")

        print("-" * 60)
        final = results_90b.get("final_min_entropy", 0)
        print(f"Final Min-Entropy: {final:.6f} bits/sample")

        # Quality assessment
        if final >= 0.9:
            quality = "Excellent"
        elif final >= 0.7:
            quality = "Good"
        elif final >= 0.5:
            quality = "Fair"
        else:
            quality = "Poor"
        print(f"Quality Assessment: {quality}")

    # Compare conditioned vs raw if requested
    if args.compare:
        print("\n" + "=" * 60)
        print("Conditioning Comparison")
        print("=" * 60)

        methods = [
            ("Raw (XOR-LSB)", False, None),
            ("XOR Folding", True, "xor_fold"),
            ("Von Neumann", True, "von_neumann"),
            ("SHA-256", True, "sha256"),
        ]

        comparison_bits = min(50000, args.num_bits)  # Faster comparison
        suite_90b = NIST90BTestSuite()

        print(f"{'Method':20s} | {'Min-Entropy':>12s} | {'Time (s)':>10s}")
        print("-" * 50)

        for name, is_cond, method in methods:
            if is_cond:
                rng = ConditionedChuaRNG.create_with_time_seed(n_scroll=args.n_scroll)
                start = time.time()
                bits = rng.generate_bits(comparison_bits, method=method)
                elapsed = time.time() - start
            else:
                rng = ChuaRandomGenerator.create_with_time_seed(n_scroll=args.n_scroll)
                start = time.time()
                bits = rng.generate_bits_xor(comparison_bits)
                elapsed = time.time() - start

            results = suite_90b.run_all_estimators(bits, is_binary=True)
            entropy = results["final_min_entropy"]
            print(f"{name:20s} | {entropy:12.6f} | {elapsed:10.2f}")


def cmd_info(args):
    """Show circuit information."""
    from circuit import ChuaCircuit

    print("=" * 60)
    print("Chua's Circuit Information")
    print("=" * 60)

    for n in [2, 3, 4, 5, 6]:
        circuit = ChuaCircuit(n_scroll=n)
        print(f"\n{n}-Scroll Attractor:")
        print(f"  c = {circuit.c} (n-1)")
        print(f"  d = {circuit.d:.4f} ({'π' if n % 2 == 1 else '0'})")
        print(f"  Threshold (2ac) = {2 * circuit.a * circuit.c:.4f}")

    print("\n" + "=" * 60)
    print("Fixed Parameters:")
    print("=" * 60)
    print("  α (alpha) = 10.814")
    print("  β (beta)  = 14.0")
    print("  a         = 1.3")
    print("  b         = 0.11")

    print("\n" + "=" * 60)
    print("Bit Generation Methods:")
    print("=" * 60)
    print("  Raw Methods:")
    print("    - xor:        XOR of LSBs from x, y, z (recommended)")
    print("    - sign:       Sign of x variable")
    print("    - lsb:        LSBs from floating point mantissa")
    print("    - derivative: Sign of dx/dt")
    print("")
    print("  Conditioned Methods:")
    print("    - sha256:     SHA-256 hash (NIST recommended)")
    print("    - von_neumann: Von Neumann extractor (bias removal)")
    print("    - xor_fold:   XOR folding (simple compression)")
    print("    - full:       Von Neumann + SHA-256")


def main():
    parser = argparse.ArgumentParser(
        description="Chua's Circuit Chaos-based Random Number Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate 1MB of random data
  python main.py generate -n 8000000 -o random.bin

  # Generate conditioned random data (higher quality)
  python main.py generate -n 100000 --conditioned -m sha256 -o random.txt -f text

  # Visualize 5-scroll attractor
  python main.py visualize --n-scroll 5 -t 3d

  # Run all quality tests
  python main.py test -n 100000 --suite all

  # Compare conditioning methods
  python main.py test -n 50000 --compare
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # =========================================================================
    # Generate command
    # =========================================================================
    gen_parser = subparsers.add_parser("generate", help="Generate random bits/bytes")
    gen_parser.add_argument(
        "-n",
        "--num-bits",
        type=int,
        default=10000,
        help="Number of bits to generate (default: 10000)",
    )
    gen_parser.add_argument(
        "-o",
        "--output",
        type=str,
        help="Output file path",
    )
    gen_parser.add_argument(
        "-f",
        "--format",
        choices=["binary", "text", "hex"],
        default="binary",
        help="Output format (default: binary)",
    )
    gen_parser.add_argument(
        "--n-scroll",
        type=int,
        default=2,
        help="Number of scrolls in the attractor (default: 2)",
    )
    gen_parser.add_argument(
        "-m",
        "--method",
        choices=["xor", "sign", "lsb", "derivative"],
        default="xor",
        help="Raw bit generation method (default: xor)",
    )
    gen_parser.add_argument(
        "--conditioned",
        action="store_true",
        help="Use conditioned generator (higher quality)",
    )
    gen_parser.add_argument(
        "--conditioning-method",
        choices=["sha256", "von_neumann", "xor_fold", "full"],
        default="sha256",
        help="Conditioning method (default: sha256)",
    )
    gen_parser.add_argument(
        "--conditioning-ratio",
        type=float,
        default=4.0,
        help="Raw bits / output bits ratio (default: 4.0)",
    )
    gen_parser.add_argument(
        "--seed",
        type=str,
        help="Seed value for reproducible output",
    )

    # =========================================================================
    # Visualize command
    # =========================================================================
    vis_parser = subparsers.add_parser("visualize", help="Visualize Chua circuit")
    vis_parser.add_argument(
        "-t",
        "--type",
        choices=[
            "3d",
            "2d",
            "time",
            "structure",
            "poincare",
            "bifurcation",
            "lyapunov",
            "all",
        ],
        default="3d",
        help="Visualization type (default: 3d)",
    )
    vis_parser.add_argument(
        "--n-scroll",
        type=int,
        default=2,
        help="Number of scrolls (default: 2)",
    )
    vis_parser.add_argument(
        "-s",
        "--steps",
        type=int,
        default=50000,
        help="Number of simulation steps (default: 50000)",
    )
    vis_parser.add_argument(
        "--dt",
        type=float,
        default=0.01,
        help="Time step (default: 0.01)",
    )
    vis_parser.add_argument(
        "--transient",
        type=int,
        default=5000,
        help="Transient steps to skip (default: 5000)",
    )
    vis_parser.add_argument(
        "--seed",
        type=str,
        help="Seed for initial state",
    )
    vis_parser.add_argument(
        "--save-dir",
        type=str,
        help="Directory to save plots",
    )
    vis_parser.add_argument(
        "--no-show",
        action="store_true",
        help="Don't display plots (only save)",
    )

    # =========================================================================
    # Test command
    # =========================================================================
    test_parser = subparsers.add_parser("test", help="Run randomness quality tests")
    test_parser.add_argument(
        "-n",
        "--num-bits",
        type=int,
        default=100000,
        help="Number of bits to test (default: 100000)",
    )
    test_parser.add_argument(
        "--n-scroll",
        type=int,
        default=2,
        help="Number of scrolls (default: 2)",
    )
    test_parser.add_argument(
        "--suite",
        choices=["800-22", "800-90b", "all"],
        default="all",
        help="Test suite to run (default: all)",
    )
    test_parser.add_argument(
        "--conditioned",
        action="store_true",
        help="Test conditioned generator",
    )
    test_parser.add_argument(
        "--conditioning-method",
        choices=["sha256", "von_neumann", "xor_fold", "full"],
        default="sha256",
        help="Conditioning method (default: sha256)",
    )
    test_parser.add_argument(
        "--conditioning-ratio",
        type=float,
        default=4.0,
        help="Conditioning ratio (default: 4.0)",
    )
    test_parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare different conditioning methods",
    )
    test_parser.add_argument(
        "--dt",
        type=float,
        default=0.01,
        help="Time step for simulation (default: 0.01). Larger values may improve entropy.",
    )

    # =========================================================================
    # Info command
    # =========================================================================
    info_parser = subparsers.add_parser("info", help="Show circuit information")

    # Parse arguments
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    # Execute command
    commands = {
        "generate": cmd_generate,
        "visualize": cmd_visualize,
        "test": cmd_test,
        "info": cmd_info,
    }

    try:
        commands[args.command](args)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        if "--debug" in sys.argv:
            raise
        sys.exit(1)


if __name__ == "__main__":
    main()
