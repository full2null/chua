"""
Quick NIST randomness test for Chua's Circuit RNG.

Includes both:
- NIST SP 800-22 Rev.1a: Statistical randomness tests (15 tests)
- NIST SP 800-90B: Min-entropy estimation (10 estimators)
"""

import time

import numpy as np

from generator import ChuaRandomGenerator
from new_nist_suite import NIST90BTestSuite
from new_nist_suite import print_results as print_90b_results
from nist_suite import NISTTestSuite, print_multiple_results, print_results


def run_quick_test():
    """Run a quick single sequence test."""
    print("=" * 70)
    print("NIST Randomness Test Suite")
    print("Testing: Chua's Circuit Random Number Generator")
    print("=" * 70)

    # Generate bits
    print("\n[1] Generating random bits...")
    rng = ChuaRandomGenerator.create_with_time_seed()
    num_bits = 100000  # 100k bits for quick test

    start_time = time.time()
    bits = rng.generate_bits_xor(num_bits)
    gen_time = time.time() - start_time

    print(f"    Generated: {num_bits:,} bits in {gen_time:.2f}s")
    print(f"    Bit rate: {num_bits / gen_time:,.0f} bits/sec")
    print(f"    Ones: {np.sum(bits):,} ({100 * np.sum(bits) / num_bits:.2f}%)")
    print(
        f"    Zeros: {num_bits - np.sum(bits):,} ({100 * (num_bits - np.sum(bits)) / num_bits:.2f}%)"
    )

    # Run NIST SP 800-22 tests
    print("\n[2] Running NIST SP 800-22 Rev.1a Tests (Statistical Randomness)...")
    suite_22 = NISTTestSuite(significance_level=0.01)

    start_time = time.time()
    results_22 = suite_22.run_all_tests(bits)
    test_time = time.time() - start_time

    print(f"    Completed in {test_time:.2f}s")
    print_results(results_22)

    # Run NIST SP 800-90B tests
    print("\n[3] Running NIST SP 800-90B Tests (Min-Entropy Estimation)...")
    suite_90b = NIST90BTestSuite(verbose=False)

    start_time = time.time()
    results_90b = suite_90b.run_all_estimators(bits, is_binary=True)
    test_time = time.time() - start_time

    print(f"    Completed in {test_time:.2f}s")
    print_90b_results(results_90b)

    return {"sp800_22": results_22, "sp800_90b": results_90b}


def run_comprehensive_test(num_sequences=10, bits_per_sequence=100000):
    """
    Run comprehensive multi-sequence test.

    NIST recommends testing multiple sequences from the same generator
    with different seeds to verify consistency.
    """
    print("=" * 70)
    print("NIST Comprehensive Multi-Sequence Test")
    print("Testing: Chua's Circuit Random Number Generator")
    print(f"Sequences: {num_sequences}")
    print(f"Bits per sequence: {bits_per_sequence:,}")
    print("=" * 70)

    sequences = []

    print("\n[1] Generating random sequences...")
    start_time = time.time()

    for i in range(num_sequences):
        rng = ChuaRandomGenerator.create_with_time_seed()
        bits = rng.generate_bits_xor(bits_per_sequence)
        sequences.append(bits)
        print(
            f"    Sequence {i + 1}/{num_sequences}: {np.sum(bits) / bits_per_sequence * 100:.1f}% ones"
        )
        time.sleep(0.001)  # Ensure different seeds

    gen_time = time.time() - start_time
    total_bits = num_sequences * bits_per_sequence
    print(f"\n    Total: {total_bits:,} bits in {gen_time:.2f}s")
    print(f"    Rate: {total_bits / gen_time:,.0f} bits/sec")

    # Run NIST SP 800-22 multi-sequence analysis
    print("\n[2] Running NIST SP 800-22 Rev.1a Tests (Statistical Randomness)...")
    suite_22 = NISTTestSuite(significance_level=0.01)

    start_time = time.time()
    multi_results = suite_22.run_multiple_sequences(sequences)
    test_time = time.time() - start_time

    print(f"    Completed in {test_time:.2f}s")
    print_multiple_results(multi_results)

    # Run NIST SP 800-90B on combined sequence
    print("\n[3] Running NIST SP 800-90B Tests (Min-Entropy Estimation)...")
    print("    (Using combined sequence for entropy estimation)")
    combined_bits = np.concatenate(sequences)
    suite_90b = NIST90BTestSuite(verbose=False)

    start_time = time.time()
    results_90b = suite_90b.run_all_estimators(combined_bits, is_binary=True)
    test_time = time.time() - start_time

    print(f"    Completed in {test_time:.2f}s")
    print_90b_results(results_90b)

    return {"sp800_22": multi_results, "sp800_90b": results_90b}


def run_specific_tests(test_names=None, num_bits=100000):
    """Run specific tests only."""
    if test_names is None:
        test_names = ["frequency", "runs", "fft", "approximate_entropy"]

    print("=" * 70)
    print("NIST SP 800-22 Rev.1a - Selected Tests")
    print(f"Tests: {', '.join(test_names)}")
    print("=" * 70)

    rng = ChuaRandomGenerator.create_with_time_seed()
    bits = rng.generate_bits_xor(num_bits)

    print(f"\nGenerated {num_bits:,} bits")
    print(f"Ones: {np.sum(bits):,} ({100 * np.sum(bits) / num_bits:.2f}%)")

    suite = NISTTestSuite()
    results = suite.run_all_tests(bits)

    # Filter results
    filtered = {k: v for k, v in results.items() if k in test_names}
    print_results(filtered)

    return filtered


def run_entropy_only(num_bits=100000):
    """Run only NIST SP 800-90B min-entropy estimation."""
    print("=" * 70)
    print("NIST SP 800-90B - Min-Entropy Estimation Only")
    print("Testing: Chua's Circuit Random Number Generator")
    print("=" * 70)

    print("\n[1] Generating random bits...")
    rng = ChuaRandomGenerator.create_with_time_seed()

    start_time = time.time()
    bits = rng.generate_bits_xor(num_bits)
    gen_time = time.time() - start_time

    print(f"    Generated: {num_bits:,} bits in {gen_time:.2f}s")
    print(f"    Ones: {np.sum(bits):,} ({100 * np.sum(bits) / num_bits:.2f}%)")

    print("\n[2] Running NIST SP 800-90B Estimators...")
    suite = NIST90BTestSuite(verbose=False)

    start_time = time.time()
    results = suite.run_all_estimators(bits, is_binary=True)
    test_time = time.time() - start_time

    print(f"    Completed in {test_time:.2f}s")
    print_90b_results(results)

    return results


def print_summary(results):
    """Print combined summary of both test suites."""
    print("\n" + "#" * 70)
    print("# COMBINED SUMMARY")
    print("#" * 70)

    if "sp800_22" in results:
        r22 = results["sp800_22"]
        if "pass_rates" in r22:  # Multi-sequence
            passed = sum(1 for v in r22["pass_rates"].values() if v["rate_acceptable"])
            total = len(r22["pass_rates"])
        else:  # Single sequence
            passed = sum(
                1
                for v in r22.values()
                if isinstance(v, dict) and v.get("passed", False)
            )
            total = sum(
                1 for v in r22.values() if isinstance(v, dict) and "passed" in v
            )
        print(f"\n  SP 800-22 (Statistical Tests): {passed}/{total} tests passed")

    if "sp800_90b" in results:
        r90b = results["sp800_90b"]
        final_entropy = r90b.get("final_min_entropy", 0)
        if final_entropy >= 0.9:
            quality = "Excellent"
        elif final_entropy >= 0.7:
            quality = "Good"
        elif final_entropy >= 0.5:
            quality = "Fair"
        else:
            quality = "Poor"
        print(
            f"  SP 800-90B (Min-Entropy): {final_entropy:.4f} bits/sample ({quality})"
        )

    print("\n" + "#" * 70)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="NIST Randomness Test for Chua's Circuit RNG"
    )
    parser.add_argument(
        "--mode",
        choices=["quick", "comprehensive", "full", "entropy"],
        default="quick",
        help="Test mode: quick (100k bits), comprehensive (10x100k), full (10x1M), entropy (90B only)",
    )
    parser.add_argument(
        "--sequences",
        type=int,
        default=10,
        help="Number of sequences for comprehensive test",
    )
    parser.add_argument("--bits", type=int, default=100000, help="Bits per sequence")

    args = parser.parse_args()

    if args.mode == "quick":
        results = run_quick_test()
        print_summary(results)
    elif args.mode == "comprehensive":
        results = run_comprehensive_test(args.sequences, args.bits)
        print_summary(results)
    elif args.mode == "full":
        # Full test with 1M bits (NIST recommended)
        print("Running full NIST test with 1,000,000 bits...")
        print("This may take several minutes...\n")
        results = run_comprehensive_test(num_sequences=10, bits_per_sequence=1000000)
        print_summary(results)
    elif args.mode == "entropy":
        # 800-90B only
        run_entropy_only(args.bits)
