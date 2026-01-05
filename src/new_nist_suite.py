"""
NIST SP 800-90B Min-Entropy Estimation Test Suite.

This module provides:
1. Python implementation of min-entropy estimators
2. Export functionality for use with sp800_90b package (Linux)

Reference:
    https://csrc.nist.gov/publications/detail/sp/800-90b/final
"""

import math
from collections import Counter
from typing import Dict

import numpy as np


class NIST90BTestSuite:
    """NIST SP 800-90B Min-Entropy Estimation Test Suite."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def run_all_estimators(
        self, samples: np.ndarray, is_binary: bool = True
    ) -> Dict[str, dict]:
        """Run all min-entropy estimators."""
        results = {}

        if self.verbose:
            print(f"Running estimators on {len(samples)} samples...")

        # 6.3.1 Most Common Value Estimate
        results["most_common_value"] = self.most_common_value_estimate(samples)

        # 6.3.2 Collision Estimate
        results["collision"] = self.collision_estimate(samples)

        # 6.3.3 Markov Estimate (binary only)
        if is_binary:
            results["markov"] = self.markov_estimate(samples)

        # 6.3.4 Compression Estimate
        results["compression"] = self.compression_estimate(samples)

        # 6.3.5 t-Tuple Estimate
        results["t_tuple"] = self.t_tuple_estimate(samples)

        # 6.3.6 LRS Estimate
        results["lrs"] = self.lrs_estimate(samples)

        # 6.3.7-6.3.10 Prediction Estimates
        results["multi_mcw"] = self.multi_mcw_estimate(samples)
        results["lag"] = self.lag_prediction_estimate(samples)
        results["multi_mmc"] = self.multi_mmc_estimate(samples)
        results["lz78y"] = self.lz78y_estimate(samples)

        # Final min-entropy
        valid = [
            r["min_entropy"]
            for r in results.values()
            if r.get("min_entropy") is not None and r["min_entropy"] > 0
        ]
        results["final_min_entropy"] = min(valid) if valid else 0.0

        return results

    def most_common_value_estimate(self, samples: np.ndarray) -> dict:
        """6.3.1 Most Common Value Estimate."""
        n = len(samples)
        counts = Counter(samples)
        max_count = max(counts.values())
        p_hat = max_count / n

        # 99% CI upper bound
        z = 2.576
        p_upper = min(1.0, p_hat + z * math.sqrt(p_hat * (1 - p_hat) / n))
        min_entropy = -math.log2(p_upper) if p_upper < 1.0 else 0.0

        return {
            "min_entropy": min_entropy,
            "p_max": p_hat,
            "description": "Most Common Value Estimate",
        }

    def collision_estimate(self, samples: np.ndarray) -> dict:
        """6.3.2 Collision Estimate."""
        n = len(samples)
        collision_times = []
        i = 0

        while i < n - 1:
            j = i + 1
            while j < n and samples[j] != samples[i]:
                j += 1
            if j < n:
                collision_times.append(j - i + 1)
                i = j + 1
            else:
                break

        if len(collision_times) < 2:
            return {
                "min_entropy": None,
                "error": "Insufficient collisions",
                "description": "Collision Estimate",
            }

        mean_t = np.mean(collision_times)
        std_t = np.std(collision_times, ddof=1)
        num_c = len(collision_times)

        z = 2.576
        mean_lower = max(1.0, mean_t - z * std_t / math.sqrt(num_c))

        # Binary search for p
        p_low, p_high = 0.5, 1.0
        for _ in range(50):
            p_mid = (p_low + p_high) / 2
            expected = 1.0 / (p_mid**2 + (1 - p_mid) ** 2)
            if expected < mean_lower:
                p_high = p_mid
            else:
                p_low = p_mid

        min_entropy = -math.log2(p_high) if p_high < 1.0 else 0.0

        return {
            "min_entropy": min_entropy,
            "mean_collision_time": mean_t,
            "description": "Collision Estimate",
        }

    def markov_estimate(self, samples: np.ndarray) -> dict:
        """6.3.3 Markov Estimate (binary)."""
        n = len(samples)
        if n < 3:
            return {
                "min_entropy": None,
                "error": "Too short",
                "description": "Markov Estimate",
            }

        p0 = np.sum(samples == 0) / n
        p1 = 1 - p0

        # Transition counts
        n00 = n01 = n10 = n11 = 0
        for i in range(n - 1):
            if samples[i] == 0:
                if samples[i + 1] == 0:
                    n00 += 1
                else:
                    n01 += 1
            else:
                if samples[i + 1] == 0:
                    n10 += 1
                else:
                    n11 += 1

        eps = 1e-10
        p00 = n00 / max(n00 + n01, eps)
        p01 = n01 / max(n00 + n01, eps)
        p10 = n10 / max(n10 + n11, eps)
        p11 = n11 / max(n10 + n11, eps)

        probs_2step = [p0 * p00, p0 * p01, p1 * p10, p1 * p11]
        p_max_2 = max(probs_2step)

        min_entropy_2 = -math.log2(p_max_2) / 2 if p_max_2 > 0 else 1.0
        min_entropy_1 = -math.log2(max(p0, p1)) if max(p0, p1) > 0 else 1.0

        return {
            "min_entropy": min(min_entropy_1, min_entropy_2),
            "p0": p0,
            "p1": p1,
            "description": "Markov Estimate",
        }

    def compression_estimate(self, samples: np.ndarray) -> dict:
        """6.3.4 Compression Estimate (NIST SP 800-90B Section 6.3.4).
        
        Uses Maurer's Universal Test approach adapted for min-entropy.
        """
        n = len(samples)
        
        # For binary data, use b=6 bits per block
        b = 6
        d = 2 ** b  # Number of possible block values (64 for b=6)
        
        # NIST recommended parameters
        Q = 1000  # Initialization blocks
        K = 1000  # Test blocks
        
        if n < (Q + K) * b:
            # Fall back to smaller parameters
            b = 4
            d = 2 ** b
            Q, K = 256, 256
            if n < (Q + K) * b:
                return {
                    "min_entropy": None,
                    "error": "Too short",
                    "description": "Compression Estimate",
                }

        # Convert to b-bit blocks
        num_blocks = n // b
        blocks = np.zeros(num_blocks, dtype=np.int32)
        for i in range(num_blocks):
            val = 0
            for j in range(b):
                val = (val << 1) | int(samples[i * b + j])
            blocks[i] = val

        # Initialize dictionary with first Q blocks
        last_occurrence = {}
        for i in range(Q):
            last_occurrence[blocks[i]] = i

        # Compute test statistic G_i for blocks Q to Q+K-1
        G_values = []
        for i in range(Q, min(Q + K, num_blocks)):
            block = blocks[i]
            if block in last_occurrence:
                distance = i - last_occurrence[block]
                G_values.append(math.log2(distance))
            else:
                # First occurrence after init - use distance from start
                G_values.append(math.log2(i + 1))
            last_occurrence[block] = i

        if len(G_values) == 0:
            return {
                "min_entropy": None,
                "error": "No test blocks",
                "description": "Compression Estimate",
            }

        # Mean of log distances
        X_bar = sum(G_values) / len(G_values)
        
        # Standard deviation
        if len(G_values) > 1:
            variance = sum((g - X_bar) ** 2 for g in G_values) / (len(G_values) - 1)
            sigma = math.sqrt(variance)
            c = 0.5907  # NIST correction constant
            X_bar_prime = X_bar - c * sigma / math.sqrt(len(G_values))
        else:
            X_bar_prime = X_bar
        
        # For ideal random source with d symbols: expected X_bar ≈ log2(d)
        # min_entropy estimate: p_max = 2^(-X_bar_prime)
        # Per-bit entropy = -log2(p_max) / b = X_bar_prime / b
        
        # NIST formula: min_entropy = X_bar_prime / b (entropy per bit)
        min_entropy = X_bar_prime / b
        min_entropy = max(0.0, min(1.0, min_entropy))

        return {
            "min_entropy": min_entropy,
            "X_bar": X_bar,
            "X_bar_prime": X_bar_prime,
            "b": b,
            "description": "Compression Estimate",
        }

    def t_tuple_estimate(self, samples: np.ndarray) -> dict:
        """6.3.5 t-Tuple Estimate."""
        n = len(samples)
        best_entropy, best_t = 1.0, 1

        for t in range(1, min(17, n // 100 + 1)):
            counts = Counter(tuple(samples[i : i + t]) for i in range(n - t + 1))
            max_count = max(counts.values())
            num_tuples = n - t + 1
            p_max = max_count / num_tuples

            z = 2.576
            p_upper = min(1.0, p_max + z * math.sqrt(p_max * (1 - p_max) / num_tuples))
            min_ent = -math.log2(p_upper) / t if p_upper < 1.0 else 0.0

            if min_ent < best_entropy:
                best_entropy, best_t = min_ent, t

        return {
            "min_entropy": best_entropy,
            "best_t": best_t,
            "description": "t-Tuple Estimate",
        }

    def lrs_estimate(self, samples: np.ndarray) -> dict:
        """6.3.6 LRS Estimate."""
        n = len(samples)
        if n < 20:
            return {
                "min_entropy": None,
                "error": "Too short",
                "description": "LRS Estimate",
            }

        longest = 0
        for length in range(1, min(50, n // 2) + 1):
            seen = set()
            found = False
            for i in range(n - length + 1):
                substr = tuple(samples[i : i + length])
                if substr in seen:
                    found = True
                    longest = length
                    break
                seen.add(substr)
            if not found:
                break

        min_entropy = min(1.0, 2 * math.log2(n) / longest) if longest > 0 else 1.0

        return {
            "min_entropy": min_entropy,
            "longest_repeat": longest,
            "description": "LRS Estimate",
        }

    def multi_mcw_estimate(self, samples: np.ndarray) -> dict:
        """6.3.7 MultiMCW Prediction Estimate."""
        n = len(samples)
        if n < 100:
            return {
                "min_entropy": None,
                "error": "Too short",
                "description": "MultiMCW Estimate",
            }

        best_rate, best_w = 0.0, 63

        for w in [63, 255, 1023]:
            if w >= n:
                continue

            window = Counter()
            correct, total = 0, 0

            for i in range(n - 1):
                if i >= w:
                    if window:
                        pred = window.most_common(1)[0][0]
                        if samples[i + 1] == pred:
                            correct += 1
                        total += 1
                    old = samples[i - w]
                    window[old] -= 1
                    if window[old] == 0:
                        del window[old]
                window[samples[i]] += 1

            if total > 0:
                rate = correct / total
                if rate > best_rate:
                    best_rate, best_w = rate, w

        z = 2.576
        p_upper = min(
            1.0, best_rate + z * math.sqrt(best_rate * (1 - best_rate) / max(total, 1))
        )
        min_entropy = -math.log2(p_upper) if p_upper < 1.0 else 0.0

        return {
            "min_entropy": min_entropy,
            "success_rate": best_rate,
            "description": "MultiMCW Estimate",
        }

    def lag_prediction_estimate(self, samples: np.ndarray, max_lag: int = 128) -> dict:
        """6.3.8 Lag Prediction Estimate."""
        n = len(samples)
        max_lag = min(max_lag, n // 2)

        best_rate, best_lag = 0.0, 1

        for lag in range(1, max_lag + 1):
            correct = sum(1 for i in range(lag, n) if samples[i] == samples[i - lag])
            total = n - lag
            rate = correct / total if total > 0 else 0

            if rate > best_rate:
                best_rate, best_lag = rate, lag

        z = 2.576
        total = n - best_lag
        p_upper = min(
            1.0, best_rate + z * math.sqrt(best_rate * (1 - best_rate) / max(total, 1))
        )
        min_entropy = -math.log2(p_upper) if p_upper < 1.0 else 0.0

        return {
            "min_entropy": min_entropy,
            "best_lag": best_lag,
            "success_rate": best_rate,
            "description": "Lag Prediction Estimate",
        }

    def multi_mmc_estimate(self, samples: np.ndarray) -> dict:
        """6.3.9 MultiMMC Prediction Estimate."""
        n = len(samples)
        if n < 100:
            return {
                "min_entropy": None,
                "error": "Too short",
                "description": "MultiMMC Estimate",
            }

        best_rate, best_d = 0.0, 1

        for d in [1, 2, 3, 4]:
            if d >= n:
                continue

            trans = {}
            for i in range(d, n):
                ctx = tuple(samples[i - d : i])
                nxt = samples[i]
                if ctx not in trans:
                    trans[ctx] = Counter()
                trans[ctx][nxt] += 1

            correct, total = 0, 0
            for i in range(d, n):
                ctx = tuple(samples[i - d : i])
                if ctx in trans and trans[ctx]:
                    pred = trans[ctx].most_common(1)[0][0]
                    if samples[i] == pred:
                        correct += 1
                    total += 1

            if total > 0:
                rate = correct / total
                if rate > best_rate:
                    best_rate, best_d = rate, d

        z = 2.576
        p_upper = min(
            1.0, best_rate + z * math.sqrt(best_rate * (1 - best_rate) / max(total, 1))
        )
        min_entropy = -math.log2(p_upper) if p_upper < 1.0 else 0.0

        return {
            "min_entropy": min_entropy,
            "best_depth": best_d,
            "success_rate": best_rate,
            "description": "MultiMMC Estimate",
        }

    def lz78y_estimate(self, samples: np.ndarray) -> dict:
        """6.3.10 LZ78Y Prediction Estimate."""
        n = len(samples)
        if n < 100:
            return {
                "min_entropy": None,
                "error": "Too short",
                "description": "LZ78Y Estimate",
            }

        dictionary = {}
        correct, total = 0, 0
        B = 16

        i = 0
        while i < n - 1:
            phrase = ()
            j = i
            while j < n - 1 and len(phrase) < B:
                new_phrase = phrase + (samples[j],)
                if new_phrase in dictionary:
                    phrase = new_phrase
                    j += 1
                else:
                    break

            if phrase in dictionary and dictionary[phrase]:
                pred = max(dictionary[phrase], key=dictionary[phrase].get)
                actual = samples[j] if j < n else samples[n - 1]
                if pred == actual:
                    correct += 1
                total += 1

            if j < n:
                actual = samples[j]
                if phrase not in dictionary:
                    dictionary[phrase] = {}
                dictionary[phrase][actual] = dictionary[phrase].get(actual, 0) + 1

                new_phrase = phrase + (actual,)
                if len(dictionary) < 65536 and new_phrase not in dictionary:
                    dictionary[new_phrase] = {}

            i = j + 1

        if total == 0:
            return {"min_entropy": 1.0, "description": "LZ78Y Estimate"}

        rate = correct / total
        z = 2.576
        p_upper = min(1.0, rate + z * math.sqrt(rate * (1 - rate) / total))

        # For prediction-based estimators: min_entropy = -log2(p_global)
        # p_global is the upper bound of success rate
        # Cap at 1.0 for binary source
        if p_upper >= 1.0:
            min_entropy = 0.0
        elif p_upper <= 0.5:
            # If predictor does no better than random guessing, H=1
            min_entropy = 1.0
        else:
            min_entropy = min(1.0, -math.log2(p_upper))

        return {
            "min_entropy": min_entropy,
            "success_rate": rate,
            "p_global": p_upper,
            "description": "LZ78Y Estimate",
        }


def export_for_sp800_90b(samples: np.ndarray, filepath: str) -> None:
    """
    Export samples as binary file for use with sp800_90b package.

    Usage in Linux/WSL:
        import sp800_90b
        data = sp800_90b.Data(open('samples.bin', 'rb').read())
        data.iid_tests()
        data.h_initial()

    Args:
        samples: Binary samples (0/1)
        filepath: Output file path
    """
    # Pack bits into bytes
    n = len(samples)
    num_bytes = (n + 7) // 8
    byte_array = bytearray(num_bytes)

    for i, bit in enumerate(samples):
        if bit:
            byte_array[i // 8] |= 1 << (7 - i % 8)

    with open(filepath, "wb") as f:
        f.write(byte_array)

    print(f"Exported {n} bits ({num_bytes} bytes) to {filepath}")
    print("Use with sp800_90b package:")
    print("  import sp800_90b")
    print(f"  data = sp800_90b.Data(open('{filepath}', 'rb').read())")
    print("  print(data.h_initial())")


def print_results(results: Dict[str, dict]) -> None:
    """Print estimation results."""
    print("\n" + "=" * 70)
    print("NIST SP 800-90B Min-Entropy Estimation Results")
    print("=" * 70)

    print(f"\n{'Estimator':<35} | {'Min-Entropy':>12} | {'Status':>10}")
    print("-" * 70)

    for name, result in results.items():
        if name == "final_min_entropy":
            continue

        desc = result.get("description", name)
        h = result.get("min_entropy")

        if h is None:
            err = result.get("error", "N/A")
            print(f"{desc:<35} | {'N/A':>12} | {err}")
        else:
            status = "Good" if h > 0.5 else "Low"
            print(f"{desc:<35} | {h:>12.6f} | {status}")

    print("-" * 70)
    if "final_min_entropy" in results:
        final = results["final_min_entropy"]
        print(f"{'FINAL MIN-ENTROPY':<35} | {final:>12.6f} |")
    print("=" * 70)

    if "final_min_entropy" in results:
        final = results["final_min_entropy"]
        if final >= 0.9:
            print(f"→ Excellent: {final:.4f} bits/sample")
        elif final >= 0.7:
            print(f"→ Good: {final:.4f} bits/sample")
        elif final >= 0.5:
            print(f"→ Fair: {final:.4f} bits/sample (conditioning recommended)")
        else:
            print(f"→ Poor: {final:.4f} bits/sample (significant bias)")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, ".")

    from generator import ChuaRandomGenerator

    print("NIST SP 800-90B Min-Entropy Estimation")
    print("Testing Chua's Circuit RNG\n")

    # Generate samples
    rng = ChuaRandomGenerator.create_with_time_seed()
    samples = rng.generate_bits_xor(100000)

    print(f"Generated {len(samples):,} bits")
    print(f"Ones: {np.sum(samples):,} ({100 * np.sum(samples) / len(samples):.2f}%)")

    # Run estimators
    suite = NIST90BTestSuite(verbose=True)
    results = suite.run_all_estimators(samples, is_binary=True)
    print_results(results)

    # Export for sp800_90b package (optional)
    export_path = "chua_samples.bin"
    export_for_sp800_90b(samples, export_path)
