"""
NIST SP 800-22 Rev.1a Statistical Test Suite for Random Number Generators.

This module implements the 15 statistical tests defined in the NIST
Special Publication 800-22 Revision 1a for evaluating randomness.

Reference:
    https://csrc.nist.gov/publications/detail/sp/800-22/rev-1a/final
"""

from typing import Dict

import numpy as np
from scipy import special
from scipy.fft import fft


class NISTTestSuite:
    """NIST SP 800-22 Rev.1a Statistical Test Suite.

    This test suite evaluates the null hypothesis H₀: "The sequence is random."

    Key concepts:
    - α (significance level): Probability of Type I error (rejecting H₀ when true)
      Default α = 0.01 means 1% chance of falsely rejecting a random sequence.
    - p-value >= α: Accept H₀ (sequence appears random)
    - p-value < α: Reject H₀ (sequence appears non-random)

    Recommended minimum sequence lengths:
    - Frequency Test: 100 bits
    - Block Frequency: 100 bits
    - Runs Test: 100 bits
    - Longest Run: 128 bits (6,272 for better results)
    - Rank Test: 38,912 bits (32×32×38)
    - FFT Test: 1,000 bits
    - Non-overlapping Template: 1,000,000 bits
    - Overlapping Template: 1,000,000 bits
    - Universal Test: 387,840 bits
    - Linear Complexity: 1,000,000 bits
    - Serial Test: 1,000,000 bits
    - Approximate Entropy: 100 bits
    - Cumulative Sums: 100 bits
    - Random Excursions: 1,000,000 bits
    - Random Excursions Variant: 1,000,000 bits

    For comprehensive testing, NIST recommends at least 1,000,000 bits.
    """

    def __init__(self, significance_level: float = 0.01):
        """
        Initialize the test suite.

        Args:
            significance_level: Threshold for p-value (default 0.01).
                               Test passes if p-value >= significance_level.
        """
        self.significance_level = significance_level

    def run_all_tests(self, bits: np.ndarray) -> Dict[str, dict]:
        """
        Run all NIST tests on the given bit sequence.

        Args:
            bits: Binary sequence (numpy array of 0s and 1s)

        Returns:
            Dictionary with test names as keys and results as values.
            Each result contains 'p_value', 'passed', and 'description'.
        """
        results = {}

        # Test 1: Frequency (Monobit) Test
        results["frequency"] = self.frequency_test(bits)

        # Test 2: Frequency Test within a Block
        results["block_frequency"] = self.block_frequency_test(bits)

        # Test 3: Runs Test
        results["runs"] = self.runs_test(bits)

        # Test 4: Longest Run of Ones in a Block
        results["longest_run"] = self.longest_run_test(bits)

        # Test 5: Binary Matrix Rank Test
        results["rank"] = self.rank_test(bits)

        # Test 6: Discrete Fourier Transform (Spectral) Test
        results["fft"] = self.fft_test(bits)

        # Test 7: Non-overlapping Template Matching Test
        results["non_overlapping_template"] = self.non_overlapping_template_test(bits)

        # Test 8: Overlapping Template Matching Test
        results["overlapping_template"] = self.overlapping_template_test(bits)

        # Test 9: Maurer's Universal Statistical Test
        results["universal"] = self.universal_test(bits)

        # Test 10: Linear Complexity Test
        results["linear_complexity"] = self.linear_complexity_test(bits)

        # Test 11: Serial Test
        results["serial"] = self.serial_test(bits)

        # Test 12: Approximate Entropy Test
        results["approximate_entropy"] = self.approximate_entropy_test(bits)

        # Test 13: Cumulative Sums Test
        results["cumulative_sums"] = self.cumulative_sums_test(bits)

        # Test 14: Random Excursions Test
        results["random_excursions"] = self.random_excursions_test(bits)

        # Test 15: Random Excursions Variant Test
        results["random_excursions_variant"] = self.random_excursions_variant_test(bits)

        return results

    def frequency_test(self, bits: np.ndarray) -> dict:
        """
        Test 1: Frequency (Monobit) Test.

        Determines whether the number of ones and zeros in a sequence
        are approximately the same as would be expected for a truly
        random sequence.

        Args:
            bits: Binary sequence

        Returns:
            Test result dictionary
        """
        n = len(bits)
        # Convert 0,1 to -1,+1 (cast to int64 to avoid uint8 overflow)
        s = np.sum(2 * bits.astype(np.int64) - 1)
        s_obs = abs(s) / np.sqrt(n)
        p_value = special.erfc(s_obs / np.sqrt(2))

        return {
            "p_value": p_value,
            "passed": p_value >= self.significance_level,
            "description": "Frequency (Monobit) Test",
            "statistic": s_obs,
        }

    def block_frequency_test(self, bits: np.ndarray, block_size: int = 128) -> dict:
        """
        Test 2: Frequency Test within a Block.

        Determines whether the frequency of ones in M-bit blocks is
        approximately M/2, as would be expected under randomness.

        Args:
            bits: Binary sequence
            block_size: Size of each block (M)

        Returns:
            Test result dictionary
        """
        n = len(bits)
        num_blocks = n // block_size

        if num_blocks == 0:
            return {
                "p_value": 0.0,
                "passed": False,
                "description": "Block Frequency Test",
                "error": "Sequence too short",
            }

        # Calculate proportion of ones in each block
        chi_squared = 0.0
        for i in range(num_blocks):
            block = bits[i * block_size : (i + 1) * block_size]
            pi = np.sum(block) / block_size
            chi_squared += 4 * block_size * (pi - 0.5) ** 2

        p_value = special.gammaincc(num_blocks / 2, chi_squared / 2)

        return {
            "p_value": p_value,
            "passed": p_value >= self.significance_level,
            "description": "Block Frequency Test",
            "statistic": chi_squared,
            "num_blocks": num_blocks,
        }

    def runs_test(self, bits: np.ndarray) -> dict:
        """
        Test 3: Runs Test.

        Determines whether the number of runs of ones and zeros of
        various lengths is as expected for a random sequence.

        Args:
            bits: Binary sequence

        Returns:
            Test result dictionary
        """
        n = len(bits)
        pi = np.sum(bits) / n

        # Pre-test: check if proportion is within bounds
        tau = 2 / np.sqrt(n)
        if abs(pi - 0.5) >= tau:
            return {
                "p_value": 0.0,
                "passed": False,
                "description": "Runs Test",
                "error": "Pre-test failed (proportion out of bounds)",
            }

        # Count runs
        v_obs = 1
        for i in range(1, n):
            if bits[i] != bits[i - 1]:
                v_obs += 1

        # Calculate p-value
        p_value = special.erfc(
            abs(v_obs - 2 * n * pi * (1 - pi)) / (2 * np.sqrt(2 * n) * pi * (1 - pi))
        )

        return {
            "p_value": p_value,
            "passed": p_value >= self.significance_level,
            "description": "Runs Test",
            "statistic": v_obs,
        }

    def longest_run_test(self, bits: np.ndarray) -> dict:
        """
        Test 4: Test for the Longest Run of Ones in a Block.

        Determines whether the length of the longest run of ones within
        the tested sequence is consistent with the length expected for
        a random sequence.

        Args:
            bits: Binary sequence

        Returns:
            Test result dictionary
        """
        n = len(bits)

        # Determine block size and parameters based on sequence length
        if n < 128:
            return {
                "p_value": 0.0,
                "passed": False,
                "description": "Longest Run Test",
                "error": "Sequence too short (need >= 128 bits)",
            }
        elif n < 6272:
            M, K = 8, 3
            v_values = [1, 2, 3, 4]
            pi_values = [0.2148, 0.3672, 0.2305, 0.1875]
        elif n < 750000:
            M, K = 128, 5
            v_values = [4, 5, 6, 7, 8, 9]
            pi_values = [0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124]
        else:
            M, K = 10000, 6
            v_values = [10, 11, 12, 13, 14, 15, 16]
            pi_values = [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727]

        num_blocks = n // M
        frequencies = np.zeros(K + 1)

        for i in range(num_blocks):
            block = bits[i * M : (i + 1) * M]
            # Find longest run of ones in this block
            max_run = 0
            current_run = 0
            for bit in block:
                if bit == 1:
                    current_run += 1
                    max_run = max(max_run, current_run)
                else:
                    current_run = 0

            # Categorize the longest run
            if max_run <= v_values[0]:
                frequencies[0] += 1
            elif max_run >= v_values[-1]:
                frequencies[K] += 1
            else:
                for j in range(1, K):
                    if max_run == v_values[j]:
                        frequencies[j] += 1
                        break

        # Calculate chi-squared statistic
        chi_squared = 0.0
        for i in range(K + 1):
            chi_squared += (frequencies[i] - num_blocks * pi_values[i]) ** 2 / (
                num_blocks * pi_values[i]
            )

        p_value = special.gammaincc(K / 2, chi_squared / 2)

        return {
            "p_value": p_value,
            "passed": p_value >= self.significance_level,
            "description": "Longest Run of Ones Test",
            "statistic": chi_squared,
        }

    def rank_test(self, bits: np.ndarray) -> dict:
        """
        Test 5: Binary Matrix Rank Test.

        Checks for linear dependence among fixed-length substrings of
        the original sequence.

        Args:
            bits: Binary sequence

        Returns:
            Test result dictionary
        """
        n = len(bits)
        M, Q = 32, 32
        num_matrices = n // (M * Q)

        if num_matrices == 0:
            return {
                "p_value": 0.0,
                "passed": False,
                "description": "Rank Test",
                "error": "Sequence too short",
            }

        # Count matrices by rank
        F_M = 0  # Full rank
        F_M1 = 0  # Rank M-1
        F_other = 0  # Other ranks

        for k in range(num_matrices):
            # Create matrix from bits
            matrix = np.zeros((M, Q), dtype=np.int8)
            for i in range(M):
                for j in range(Q):
                    matrix[i, j] = bits[k * M * Q + i * Q + j]

            # Calculate rank using Gaussian elimination
            rank = self._binary_matrix_rank(matrix)

            if rank == M:
                F_M += 1
            elif rank == M - 1:
                F_M1 += 1
            else:
                F_other += 1

        # Calculate chi-squared
        chi_squared = (
            (F_M - 0.2888 * num_matrices) ** 2 / (0.2888 * num_matrices)
            + (F_M1 - 0.5776 * num_matrices) ** 2 / (0.5776 * num_matrices)
            + (F_other - 0.1336 * num_matrices) ** 2 / (0.1336 * num_matrices)
        )

        p_value = np.exp(-chi_squared / 2)

        return {
            "p_value": p_value,
            "passed": p_value >= self.significance_level,
            "description": "Binary Matrix Rank Test",
            "statistic": chi_squared,
        }

    def _binary_matrix_rank(self, matrix: np.ndarray) -> int:
        """Calculate the rank of a binary matrix using Gaussian elimination."""
        m = matrix.copy()
        rows, cols = m.shape
        rank = 0

        for col in range(min(rows, cols)):
            # Find pivot
            pivot_row = None
            for row in range(rank, rows):
                if m[row, col] == 1:
                    pivot_row = row
                    break

            if pivot_row is None:
                continue

            # Swap rows
            m[[rank, pivot_row]] = m[[pivot_row, rank]]

            # Eliminate
            for row in range(rows):
                if row != rank and m[row, col] == 1:
                    m[row] = (m[row] + m[rank]) % 2

            rank += 1

        return rank

    def fft_test(self, bits: np.ndarray) -> dict:
        """
        Test 6: Discrete Fourier Transform (Spectral) Test.

        Detects periodic features in the tested sequence that would
        indicate a deviation from randomness.

        Args:
            bits: Binary sequence

        Returns:
            Test result dictionary
        """
        n = len(bits)
        # Convert to +1, -1 (cast to int64 to avoid uint8 overflow)
        x = 2 * bits.astype(np.int64) - 1

        # Apply FFT
        S = fft(x)
        modulus = np.abs(S[: n // 2])

        # Calculate threshold
        T = np.sqrt(np.log(1 / 0.05) * n)

        # Count peaks below threshold
        N0 = 0.95 * n / 2
        N1 = np.sum(modulus < T)

        d = (N1 - N0) / np.sqrt(n * 0.95 * 0.05 / 4)
        p_value = special.erfc(abs(d) / np.sqrt(2))

        return {
            "p_value": p_value,
            "passed": p_value >= self.significance_level,
            "description": "FFT (Spectral) Test",
            "statistic": d,
            "peaks_below_threshold": N1,
        }

    def non_overlapping_template_test(
        self, bits: np.ndarray, template: np.ndarray = None, block_size: int = 968
    ) -> dict:
        """
        Test 7: Non-overlapping Template Matching Test.

        Detects generators that produce too many occurrences of a given
        non-periodic (aperiodic) pattern.

        Args:
            bits: Binary sequence
            template: Template pattern (default: [0,0,0,0,0,0,0,0,1])
            block_size: Size of blocks (M)

        Returns:
            Test result dictionary
        """
        if template is None:
            template = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1])

        n = len(bits)
        m = len(template)
        N = n // block_size  # Number of blocks

        if N == 0:
            return {
                "p_value": 0.0,
                "passed": False,
                "description": "Non-overlapping Template Test",
                "error": "Sequence too short",
            }

        # Theoretical mean and variance
        mu = (block_size - m + 1) / (2**m)
        sigma_sq = block_size * (1 / (2**m) - (2 * m - 1) / (2 ** (2 * m)))

        # Count template occurrences in each block
        W = np.zeros(N)
        for i in range(N):
            block = bits[i * block_size : (i + 1) * block_size]
            j = 0
            while j <= block_size - m:
                if np.array_equal(block[j : j + m], template):
                    W[i] += 1
                    j += m  # Non-overlapping
                else:
                    j += 1

        # Calculate chi-squared
        chi_squared = np.sum((W - mu) ** 2 / sigma_sq)
        p_value = special.gammaincc(N / 2, chi_squared / 2)

        return {
            "p_value": p_value,
            "passed": p_value >= self.significance_level,
            "description": "Non-overlapping Template Test",
            "statistic": chi_squared,
        }

    def overlapping_template_test(
        self, bits: np.ndarray, template_length: int = 9, block_size: int = 1032
    ) -> dict:
        """
        Test 8: Overlapping Template Matching Test.

        Counts the number of occurrences of pre-specified target strings.

        Args:
            bits: Binary sequence
            template_length: Length of template (all ones)
            block_size: Size of blocks (M)

        Returns:
            Test result dictionary
        """
        n = len(bits)
        m = template_length
        M = block_size
        N = n // M  # Number of blocks
        K = 5  # Number of degrees of freedom

        if N == 0:
            return {
                "p_value": 0.0,
                "passed": False,
                "description": "Overlapping Template Test",
                "error": "Sequence too short",
            }

        template = np.ones(m, dtype=np.int8)

        # Theoretical probabilities (precomputed for m=9)
        pi = [0.364091, 0.185659, 0.139381, 0.100571, 0.070432, 0.139865]

        # Count occurrences in each block
        v = np.zeros(K + 1)
        for i in range(N):
            block = bits[i * M : (i + 1) * M]
            count = 0
            for j in range(M - m + 1):
                if np.array_equal(block[j : j + m], template):
                    count += 1

            if count <= K - 1:
                v[count] += 1
            else:
                v[K] += 1

        # Calculate chi-squared
        chi_squared = 0.0
        for i in range(K + 1):
            chi_squared += (v[i] - N * pi[i]) ** 2 / (N * pi[i])

        p_value = special.gammaincc(K / 2, chi_squared / 2)

        return {
            "p_value": p_value,
            "passed": p_value >= self.significance_level,
            "description": "Overlapping Template Test",
            "statistic": chi_squared,
        }

    def universal_test(self, bits: np.ndarray, L: int = 7, Q: int = 1280) -> dict:
        """
        Test 9: Maurer's "Universal Statistical" Test.

        Detects whether or not the sequence can be significantly compressed.

        Args:
            bits: Binary sequence
            L: Length of each block
            Q: Number of initialization blocks

        Returns:
            Test result dictionary
        """
        n = len(bits)
        K = n // L - Q  # Number of test blocks

        if K <= 0:
            return {
                "p_value": 0.0,
                "passed": False,
                "description": "Universal Test",
                "error": "Sequence too short",
            }

        # Expected values for different L
        expected_values = {
            6: (5.2177052, 2.954),
            7: (6.1962507, 3.125),
            8: (7.1836656, 3.238),
            9: (8.1764248, 3.311),
            10: (9.1723243, 3.356),
            11: (10.170032, 3.384),
            12: (11.168765, 3.401),
            13: (12.168070, 3.410),
        }

        if L not in expected_values:
            L = 7  # Default

        expected_mean, variance = expected_values[L]

        # Initialize table
        T = np.zeros(2**L, dtype=np.int64)

        # Convert blocks to integers
        def block_to_int(block):
            return int("".join(map(str, block)), 2)

        # Initialization phase
        for i in range(Q):
            block = bits[i * L : (i + 1) * L]
            T[block_to_int(block)] = i + 1

        # Test phase
        total = 0.0
        for i in range(Q, Q + K):
            block = bits[i * L : (i + 1) * L]
            idx = block_to_int(block)
            total += np.log2(i + 1 - T[idx])
            T[idx] = i + 1

        fn = total / K
        c = 0.7 - 0.8 / L + (4 + 32 / L) * (K ** (-3 / L)) / 15
        sigma = c * np.sqrt(variance / K)
        stat = (fn - expected_mean) / sigma

        p_value = special.erfc(abs(stat) / np.sqrt(2))

        return {
            "p_value": p_value,
            "passed": p_value >= self.significance_level,
            "description": "Maurer's Universal Test",
            "statistic": fn,
        }

    def linear_complexity_test(self, bits: np.ndarray, block_size: int = 500) -> dict:
        """
        Test 10: Linear Complexity Test.

        Determines whether or not the sequence is complex enough to be
        considered random.

        Args:
            bits: Binary sequence
            block_size: Size of each block (M)

        Returns:
            Test result dictionary
        """
        n = len(bits)
        M = block_size
        N = n // M  # Number of blocks
        K = 6

        if N == 0:
            return {
                "p_value": 0.0,
                "passed": False,
                "description": "Linear Complexity Test",
                "error": "Sequence too short",
            }

        # Theoretical mean
        mu = M / 2 + (9 + (-1) ** (M + 1)) / 36 - (M / 3 + 2 / 9) / (2**M)

        # Probabilities
        pi = [0.010417, 0.03125, 0.125, 0.5, 0.25, 0.0625, 0.020833]

        # Calculate linear complexity for each block
        v = np.zeros(K + 1)
        for i in range(N):
            block = bits[i * M : (i + 1) * M]
            L = self._berlekamp_massey(block)
            T = (-1) ** M * (L - mu) + 2 / 9

            if T <= -2.5:
                v[0] += 1
            elif T <= -1.5:
                v[1] += 1
            elif T <= -0.5:
                v[2] += 1
            elif T <= 0.5:
                v[3] += 1
            elif T <= 1.5:
                v[4] += 1
            elif T <= 2.5:
                v[5] += 1
            else:
                v[6] += 1

        # Calculate chi-squared
        chi_squared = 0.0
        for i in range(K + 1):
            chi_squared += (v[i] - N * pi[i]) ** 2 / (N * pi[i])

        p_value = special.gammaincc(K / 2, chi_squared / 2)

        return {
            "p_value": p_value,
            "passed": p_value >= self.significance_level,
            "description": "Linear Complexity Test",
            "statistic": chi_squared,
        }

    def _berlekamp_massey(self, bits: np.ndarray) -> int:
        """Berlekamp-Massey algorithm to find linear complexity."""
        n = len(bits)
        c = np.zeros(n, dtype=np.int8)
        b = np.zeros(n, dtype=np.int8)
        c[0], b[0] = 1, 1
        L, m = 0, -1

        for N in range(n):
            d = bits[N]
            for i in range(1, L + 1):
                d ^= c[i] & bits[N - i]

            if d == 1:
                t = c.copy()
                for i in range(N - m, n):
                    c[i] ^= b[i - (N - m)]
                if L <= N // 2:
                    L = N + 1 - L
                    m = N
                    b = t

        return L

    def serial_test(self, bits: np.ndarray, m: int = 16) -> dict:
        """
        Test 11: Serial Test.

        Determines whether the number of occurrences of 2^m m-bit
        overlapping patterns is approximately the same.

        Args:
            bits: Binary sequence
            m: Pattern length

        Returns:
            Test result dictionary
        """
        n = len(bits)

        if n < m:
            return {
                "p_value": 0.0,
                "passed": False,
                "description": "Serial Test",
                "error": "Sequence too short",
            }

        # Calculate psi-squared values
        psi_sq_m = self._psi_squared(bits, m)
        psi_sq_m1 = self._psi_squared(bits, m - 1)
        psi_sq_m2 = self._psi_squared(bits, m - 2) if m > 1 else 0

        delta_psi_sq = psi_sq_m - psi_sq_m1
        delta2_psi_sq = psi_sq_m - 2 * psi_sq_m1 + psi_sq_m2

        p_value1 = special.gammaincc(2 ** (m - 2), delta_psi_sq / 2)
        p_value2 = special.gammaincc(2 ** (m - 3), delta2_psi_sq / 2)

        return {
            "p_value": min(p_value1, p_value2),
            "p_value1": p_value1,
            "p_value2": p_value2,
            "passed": p_value1 >= self.significance_level
            and p_value2 >= self.significance_level,
            "description": "Serial Test",
        }

    def _psi_squared(self, bits: np.ndarray, m: int) -> float:
        """Calculate psi-squared statistic for serial test."""
        n = len(bits)
        if m == 0:
            return 0.0

        # Extend sequence cyclically
        extended = np.concatenate([bits, bits[: m - 1]])

        # Count m-bit patterns
        counts = {}
        for i in range(n):
            pattern = tuple(extended[i : i + m])
            counts[pattern] = counts.get(pattern, 0) + 1

        # Calculate psi-squared
        total = sum(c**2 for c in counts.values())
        return (2**m / n) * total - n

    def approximate_entropy_test(self, bits: np.ndarray, m: int = 10) -> dict:
        """
        Test 12: Approximate Entropy Test.

        Compares the frequency of overlapping blocks of two consecutive
        lengths against the expected result for a random sequence.

        Args:
            bits: Binary sequence
            m: Block length

        Returns:
            Test result dictionary
        """
        n = len(bits)

        if n < m + 5:
            return {
                "p_value": 0.0,
                "passed": False,
                "description": "Approximate Entropy Test",
                "error": "Sequence too short",
            }

        phi_m = self._phi(bits, m)
        phi_m1 = self._phi(bits, m + 1)

        apen = phi_m - phi_m1
        chi_squared = 2 * n * (np.log(2) - apen)
        p_value = special.gammaincc(2 ** (m - 1), chi_squared / 2)

        return {
            "p_value": p_value,
            "passed": p_value >= self.significance_level,
            "description": "Approximate Entropy Test",
            "statistic": apen,
        }

    def _phi(self, bits: np.ndarray, m: int) -> float:
        """Calculate phi statistic for approximate entropy test."""
        n = len(bits)
        extended = np.concatenate([bits, bits[: m - 1]])

        # Count m-bit patterns
        counts = {}
        for i in range(n):
            pattern = tuple(extended[i : i + m])
            counts[pattern] = counts.get(pattern, 0) + 1

        # Calculate phi
        total = 0.0
        for c in counts.values():
            if c > 0:
                pi = c / n
                total += pi * np.log(pi)

        return total

    def cumulative_sums_test(self, bits: np.ndarray) -> dict:
        """
        Test 13: Cumulative Sums (Cusum) Test.

        Determines whether the cumulative sum of partial sequences is
        too large or too small.

        Args:
            bits: Binary sequence

        Returns:
            Test result dictionary (both forward and backward)
        """
        n = len(bits)
        x = 2 * bits.astype(np.int64) - 1  # Convert to +1, -1

        # Forward cumulative sum
        S_forward = np.cumsum(x)
        z_forward = float(np.max(np.abs(S_forward)))

        # Backward cumulative sum
        S_backward = np.cumsum(x[::-1])
        z_backward = float(np.max(np.abs(S_backward)))

        # Calculate p-values
        p_forward = self._cusum_p_value(z_forward, n)
        p_backward = self._cusum_p_value(z_backward, n)

        return {
            "p_value": min(p_forward, p_backward),
            "p_value_forward": p_forward,
            "p_value_backward": p_backward,
            "passed": p_forward >= self.significance_level
            and p_backward >= self.significance_level,
            "description": "Cumulative Sums Test",
        }

    def _cusum_p_value(self, z: float, n: int) -> float:
        """Calculate p-value for cumulative sums test."""
        sum1 = 0.0
        sum2 = 0.0

        for k in range(int((-n / z + 1) / 4), int((n / z - 1) / 4) + 1):
            sum1 += special.ndtr((4 * k + 1) * z / np.sqrt(n)) - special.ndtr(
                (4 * k - 1) * z / np.sqrt(n)
            )

        for k in range(int((-n / z - 3) / 4), int((n / z - 1) / 4) + 1):
            sum2 += special.ndtr((4 * k + 3) * z / np.sqrt(n)) - special.ndtr(
                (4 * k + 1) * z / np.sqrt(n)
            )

        return 1 - sum1 + sum2

    def random_excursions_test(self, bits: np.ndarray) -> dict:
        """
        Test 14: Random Excursions Test.

        Determines if the number of visits to a particular state within
        a cycle deviates from expected.

        Args:
            bits: Binary sequence

        Returns:
            Test result dictionary
        """
        n = len(bits)
        x = 2 * bits.astype(np.int64) - 1  # Convert to +1, -1
        S = np.concatenate([[0], np.cumsum(x), [0]])

        # Find cycles (returns to zero)
        zero_crossings = np.where(S == 0)[0]
        J = len(zero_crossings) - 1  # Number of cycles

        if J < 500:
            return {
                "p_value": 0.0,
                "passed": False,
                "description": "Random Excursions Test",
                "error": f"Insufficient cycles ({J} < 500)",
            }

        # States to test
        states = [-4, -3, -2, -1, 1, 2, 3, 4]

        # Theoretical probabilities
        pi = np.array(
            [
                [0.5, 0.25, 0.125, 0.0625, 0.0312, 0.0312],
                [0.75, 0.0625, 0.0469, 0.0352, 0.0264, 0.0791],
                [0.8333, 0.0278, 0.0231, 0.0193, 0.0161, 0.0804],
                [0.875, 0.0156, 0.0137, 0.0120, 0.0105, 0.0733],
            ]
        )

        results = {}
        all_passed = True

        for state in states:
            state_idx = abs(state) - 1
            v = np.zeros(6)

            for i in range(J):
                start = zero_crossings[i]
                end = zero_crossings[i + 1]
                cycle = S[start:end]
                count = np.sum(cycle == state)
                if count >= 5:
                    v[5] += 1
                else:
                    v[count] += 1

            # Chi-squared
            chi_squared = 0.0
            for k in range(6):
                chi_squared += (v[k] - J * pi[state_idx][k]) ** 2 / (
                    J * pi[state_idx][k]
                )

            p_value = special.gammaincc(2.5, chi_squared / 2)
            passed = p_value >= self.significance_level
            results[f"state_{state}"] = {"p_value": p_value, "passed": passed}
            if not passed:
                all_passed = False

        return {
            "p_value": min(r["p_value"] for r in results.values()),
            "passed": all_passed,
            "description": "Random Excursions Test",
            "state_results": results,
            "num_cycles": J,
        }

    def random_excursions_variant_test(self, bits: np.ndarray) -> dict:
        """
        Test 15: Random Excursions Variant Test.

        Detects deviations from the expected number of visits to various
        states in the random walk.

        Args:
            bits: Binary sequence

        Returns:
            Test result dictionary
        """
        n = len(bits)
        x = 2 * bits.astype(np.int64) - 1
        S = np.concatenate([[0], np.cumsum(x), [0]])

        # Find cycles
        zero_crossings = np.where(S == 0)[0]
        J = len(zero_crossings) - 1

        if J < 500:
            return {
                "p_value": 0.0,
                "passed": False,
                "description": "Random Excursions Variant Test",
                "error": f"Insufficient cycles ({J} < 500)",
            }

        # States to test
        states = list(range(-9, 0)) + list(range(1, 10))

        results = {}
        all_passed = True

        for state in states:
            # Count visits to this state
            count = np.sum(S == state)
            p_value = special.erfc(
                abs(count - J) / np.sqrt(2 * J * (4 * abs(state) - 2))
            )

            passed = p_value >= self.significance_level
            results[f"state_{state}"] = {
                "p_value": p_value,
                "passed": passed,
                "count": count,
            }
            if not passed:
                all_passed = False

        return {
            "p_value": min(r["p_value"] for r in results.values()),
            "passed": all_passed,
            "description": "Random Excursions Variant Test",
            "state_results": results,
            "num_cycles": J,
        }

    def run_multiple_sequences(self, sequences: list, test_names: list = None) -> dict:
        """
        Run tests on multiple sequences and calculate pass rate.

        NIST recommends testing multiple sequences from the same generator
        with different seeds to ensure consistency. A single sequence test
        is insufficient for generator evaluation.

        Args:
            sequences: List of binary sequences (numpy arrays)
            test_names: List of test names to run (None = all tests)

        Returns:
            Dictionary with pass rates and individual results
        """
        num_sequences = len(sequences)
        if num_sequences == 0:
            return {"error": "No sequences provided"}

        # Initialize pass counters
        all_results = []
        pass_counts = {}

        for i, bits in enumerate(sequences):
            results = self.run_all_tests(bits)
            all_results.append(results)

            for test_name, result in results.items():
                if test_names is not None and test_name not in test_names:
                    continue
                if test_name not in pass_counts:
                    pass_counts[test_name] = 0
                if result.get("passed", False):
                    pass_counts[test_name] += 1

        # Calculate pass rates
        # NIST criterion: For α=0.01, expected pass rate ≈ 99%
        # Acceptable range: pass_rate >= (1 - α) - 3*sqrt(α*(1-α)/n)
        pass_rates = {}
        for test_name, count in pass_counts.items():
            rate = count / num_sequences
            # Proportion test threshold
            threshold = (1 - self.significance_level) - 3 * np.sqrt(
                self.significance_level * (1 - self.significance_level) / num_sequences
            )
            pass_rates[test_name] = {
                "pass_rate": rate,
                "passed_count": count,
                "total_count": num_sequences,
                "rate_acceptable": rate >= threshold,
                "threshold": threshold,
            }

        # Overall assessment
        overall_pass = all(r["rate_acceptable"] for r in pass_rates.values())

        return {
            "num_sequences": num_sequences,
            "pass_rates": pass_rates,
            "overall_pass": overall_pass,
            "individual_results": all_results,
            "significance_level": self.significance_level,
        }


def print_results(results: Dict[str, dict]) -> None:
    """Print test results in a formatted table."""
    print("\n" + "=" * 70)
    print("NIST SP 800-22 Rev.1a Test Results")
    print("Null Hypothesis (H₀): The sequence is random")
    print("Significance Level (α): 0.01")
    print("Criterion: p-value >= α → PASS (Accept H₀)")
    print("=" * 70)

    passed_count = 0
    total_count = 0

    for name, result in results.items():
        total_count += 1
        status = "PASS" if result["passed"] else "FAIL"
        if result["passed"]:
            passed_count += 1

        p_value = result.get("p_value", 0)
        description = result.get("description", name)
        error = result.get("error", "")

        if error:
            print(f"{description:40s} | {error:20s} | {status}")
        else:
            print(f"{description:40s} | p-value: {p_value:.6f} | {status}")

    print("=" * 70)
    print(f"Total: {passed_count}/{total_count} tests passed")

    # Interpretation guide
    if passed_count == total_count:
        print("→ All tests passed. The sequence appears to be random.")
    elif passed_count >= total_count * 0.96:  # Allow ~1% failure rate
        print("→ Most tests passed. Minor failures may be due to Type I error.")
    else:
        print("→ Multiple tests failed. The sequence may not be sufficiently random.")
    print("=" * 70)


def print_multiple_results(multi_results: dict) -> None:
    """Print results from multiple sequence testing."""
    print("\n" + "=" * 70)
    print("NIST SP 800-22 Rev.1a - Multiple Sequence Analysis")
    print(f"Number of sequences tested: {multi_results['num_sequences']}")
    print(f"Significance level (α): {multi_results['significance_level']}")
    print("=" * 70)

    print(f"{'Test Name':40s} | {'Pass Rate':12s} | {'Threshold':10s} | Status")
    print("-" * 70)

    for test_name, data in multi_results["pass_rates"].items():
        rate_str = f"{data['passed_count']}/{data['total_count']} ({data['pass_rate'] * 100:.1f}%)"
        threshold_str = f"{data['threshold'] * 100:.1f}%"
        status = "OK" if data["rate_acceptable"] else "LOW"
        print(f"{test_name:40s} | {rate_str:12s} | {threshold_str:10s} | {status}")

    print("=" * 70)
    if multi_results["overall_pass"]:
        print("→ Overall: PASS - Generator shows consistent random behavior.")
    else:
        print("→ Overall: FAIL - Generator may have systematic issues.")
    print("=" * 70)


if __name__ == "__main__":
    # Example usage
    import time

    from generator import ChuaRandomGenerator

    print("NIST SP 800-22 Rev.1a Randomness Test Suite")
    print("Testing Chua's Circuit Random Number Generator")

    # Single sequence test
    print("\n" + "#" * 70)
    print("# SINGLE SEQUENCE TEST")
    print("#" * 70)

    rng = ChuaRandomGenerator.create_with_time_seed()
    num_bits = 100000  # Use fewer bits for quick demo (1M recommended)
    bits = rng.generate_bits_xor(num_bits)

    print(f"Generated {num_bits} bits")
    print(f"Ones: {np.sum(bits)} ({100 * np.sum(bits) / num_bits:.2f}%)")

    suite = NISTTestSuite()
    results = suite.run_all_tests(bits)
    print_results(results)

    # Multiple sequence test (NIST recommended)
    print("\n" + "#" * 70)
    print("# MULTIPLE SEQUENCE TEST (NIST Recommended)")
    print("# Testing consistency across different seeds")
    print("#" * 70)

    num_sequences = 10
    bits_per_sequence = 50000
    sequences = []

    print(f"\nGenerating {num_sequences} sequences of {bits_per_sequence} bits each...")
    for i in range(num_sequences):
        rng = ChuaRandomGenerator.create_with_time_seed()
        sequences.append(rng.generate_bits_xor(bits_per_sequence))
        time.sleep(0.001)  # Ensure different seeds

    multi_results = suite.run_multiple_sequences(sequences)
    print_multiple_results(multi_results)
