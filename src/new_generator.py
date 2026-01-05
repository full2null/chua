"""
Conditioned Chaos-based Random Number Generator using Chua's Circuit.

This module extends the basic Chua RNG with conditioning functions
to improve min-entropy and pass NIST SP 800-90B requirements.

Conditioning methods:
1. SHA-256 Hash Conditioning (NIST recommended)
2. Von Neumann Extractor (bias removal)
3. XOR Folding (simple compression)
"""

import hashlib
import time
from typing import Optional, Tuple

import numpy as np

from generator import ChuaRandomGenerator


class ConditionedChuaRNG(ChuaRandomGenerator):
    """
    Chua's Circuit RNG with cryptographic conditioning.

    Conditioning improves the entropy density by compressing raw bits
    through cryptographic functions, resulting in near-ideal randomness.

    Trade-off: More raw bits needed → Fewer conditioned bits output
    """

    def __init__(
        self,
        alpha: float = 10.814,
        beta: float = 14.0,
        a: float = 1.3,
        b: float = 0.11,
        n_scroll: int = 2,
        initial_state: Optional[Tuple[float, float, float]] = None,
        dt: float = 0.01,
        transient_steps: int = 1000,
        conditioning_ratio: float = 4.0,
    ):
        """
        Initialize the conditioned RNG.

        Args:
            conditioning_ratio: Raw bits / Output bits ratio for conditioning.
                               Higher = better quality but slower.
                               Default 4.0 means 4 raw bits → 1 conditioned bit.
        """
        super().__init__(
            alpha=alpha,
            beta=beta,
            a=a,
            b=b,
            n_scroll=n_scroll,
            initial_state=initial_state,
            dt=dt,
            transient_steps=transient_steps,
        )
        self.conditioning_ratio = conditioning_ratio

    # =========================================================================
    # SHA-256 Conditioning (NIST SP 800-90B Recommended)
    # =========================================================================

    def generate_bits_sha256(self, num_bits: int) -> np.ndarray:
        """
        Generate conditioned bits using SHA-256 hash function.

        Process:
        1. Generate raw_bits = num_bits * conditioning_ratio
        2. Hash raw_bits with SHA-256
        3. Extract num_bits from hash output
        4. If need more, chain multiple hashes

        This is the NIST recommended conditioning method.

        Args:
            num_bits: Number of conditioned bits to generate

        Returns:
            Conditioned binary array with near-ideal entropy
        """
        output_bits = []
        counter = 0

        while len(output_bits) < num_bits:
            # Generate raw bits (with margin for conditioning)
            raw_bits_needed = int(256 * self.conditioning_ratio)
            raw_bits = super().generate_bits_xor(raw_bits_needed)

            # Convert to bytes
            raw_bytes = self._bits_to_bytes(raw_bits)

            # Add counter for uniqueness (prevents same hash if raw bits repeat)
            counter_bytes = counter.to_bytes(4, "big")

            # SHA-256 conditioning
            hash_input = raw_bytes + counter_bytes
            hash_output = hashlib.sha256(hash_input).digest()

            # Convert hash to bits
            for byte in hash_output:
                for i in range(7, -1, -1):
                    output_bits.append((byte >> i) & 1)
                    if len(output_bits) >= num_bits:
                        break
                if len(output_bits) >= num_bits:
                    break

            counter += 1

        return np.array(output_bits[:num_bits], dtype=np.uint8)

    def generate_bytes_sha256(self, num_bytes: int) -> bytes:
        """Generate conditioned random bytes using SHA-256."""
        bits = self.generate_bits_sha256(num_bytes * 8)
        return self._bits_to_bytes(bits)

    # =========================================================================
    # Von Neumann Extractor (Bias Removal)
    # =========================================================================

    def generate_bits_von_neumann(self, num_bits: int) -> np.ndarray:
        """
        Generate bits using Von Neumann extractor.

        Process:
        - Read pairs of bits
        - 01 → output 0
        - 10 → output 1
        - 00, 11 → discard (no output)

        This removes bias but is inefficient (expect ~25% yield).
        Best for removing simple bias, not for cryptographic use alone.

        Args:
            num_bits: Number of output bits desired

        Returns:
            Debiased binary array
        """
        output_bits = []

        # Estimate raw bits needed (25% efficiency + 50% margin)
        estimated_raw = int(num_bits * 8)

        while len(output_bits) < num_bits:
            raw_bits = super().generate_bits_xor(estimated_raw)

            for i in range(0, len(raw_bits) - 1, 2):
                b1, b2 = raw_bits[i], raw_bits[i + 1]

                if b1 == 0 and b2 == 1:
                    output_bits.append(0)
                elif b1 == 1 and b2 == 0:
                    output_bits.append(1)
                # 00 and 11 are discarded

                if len(output_bits) >= num_bits:
                    break

            # If still not enough, generate more
            estimated_raw = int((num_bits - len(output_bits)) * 8)
            if estimated_raw < 100:
                estimated_raw = 100

        return np.array(output_bits[:num_bits], dtype=np.uint8)

    # =========================================================================
    # XOR Folding (Simple Compression)
    # =========================================================================

    def generate_bits_xor_fold(self, num_bits: int, fold_ratio: int = 4) -> np.ndarray:
        """
        Generate bits using XOR folding.

        Process:
        - Take fold_ratio consecutive bits
        - XOR them together to produce 1 output bit

        Simple but effective for improving independence.

        Args:
            num_bits: Number of output bits desired
            fold_ratio: Number of input bits per output bit (default 4)

        Returns:
            XOR-folded binary array
        """
        raw_bits_needed = num_bits * fold_ratio
        raw_bits = super().generate_bits_xor(raw_bits_needed)

        output_bits = np.zeros(num_bits, dtype=np.uint8)

        for i in range(num_bits):
            start = i * fold_ratio
            chunk = raw_bits[start : start + fold_ratio]
            output_bits[i] = np.bitwise_xor.reduce(chunk)

        return output_bits

    # =========================================================================
    # Combined Conditioning (Best Quality)
    # =========================================================================

    def generate_bits_full_conditioning(self, num_bits: int) -> np.ndarray:
        """
        Apply full conditioning pipeline for maximum entropy.

        Pipeline:
        1. Generate raw bits from Chua circuit
        2. Von Neumann extraction (remove bias)
        3. SHA-256 hashing (cryptographic conditioning)

        This provides the highest quality output but is slowest.

        Args:
            num_bits: Number of output bits desired

        Returns:
            Fully conditioned binary array (H_min ≈ 1.0)
        """
        # Step 1: Generate raw bits with Von Neumann
        # Need more due to VN's ~25% efficiency
        vn_bits_needed = int(256 * self.conditioning_ratio * 4)
        vn_bits = self.generate_bits_von_neumann(vn_bits_needed)

        # Step 2: SHA-256 conditioning
        output_bits = []
        counter = 0

        while len(output_bits) < num_bits:
            # Use chunks of Von Neumann output
            chunk_size = min(256, len(vn_bits) - counter * 256)
            if chunk_size <= 0:
                # Generate more VN bits if needed
                extra_vn = self.generate_bits_von_neumann(256 * 4)
                vn_bits = np.concatenate([vn_bits, extra_vn])
                chunk_size = 256

            start = counter * 256
            chunk = vn_bits[start : start + chunk_size]

            # Pad if necessary
            if len(chunk) < 32:
                chunk = np.concatenate(
                    [chunk, np.zeros(32 - len(chunk), dtype=np.uint8)]
                )

            chunk_bytes = self._bits_to_bytes(chunk)
            counter_bytes = counter.to_bytes(4, "big")

            hash_output = hashlib.sha256(chunk_bytes + counter_bytes).digest()

            for byte in hash_output:
                for i in range(7, -1, -1):
                    output_bits.append((byte >> i) & 1)
                    if len(output_bits) >= num_bits:
                        break
                if len(output_bits) >= num_bits:
                    break

            counter += 1

        return np.array(output_bits[:num_bits], dtype=np.uint8)

    # =========================================================================
    # Convenience Methods
    # =========================================================================

    def generate_bits(self, num_bits: int, method: str = "sha256") -> np.ndarray:
        """
        Generate conditioned bits using specified method.

        Args:
            num_bits: Number of bits to generate
            method: Conditioning method
                   - "sha256": SHA-256 hash (recommended)
                   - "von_neumann": Von Neumann extractor
                   - "xor_fold": XOR folding
                   - "full": Von Neumann + SHA-256
                   - "raw": No conditioning (original)

        Returns:
            Binary array
        """
        if method == "sha256":
            return self.generate_bits_sha256(num_bits)
        elif method == "von_neumann":
            return self.generate_bits_von_neumann(num_bits)
        elif method == "xor_fold":
            return self.generate_bits_xor_fold(num_bits)
        elif method == "full":
            return self.generate_bits_full_conditioning(num_bits)
        elif method == "raw":
            return super().generate_bits_xor(num_bits)
        else:
            raise ValueError(f"Unknown conditioning method: {method}")

    def generate_bytes_conditioned(
        self, num_bytes: int, method: str = "sha256"
    ) -> bytes:
        """Generate conditioned random bytes."""
        bits = self.generate_bits(num_bytes * 8, method)
        return self._bits_to_bytes(bits)

    def generate_int_conditioned(
        self, num_bits: int = 32, method: str = "sha256"
    ) -> int:
        """Generate a conditioned random integer."""
        random_bytes = self.generate_bytes_conditioned((num_bits + 7) // 8, method)
        result = int.from_bytes(random_bytes, byteorder="big")
        return result & ((1 << num_bits) - 1)

    def generate_float_conditioned(self, method: str = "sha256") -> float:
        """Generate a conditioned random float in [0, 1)."""
        random_int = self.generate_int_conditioned(53, method)
        return random_int / (1 << 53)

    @classmethod
    def create_with_time_seed(
        cls,
        alpha: float = 10.814,
        beta: float = 14.0,
        a: float = 1.3,
        b: float = 0.11,
        n_scroll: int = 2,
        dt: float = 0.01,
        transient_steps: int = 1000,
        conditioning_ratio: float = 4.0,
    ) -> "ConditionedChuaRNG":
        """Create a new conditioned generator seeded with current time."""
        ns = time.time_ns()
        x0 = (ns % 1_000_000_000) / 1_000_000_000
        return cls(
            alpha=alpha,
            beta=beta,
            a=a,
            b=b,
            n_scroll=n_scroll,
            initial_state=(x0, 0.0, 0.0),
            dt=dt,
            transient_steps=transient_steps,
            conditioning_ratio=conditioning_ratio,
        )


def compare_conditioning_methods():
    """Compare entropy of different conditioning methods."""
    from new_nist_suite import NIST90BTestSuite

    print("=" * 70)
    print("Comparing Conditioning Methods")
    print("=" * 70)

    num_bits = 100000
    methods = ["raw", "xor_fold", "von_neumann", "sha256"]

    suite = NIST90BTestSuite()

    for method in methods:
        print(f"\n{'=' * 70}")
        print(f"Method: {method.upper()}")
        print("=" * 70)

        rng = ConditionedChuaRNG.create_with_time_seed()

        start = time.time()
        bits = rng.generate_bits(num_bits, method)
        gen_time = time.time() - start

        print(f"Generated {num_bits:,} bits in {gen_time:.2f}s")
        print(f"Ones: {np.sum(bits):,} ({100 * np.sum(bits) / num_bits:.2f}%)")

        results = suite.run_all_estimators(bits, is_binary=True)

        # Print key metrics
        print("\nKey Estimators:")
        print(f"  Most Common Value: {results['most_common_value']['min_entropy']:.4f}")
        print(f"  Compression:       {results['compression']['min_entropy']:.4f}")
        print(f"  t-Tuple:           {results['t_tuple']['min_entropy']:.4f}")
        print(f"  FINAL:             {results['final_min_entropy']:.4f}")


if __name__ == "__main__":
    print("Conditioned Chua's Circuit RNG")
    print("=" * 70)

    # Basic demo
    print("\n[1] SHA-256 Conditioned Output:")
    rng = ConditionedChuaRNG.create_with_time_seed()
    bits = rng.generate_bits_sha256(64)
    print(f"64 bits: {''.join(map(str, bits))}")

    print("\n[2] Random values with conditioning:")
    print(f"Int (32-bit):  {rng.generate_int_conditioned(32)}")
    print(f"Float:         {rng.generate_float_conditioned():.15f}")
    print(f"Bytes (16):    {rng.generate_bytes_conditioned(16).hex()}")

    # Compare methods
    print("\n[3] Comparing conditioning methods...")
    compare_conditioning_methods()
