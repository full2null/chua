"""
Chaos-based Binary Random Number Generator using Chua's Circuit.

This module generates pseudo-random binary sequences from the chaotic
behavior of Chua's circuit.
"""

import struct
import time
from typing import Optional, Tuple

import numpy as np

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

    # Fallback: identity decorator
    def njit(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


from circuit import ChuaCircuit


@njit(cache=False)  # cache=False to ensure dt changes take effect immediately
def _simulate_steps_fast(
    state: np.ndarray,
    num_steps: int,
    alpha: float,
    beta: float,
    a: float,
    b: float,
    c: float,
    d: float,
    dt: float,
) -> np.ndarray:
    """
    JIT-compiled fast simulation of Chua's circuit.

    This function is compiled to machine code by Numba,
    providing ~50-100x speedup over pure Python.
    """
    trajectory = np.zeros((num_steps, 3))
    threshold = 2 * a * c
    pi = np.pi

    x, y, z = state[0], state[1], state[2]

    for i in range(num_steps):
        # k1
        if x >= threshold:
            fx = b * pi * (x - threshold) / (2 * a)
        elif x <= -threshold:
            fx = b * pi * (x + threshold) / (2 * a)
        else:
            fx = -b * np.sin(pi * x / (2 * a) + d)

        k1_x = alpha * (y - fx)
        k1_y = x - y + z
        k1_z = -beta * y

        # k2
        x2 = x + 0.5 * dt * k1_x
        y2 = y + 0.5 * dt * k1_y
        z2 = z + 0.5 * dt * k1_z

        if x2 >= threshold:
            fx2 = b * pi * (x2 - threshold) / (2 * a)
        elif x2 <= -threshold:
            fx2 = b * pi * (x2 + threshold) / (2 * a)
        else:
            fx2 = -b * np.sin(pi * x2 / (2 * a) + d)

        k2_x = alpha * (y2 - fx2)
        k2_y = x2 - y2 + z2
        k2_z = -beta * y2

        # k3
        x3 = x + 0.5 * dt * k2_x
        y3 = y + 0.5 * dt * k2_y
        z3 = z + 0.5 * dt * k2_z

        if x3 >= threshold:
            fx3 = b * pi * (x3 - threshold) / (2 * a)
        elif x3 <= -threshold:
            fx3 = b * pi * (x3 + threshold) / (2 * a)
        else:
            fx3 = -b * np.sin(pi * x3 / (2 * a) + d)

        k3_x = alpha * (y3 - fx3)
        k3_y = x3 - y3 + z3
        k3_z = -beta * y3

        # k4
        x4 = x + dt * k3_x
        y4 = y + dt * k3_y
        z4 = z + dt * k3_z

        if x4 >= threshold:
            fx4 = b * pi * (x4 - threshold) / (2 * a)
        elif x4 <= -threshold:
            fx4 = b * pi * (x4 + threshold) / (2 * a)
        else:
            fx4 = -b * np.sin(pi * x4 / (2 * a) + d)

        k4_x = alpha * (y4 - fx4)
        k4_y = x4 - y4 + z4
        k4_z = -beta * y4

        # Update state
        x = x + (dt / 6.0) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x)
        y = y + (dt / 6.0) * (k1_y + 2 * k2_y + 2 * k3_y + k4_y)
        z = z + (dt / 6.0) * (k1_z + 2 * k2_z + 2 * k3_z + k4_z)

        trajectory[i, 0] = x
        trajectory[i, 1] = y
        trajectory[i, 2] = z

    return trajectory


class ChuaRandomGenerator:
    """Binary random number generator based on Chua's circuit chaos."""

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
    ):
        """
        Initialize the chaos-based random generator.

        Args:
            alpha: Chua circuit parameter alpha
            beta: Chua circuit parameter beta
            a: Nonlinear function parameter a
            b: Nonlinear function parameter b
            n_scroll: Number of scrolls in the attractor
            initial_state: Initial state (x0, y0, z0). If None, uses default.
            dt: Time step for simulation
            transient_steps: Number of initial steps to skip (transient phase)
        """
        self.circuit = ChuaCircuit(alpha=alpha, beta=beta, a=a, b=b, n_scroll=n_scroll)
        self.dt = dt
        self.transient_steps = transient_steps

        # Initialize state
        if initial_state is None:
            self.state = np.array([0.1, 0.0, 0.0])
        else:
            self.state = np.array(initial_state)

        # Run transient phase to reach the attractor
        self._skip_transient()

    def _skip_transient(self) -> None:
        """Skip transient phase to reach the chaotic attractor."""
        for _ in range(self.transient_steps):
            self.state = self.circuit._rk4_step(self.state, self.dt)

    def _step(self) -> np.ndarray:
        """Advance one simulation step and return new state."""
        self.state = self.circuit._rk4_step(self.state, self.dt)
        return self.state

    def generate_bits_threshold(
        self, num_bits: int, variable: str = "x", threshold: float = 0.0
    ) -> np.ndarray:
        """
        Generate binary sequence using threshold method.

        If variable > threshold: bit = 1
        If variable <= threshold: bit = 0

        Args:
            num_bits: Number of bits to generate
            variable: Which variable to use ('x', 'y', or 'z')
            threshold: Threshold value for comparison

        Returns:
            Binary array of length num_bits
        """
        var_idx = {"x": 0, "y": 1, "z": 2}[variable]
        bits = np.zeros(num_bits, dtype=np.uint8)

        for i in range(num_bits):
            state = self._step()
            bits[i] = 1 if state[var_idx] > threshold else 0

        return bits

    def generate_bits_sign(self, num_bits: int, variable: str = "x") -> np.ndarray:
        """
        Generate binary sequence using sign method.

        If variable >= 0: bit = 1
        If variable < 0: bit = 0

        Args:
            num_bits: Number of bits to generate
            variable: Which variable to use ('x', 'y', or 'z')

        Returns:
            Binary array of length num_bits
        """
        return self.generate_bits_threshold(num_bits, variable, threshold=0.0)

    def generate_bits_lsb(
        self, num_bits: int, variable: str = "x", num_lsb: int = 4
    ) -> np.ndarray:
        """
        Generate binary sequence by extracting LSBs from floating point.

        Extracts the least significant bits from the mantissa of
        the floating-point representation.

        Args:
            num_bits: Number of bits to generate
            variable: Which variable to use ('x', 'y', or 'z')
            num_lsb: Number of LSBs to extract per step

        Returns:
            Binary array of length num_bits
        """
        var_idx = {"x": 0, "y": 1, "z": 2}[variable]
        bits = []

        while len(bits) < num_bits:
            state = self._step()
            value = state[var_idx]

            # Convert float to integer bits (IEEE 754 representation)
            int_bits = struct.unpack("Q", struct.pack("d", value))[0]

            # Extract LSBs from mantissa
            for j in range(num_lsb):
                bits.append((int_bits >> j) & 1)
                if len(bits) >= num_bits:
                    break

        return np.array(bits[:num_bits], dtype=np.uint8)

    def generate_bits_xor(self, num_bits: int) -> np.ndarray:
        """
        Generate binary sequence using XOR of LSBs from x, y, z.

        For each step:
        1. Convert x, y, z to 64-bit binary representation
        2. Extract LSB (Least Significant Bit) from each
        3. XOR the three LSBs to produce one bit

        Args:
            num_bits: Number of bits to generate

        Returns:
            Binary array of length num_bits
        """
        # Vectorized simulation for speed
        trajectory = self._simulate_steps(num_bits)

        # Extract LSBs using vectorized operations
        # View floats as uint64 to get IEEE 754 representation
        x_bits = trajectory[:, 0].view(np.uint64) & 1
        y_bits = trajectory[:, 1].view(np.uint64) & 1
        z_bits = trajectory[:, 2].view(np.uint64) & 1

        # XOR the LSBs
        bits = (x_bits ^ y_bits ^ z_bits).astype(np.uint8)

        # Update internal state to last position
        self.state = trajectory[-1].copy()

        return bits

    def _simulate_steps(self, num_steps: int) -> np.ndarray:
        """
        Simulate multiple steps efficiently.

        Args:
            num_steps: Number of simulation steps

        Returns:
            Array of shape (num_steps, 3) with trajectory
        """
        # Use JIT-compiled version if Numba is available
        trajectory = _simulate_steps_fast(
            self.state,
            num_steps,
            self.circuit.alpha,
            self.circuit.beta,
            self.circuit.a,
            self.circuit.b,
            self.circuit.c,
            self.circuit.d,
            self.dt,
        )
        return trajectory

    def generate_bits_derivative(
        self, num_bits: int, variable: str = "x"
    ) -> np.ndarray:
        """
        Generate binary sequence based on derivative sign.

        If d(variable)/dt >= 0: bit = 1
        If d(variable)/dt < 0: bit = 0

        Args:
            num_bits: Number of bits to generate
            variable: Which variable to use ('x', 'y', or 'z')

        Returns:
            Binary array of length num_bits
        """
        var_idx = {"x": 0, "y": 1, "z": 2}[variable]
        bits = np.zeros(num_bits, dtype=np.uint8)

        prev_value = self.state[var_idx]
        for i in range(num_bits):
            state = self._step()
            curr_value = state[var_idx]
            bits[i] = 1 if curr_value >= prev_value else 0
            prev_value = curr_value

        return bits

    def generate_bytes(self, num_bytes: int, method: str = "xor") -> bytes:
        """
        Generate random bytes.

        Args:
            num_bytes: Number of bytes to generate
            method: Bit generation method ('threshold', 'sign', 'lsb', 'xor', 'derivative')

        Returns:
            Random bytes
        """
        num_bits = num_bytes * 8

        if method == "threshold":
            bits = self.generate_bits_threshold(num_bits)
        elif method == "sign":
            bits = self.generate_bits_sign(num_bits)
        elif method == "lsb":
            bits = self.generate_bits_lsb(num_bits)
        elif method == "xor":
            bits = self.generate_bits_xor(num_bits)
        elif method == "derivative":
            bits = self.generate_bits_derivative(num_bits)
        else:
            raise ValueError(f"Unknown method: {method}")

        return self._bits_to_bytes(bits)

    def generate_int(self, num_bits: int = 32, method: str = "xor") -> int:
        """
        Generate a random integer.

        Args:
            num_bits: Number of bits for the integer
            method: Bit generation method

        Returns:
            Random integer
        """
        random_bytes = self.generate_bytes((num_bits + 7) // 8, method)
        result = int.from_bytes(random_bytes, byteorder="big")
        # Mask to exact number of bits
        return result & ((1 << num_bits) - 1)

    def generate_float(self, method: str = "xor") -> float:
        """
        Generate a random float in [0, 1).

        Args:
            method: Bit generation method

        Returns:
            Random float in [0, 1)
        """
        random_int = self.generate_int(53, method)
        return random_int / (1 << 53)

    @staticmethod
    def _bits_to_bytes(bits: np.ndarray) -> bytes:
        """Convert bit array to bytes."""
        # Pad to multiple of 8
        padded_len = ((len(bits) + 7) // 8) * 8
        padded_bits = np.zeros(padded_len, dtype=np.uint8)
        padded_bits[: len(bits)] = bits

        # Convert to bytes
        byte_array = []
        for i in range(0, padded_len, 8):
            byte_val = 0
            for j in range(8):
                byte_val = (byte_val << 1) | padded_bits[i + j]
            byte_array.append(byte_val)

        return bytes(byte_array)

    def reset(self, initial_state: Optional[Tuple[float, float, float]] = None) -> None:
        """
        Reset the generator state.

        Args:
            initial_state: New initial state. If None, uses default.
        """
        if initial_state is None:
            self.state = np.array([0.1, 0.0, 0.0])
        else:
            self.state = np.array(initial_state)
        self._skip_transient()

    def seed_from_time(self) -> None:
        """
        Seed the generator using current time in nanoseconds.

        Uses time.time_ns() to create unpredictable initial state.
        The nanosecond timestamp is normalized and used as the x0 value.
        """
        ns = time.time_ns()
        # Normalize to a reasonable range for the chaotic system
        x0 = (ns % 1_000_000_000) / 1_000_000_000  # 0 ~ 1 range
        self.state = np.array([x0, 0.0, 0.0])
        self._skip_transient()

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
    ) -> "ChuaRandomGenerator":
        """
        Create a new generator seeded with current time.

        Convenience factory method that automatically seeds the generator
        using time.time_ns() for unpredictable output.

        Returns:
            New ChuaRandomGenerator instance with time-based seed
        """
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
        )


def bits_to_binary_string(bits: np.ndarray) -> str:
    """Convert bit array to binary string."""
    return "".join(str(b) for b in bits)


def save_bits_to_file(bits: np.ndarray, filename: str, format: str = "binary") -> None:
    """
    Save generated bits to file.

    Args:
        bits: Bit array to save
        filename: Output filename
        format: 'binary' for raw bytes, 'text' for ASCII 0/1
    """
    if format == "binary":
        byte_data = ChuaRandomGenerator._bits_to_bytes(bits)
        with open(filename, "wb") as f:
            f.write(byte_data)
    elif format == "text":
        with open(filename, "w") as f:
            f.write(bits_to_binary_string(bits))
    else:
        raise ValueError(f"Unknown format: {format}")


if __name__ == "__main__":
    # Example usage
    print("Chua's Circuit Random Number Generator")
    print("=" * 50)

    # Demo 1: Fixed seed (reproducible)
    print("\n[1] Fixed seed (reproducible):")
    rng = ChuaRandomGenerator(n_scroll=2)
    bits = rng.generate_bits_xor(32)
    print(f"Run 1: {bits_to_binary_string(bits)}")
    rng.reset()
    bits = rng.generate_bits_xor(32)
    print(f"Run 2: {bits_to_binary_string(bits)} (same as Run 1)")

    # Demo 2: Time-based seed (different each run)
    print("\n[2] Time-based seed (different each run):")
    for i in range(3):
        rng = ChuaRandomGenerator.create_with_time_seed()
        bits = rng.generate_bits_xor(32)
        print(f"Run {i + 1}: {bits_to_binary_string(bits)}")
        time.sleep(0.001)  # Small delay to ensure different timestamp

    # Demo 3: Manual time seeding
    print("\n[3] Manual time seeding:")
    rng = ChuaRandomGenerator(n_scroll=2)
    rng.seed_from_time()
    print(f"After seed_from_time(): {bits_to_binary_string(rng.generate_bits_xor(32))}")

    # Demo 4: Generate various random values
    print("\n[4] Random values with time seed:")
    rng = ChuaRandomGenerator.create_with_time_seed()
    print(f"Random int (32-bit): {rng.generate_int(32)}")
    print(f"Random float: {rng.generate_float():.10f}")
    print(f"Random bytes (16): {rng.generate_bytes(16).hex()}")
