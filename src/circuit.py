"""
Chua's Circuit Implementation

Differential equations:
    dx/dt = alpha * (y - f(x))
    dy/dt = x - y + z
    dz/dt = -beta * y

where f(x) is a piecewise nonlinear function.
"""

from typing import Tuple

import numpy as np


class ChuaCircuit:
    """Chua's Circuit simulator with sinusoidal nonlinearity."""

    def __init__(
        self,
        alpha: float = 10.814,
        beta: float = 14.0,
        a: float = 1.3,
        b: float = 0.11,
        n_scroll: int = 2,
    ):
        """
        Initialize Chua's Circuit parameters.

        Args:
            alpha: System parameter alpha
            beta: System parameter beta
            a: Nonlinear function parameter a
            b: Nonlinear function parameter b
            n_scroll: Number of scrolls in the attractor (n >= 1)
                      Determines c and d automatically:
                      - c = n_scroll - 1
                      - d = pi if n_scroll is odd, 0 if n_scroll is even
        """
        self.alpha = alpha
        self.beta = beta
        self.a = a
        self.b = b
        self.n_scroll = n_scroll
        # n-scroll <=> n = c + 1, so c = n - 1
        self.c = n_scroll - 1
        # d = pi (n is odd), 0 (n is even)
        self.d = np.pi if n_scroll % 2 == 1 else 0.0

    def f(self, x: float) -> float:
        """
        Piecewise nonlinear function f(x) with sinusoidal middle section.

        f(x) = b * pi * (x - 2ac) / (2a)      if x >= 2ac
             = -b * sin(pi * x / (2a) + d)    if -2ac < x < 2ac
             = b * pi * (x + 2ac) / (2a)      if x <= -2ac

        Args:
            x: Input value

        Returns:
            f(x) value
        """
        threshold = 2 * self.a * self.c

        if x >= threshold:
            return self.b * np.pi * (x - threshold) / (2 * self.a)
        elif x <= -threshold:
            return self.b * np.pi * (x + threshold) / (2 * self.a)
        else:
            return -self.b * np.sin(np.pi * x / (2 * self.a) + self.d)

    def derivatives(self, state: np.ndarray, t: float = 0) -> np.ndarray:
        """
        Compute derivatives of the Chua's circuit equations.

        dx/dt = alpha * (y - f(x))
        dy/dt = x - y + z
        dz/dt = -beta * y

        Args:
            state: Current state [x, y, z]
            t: Time (unused, for ODE solver compatibility)

        Returns:
            Derivatives [dx/dt, dy/dt, dz/dt]
        """
        x, y, z = state

        dx_dt = self.alpha * (y - self.f(x))
        dy_dt = x - y + z
        dz_dt = -self.beta * y

        return np.array([dx_dt, dy_dt, dz_dt])

    def simulate(
        self,
        initial_state: Tuple[float, float, float] = (0.1, 0.0, 0.0),
        dt: float = 0.01,
        num_steps: int = 10000,
        method: str = "rk4",
    ) -> np.ndarray:
        """
        Simulate the Chua's circuit using numerical integration.

        Args:
            initial_state: Initial values (x0, y0, z0)
            dt: Time step
            num_steps: Number of simulation steps
            method: Integration method ('euler' or 'rk4')

        Returns:
            Array of shape (num_steps, 3) containing [x, y, z] at each step
        """
        trajectory = np.zeros((num_steps, 3))
        trajectory[0] = initial_state

        for i in range(1, num_steps):
            if method == "euler":
                trajectory[i] = self._euler_step(trajectory[i - 1], dt)
            else:
                trajectory[i] = self._rk4_step(trajectory[i - 1], dt)

        return trajectory

    def _euler_step(self, state: np.ndarray, dt: float) -> np.ndarray:
        """Euler method integration step."""
        return state + dt * self.derivatives(state)

    def _rk4_step(self, state: np.ndarray, dt: float) -> np.ndarray:
        """4th order Runge-Kutta integration step."""
        k1 = self.derivatives(state)
        k2 = self.derivatives(state + 0.5 * dt * k1)
        k3 = self.derivatives(state + 0.5 * dt * k2)
        k4 = self.derivatives(state + dt * k3)

        return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def chua_classic_f(x: float, m0: float = -1.143, m1: float = -0.714) -> float:
    """
    Classic piecewise-linear Chua's diode characteristic.

    f(x) = m1 * x + (m0 - m1) / 2 * (|x + 1| - |x - 1|)

    Args:
        x: Input voltage
        m0: Slope in inner region
        m1: Slope in outer region

    Returns:
        Nonlinear function output
    """
    return m1 * x + (m0 - m1) / 2 * (np.abs(x + 1) - np.abs(x - 1))


class ChuaCircuitClassic:
    """Classic Chua's Circuit with piecewise-linear nonlinearity."""

    def __init__(
        self,
        alpha: float = 15.6,
        beta: float = 28.0,
        m0: float = -1.143,
        m1: float = -0.714,
    ):
        """
        Initialize Classic Chua's Circuit parameters.

        Args:
            alpha: System parameter (typically 15.6 for double scroll)
            beta: System parameter (typically 28.0 for double scroll)
            m0: Inner slope of nonlinear function
            m1: Outer slope of nonlinear function
        """
        self.alpha = alpha
        self.beta = beta
        self.m0 = m0
        self.m1 = m1

    def f(self, x: float) -> float:
        """Piecewise-linear nonlinear function."""
        return chua_classic_f(x, self.m0, self.m1)

    def derivatives(self, state: np.ndarray, t: float = 0) -> np.ndarray:
        """Compute derivatives of the classic Chua's circuit."""
        x, y, z = state

        dx_dt = self.alpha * (y - x - self.f(x))
        dy_dt = x - y + z
        dz_dt = -self.beta * y

        return np.array([dx_dt, dy_dt, dz_dt])

    def simulate(
        self,
        initial_state: Tuple[float, float, float] = (0.7, 0.0, 0.0),
        dt: float = 0.01,
        num_steps: int = 10000,
        method: str = "rk4",
    ) -> np.ndarray:
        """Simulate the classic Chua's circuit."""
        trajectory = np.zeros((num_steps, 3))
        trajectory[0] = initial_state

        for i in range(1, num_steps):
            if method == "euler":
                trajectory[i] = self._euler_step(trajectory[i - 1], dt)
            else:
                trajectory[i] = self._rk4_step(trajectory[i - 1], dt)

        return trajectory

    def _euler_step(self, state: np.ndarray, dt: float) -> np.ndarray:
        """Euler method integration step."""
        return state + dt * self.derivatives(state)

    def _rk4_step(self, state: np.ndarray, dt: float) -> np.ndarray:
        """4th order Runge-Kutta integration step."""
        k1 = self.derivatives(state)
        k2 = self.derivatives(state + 0.5 * dt * k1)
        k3 = self.derivatives(state + 0.5 * dt * k2)
        k4 = self.derivatives(state + dt * k3)

        return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


if __name__ == "__main__":
    # Example usage
    circuit = ChuaCircuit(alpha=10.0, beta=14.87)
    trajectory = circuit.simulate(
        initial_state=(0.1, 0.0, 0.0), dt=0.01, num_steps=5000
    )
    print(f"Simulation completed: {trajectory.shape[0]} steps")
    print(
        f"Final state: x={trajectory[-1, 0]:.4f}, y={trajectory[-1, 1]:.4f}, z={trajectory[-1, 2]:.4f}"
    )
