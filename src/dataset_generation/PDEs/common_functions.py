"""Shared helpers used across PDE solver classes (e.g. random IC generators).

Contents here are PDE-domain utilities reused by multiple PDE subclasses.
For dataset I/O / normalization helpers, see ``src.dataset_generation.support_functions``.
"""
import numpy as np
from math import pi
import jax
import jax.numpy as jnp


def generate_random_ic(correlation_length, amplitude, n_grid_points, domain_length, rng):
    """Sample a periodic initial condition with a Gaussian power spectrum.

    Returns a length-``n_grid_points`` array, rescaled so its empirical std
    equals ``amplitude``.
    """
    N = n_grid_points
    L = domain_length
    k = np.fft.rfftfreq(N, d=L / N) * 2 * pi
    power_spectrum = np.exp(-0.5 * (k * correlation_length) ** 2)
    power_spectrum[0] = 0
    phases = rng.uniform(0, 2 * pi, size=len(k))
    magnitudes = rng.standard_normal(size=len(k))
    coeffs = magnitudes * np.sqrt(power_spectrum) * np.exp(1j * phases)
    u0 = np.fft.irfft(coeffs, n=N)
    u0 = amplitude * u0 / (np.std(u0) + 1e-10)
    return u0

def generate_random_ic_JAX(correlation_length, amplitude, n_grid_points, domain_length, key):
    """Sample a periodic initial condition with a Gaussian power spectrum (JAX).

    Traceable/differentiable JAX version of ``generate_random_ic``.
    ``key`` is a ``jax.random.PRNGKey``. Returns a length-``n_grid_points``
    array, rescaled so its empirical std equals ``amplitude``.
    """
    N = n_grid_points
    L = domain_length
    k = jnp.fft.rfftfreq(N, d=L / N) * 2 * pi
    # Compute the amplitude spectrum directly as exp(-0.25*(k*cl)^2), i.e.
    # sqrt(exp(-0.5*(k*cl)^2)), without ever calling sqrt: at high-k indices the
    # PS underflows to 0 and sqrt(0) under JVP gives 0/0 = NaN, contaminating
    # every downstream derivative. exp is smooth everywhere — no NaN trap.
    amp = jnp.exp(-0.25 * (k * correlation_length) ** 2)
    amp = amp.at[0].set(0.0)  # zero the DC mode
    k_phase, k_mag = jax.random.split(key)
    phases = jax.random.uniform(k_phase, shape=k.shape, minval=0.0, maxval=2 * pi)
    magnitudes = jax.random.normal(k_mag, shape=k.shape)
    coeffs = magnitudes * amp * jnp.exp(1j * phases)
    u0 = jnp.fft.irfft(coeffs, n=N)
    return amplitude * u0 / (jnp.std(u0) + 1e-10)


def generate_gaussian_ic(mean, std, n_grid_points, domain_length):
    """Build a deterministic Gaussian bump IC on a periodic 1D domain.

    Returns ``u(x) = exp(-((x - mean)^2) / (2 * std^2))`` evaluated on a
    uniform grid of ``n_grid_points`` points covering ``[0, domain_length)``.
    """
    x = np.linspace(0.0, domain_length, n_grid_points, endpoint=False)
    return np.exp(-0.5 * ((x - mean) / std) ** 2)

def generate_gaussian_ic_JAX(mean, std, n_grid_points, domain_length):
    """Build a deterministic Gaussian bump IC on a periodic 1D domain.

    Returns ``u(x) = exp(-((x - mean)^2) / (2 * std^2))`` evaluated on a
    uniform grid of ``n_grid_points`` points covering ``[0, domain_length)``.
    """
    x = jnp.linspace(0.0, domain_length, n_grid_points, endpoint=False)
    return jnp.exp(-0.5 * ((x - mean) / std) ** 2)
