"""1D diffusion dataset.

Parameter convention: ``parameters = (D, ic_param_1, ic_param_2)``, where
``D`` is the diffusion coefficient and ``ic_param_1/2`` are the two scalar
controls of the chosen initial-condition generator. The IC generator is
swappable — to switch trial setups, change ONLY the import and the
``generate_*_ic(...)`` call in ``_solve_one_task``. Everything else (the
``seed`` arg, the ``rng`` object) is intentionally kept wired up even though
the currently active deterministic IC ignores it, so swapping back to a
stochastic IC is a one-line change.

Currently active: ``generate_gaussian_ic(mean, std, ...)`` → deterministic
Gaussian bump (ic_param_1 = mean, ic_param_2 = std).
Alternative: ``generate_random_ic(correlation_length, amplitude, ..., rng)``
→ random periodic field with Gaussian power spectrum (ic_param_1 =
correlation_length, ic_param_2 = amplitude). When swapping, also update
parameter ranges in ``configs/configs_datasets/config_dataset_general.yaml``.
"""
from functools import partial
from math import pi

import numpy as np
import jax
import jax.numpy as jnp

from src.dataset_generation.base_dataset import Generate_Dataset
from src.dataset_generation.PDEs.common_functions import generate_gaussian_ic, generate_random_ic, generate_random_ic_JAX, generate_gaussian_ic_JAX


def solve_with_FTCS(ic_param_1:float, ic_param_2:float, n_grid_points:int, domain_length:float,
                    rng:float, dt: float, r: float, n_time_samples: int, t_end: float = 1.0):
    
    u0 = generate_gaussian_ic(ic_param_1, ic_param_2, n_grid_points, domain_length)
    n_steps = int(round(t_end / dt))
    save_idx = np.linspace(0, n_steps, n_time_samples, dtype=int)
    save_set = set(save_idx.tolist())

    u = u0.astype(np.float64, copy=True)
    fields = []
    T = []
    for step in range(n_steps + 1):
        if step in save_set:
            fields.append(u.copy())
            T.append(step * dt)
        if step < n_steps:
            laplacian = np.roll(u, -1) - 2.0 * u + np.roll(u, 1) #periodic BCs
            u = u + r * laplacian
    return np.array(fields, dtype=np.float32), np.array(T, dtype=np.float32)

# jit: compile-once, run-fast. static_argnames: baked into the compiled code
# (needed because they set shapes/loop length / select code paths); changing
# their value triggers a recompile.
@partial(jax.jit, static_argnames=("n_steps", "n_time_samples",
                                   "n_grid_points", "compute_jacobians"))
def solve_with_FTCS_jax(D, ic_param_1, ic_param_2, key,
                        dt, dx, domain_length,
                        n_steps, n_time_samples, n_grid_points,
                        compute_jacobians: bool = False):
    """FTCS solve in JAX. Returns (fields, d/dD, d/dp1, d/dp2, T).

    When ``compute_jacobians=True``, ∂fields/∂D, ∂fields/∂ic_param_1 and
    ∂fields/∂ic_param_2 are produced via three forward-mode ``jax.jvp`` passes
    (the first one yields ``fields`` for free).
    """
    save_idx = jnp.linspace(0, n_steps, n_time_samples).astype(jnp.int32)
    T = save_idx.astype(jnp.float32) * dt

    # Forward solve as a function of (D, ic_param_1, ic_param_2) so jvp can
    # thread tangents through both the IC sampler and the time-stepping.
    def forward(D_, p1_, p2_):
        u0 = generate_gaussian_ic_JAX(p1_, p2_, n_grid_points, domain_length)
        r = D_ * dt / dx**2
        # Per-step update: (new_carry, output_to_stack).
        def step(u, _):
            lap = jnp.roll(u, -1) - 2.0 * u + jnp.roll(u, 1)
            return u + r * lap, u
        # lax.scan = compiled for-loop with a carry; trace size stays O(1) in n_steps.
        _, traj = jax.lax.scan(step, u0, None, length=n_steps + 1)
        return traj[save_idx]

    if compute_jacobians:
        # 3 jvps with one-hot tangents → one full per-grid-point sensitivity each.
        # The first call already returns fields, so total cost = 3 forward solves.
        primals = (D, ic_param_1, ic_param_2)
        fields, d_D    = jax.jvp(forward, primals, (1.0, 0.0, 0.0))
        _,      d_p_ic_1 = jax.jvp(forward, primals, (0.0, 1.0, 0.0))
        _,      d_p_ic_2 = jax.jvp(forward, primals, (0.0, 0.0, 1.0))
        return fields, d_D, d_p_ic_1, d_p_ic_2, T

    return forward(D, ic_param_1, ic_param_2), None, None, None, T


def _solve_one_task(args):
    """Run a single 1D diffusion solve.

    Returns ``(params_tuple, fields_dict, times, jacobians_or_None, err)``
    on success, or ``(params_tuple, None, None, None, err_repr)`` on failure.
    ``fields_dict`` maps field names to a single trajectory array. When
    ``compute_jacobians`` is set, ``jacobians`` mirrors that structure
    with ∂field/∂D arrays; otherwise it is ``None``.
    """
    (dt, dx, D, ic_param_1, ic_param_2, domain_length, n_grid_points,
     n_time_samples, max_retries, seed, compute_jacobians) = args
    rng = np.random.default_rng(seed)             # numpy generator for the non-JAX path
    key = jax.random.PRNGKey(seed)                # JAX key for the differentiable path
    last_err = None
    r = D * dt/dx**2
    if r > 0.5:
        raise TypeError(f'r (the Fourier number) is larger than 0.5: r = {r}, solving PDE is not stable.')
    t_end = 2.0
    n_steps = int(round(t_end / dt))
    for _ in range(max_retries):
        # Split per retry so a failed attempt doesn't repeat the same IC.
        key, sub = jax.random.split(key)
        try:
            if compute_jacobians:
                fields_arr, d_D, d_p_ic_1, d_p_ic_2, T = solve_with_FTCS_jax(
                    float(D), float(ic_param_1), float(ic_param_2), sub,
                    float(dt), float(dx), float(domain_length),
                    n_steps, n_time_samples, n_grid_points,
                    compute_jacobians=True)
                jfields_arr = np.concatenate(
                    (np.asarray(d_D)[None, ...],
                     np.asarray(d_p_ic_1)[None, ...],
                     np.asarray(d_p_ic_2)[None, ...]),
                    axis=0)
                
                fields = {'solution': np.asarray(fields_arr, dtype=np.float32)}
                jacobians = {'solution': np.asarray(jfields_arr, dtype=np.float32)}
                T = np.asarray(T, dtype=np.float32)
            else:
                fields_arr, T = solve_with_FTCS(ic_param_1, ic_param_2, n_grid_points, domain_length, rng, dt, r, n_time_samples, t_end=t_end)
                fields = {'solution': fields_arr}
                jacobians = None
            return (D, ic_param_1, ic_param_2), fields, T, jacobians, None
        except Exception as e:
            last_err = repr(e)
    return (D, ic_param_1, ic_param_2), None, None, None, last_err


class Diffusion_1D_Dataset(Generate_Dataset):

    dataset_name = 'diffusion_1D'
    _solve_one_task = staticmethod(_solve_one_task)

    def __init__(self, config_dataset: dict, config_dataset_general: dict):
        super().__init__(config_dataset, config_dataset_general)
        self.n_grid_points = config_dataset.get('n_grid_points', 64)
        self.domain_length = config_dataset.get('domain_length', 2 * pi)
        self.max_retries = config_dataset.get('max_retries', 5)
        self.dt = config_dataset.get('dt', 0.001)
        self.n_time_samples = config_dataset.get('n_time_samples', 41)
        self.dx = self.domain_length/self.n_grid_points

    def _build_task_args(self, parameters, seed: int):
        D, ic_param_1, ic_param_2 = parameters[0], parameters[1], parameters[2]
        return (self.dt, self.dx, D, ic_param_1, ic_param_2,
                self.domain_length, self.n_grid_points, self.n_time_samples,
                self.max_retries, seed, self.compute_jacobians)
