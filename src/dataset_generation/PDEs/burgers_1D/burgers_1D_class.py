import os
import time
from functools import partial
from math import pi
import exponax as ex

import numpy as np
import jax
import jax.numpy as jnp

from src.dataset_generation.base_dataset import Generate_Dataset
from src.dataset_generation.PDEs.common_functions import generate_gaussian_ic, generate_random_ic, generate_random_ic_JAX, generate_gaussian_ic_JAX

@partial(jax.jit, static_argnames=("num_spatial_dims", "domain_extent",
                                   "num_points", "dt", "maximum_time_step",
                                   "n_time_samples", "compute_jacobians"))
def solve_burgers_with_Fourier_spectral_ETDRK(num_spatial_dims: int,
    domain_extent: float,
    num_points: int,
    dt: float,
    p: float,
    nu: float = 0.1,
    convection_scale: float = 1.0,
    single_channel: bool = False,
    conservative: bool = False,
    order=2,
    dealiasing_fraction: float = 2 / 3,
    num_circle_points: int = 16,
    circle_radius: float = 1.0, maximum_time_step: float = 1.0,
    n_time_samples: int = 41, compute_jacobians: bool = False):

    n_steps = int(maximum_time_step / dt)
    save_idx = jnp.linspace(0, n_steps, n_time_samples).astype(jnp.int32)
    T = save_idx.astype(jnp.float32) * dt

    def forward(nu, p):
        burgers_stepper = ex.stepper.Burgers(
            num_spatial_dims=num_spatial_dims,
            domain_extent=domain_extent,
            num_points=num_points,
            dt=dt,
            diffusivity=nu,
            convection_scale=convection_scale,
            single_channel=single_channel,
            conservative=conservative,
            order=order,
            dealiasing_fraction=dealiasing_fraction,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
        )
        x = jnp.linspace(0.0, domain_extent, num_points, endpoint=False)
        u_0 = -jnp.tanh(p * jnp.sin(2.0 * jnp.pi * x / domain_extent))[None, ...]
        trajectory = ex.rollout(burgers_stepper, n_steps, include_init=True)(u_0)
        return jnp.squeeze(trajectory, axis=1)[save_idx]

    if compute_jacobians:
        primals = (nu, p)
        fields, d_nu = jax.jvp(forward, primals, (1.0, 0.0))
        _,      d_p  = jax.jvp(forward, primals, (0.0, 1.0))
        return fields, d_nu, d_p, T

    return forward(nu, p), None, None, T


def _solve_one_task(args):
    """Run a single 1D diffusion solve.

    Returns ``(params_tuple, fields_dict, times, jacobians_or_None, err)``
    on success, or ``(params_tuple, None, None, None, err_repr)`` on failure.
    ``fields_dict`` maps field names to a single trajectory array. When
    ``compute_jacobians`` is set, ``jacobians`` mirrors that structure
    with ∂field/∂D arrays; otherwise it is ``None``.
    """
    (max_retries, dt, num_spatial_dims, domain_extent, num_points,
                nu, p, compute_jacobians, maximum_time_step,
                n_time_samples, benchmark_jacobian_overhead) = args
    last_err = None
    pid = os.getpid()

    def _run(jac_on):
        t0 = time.perf_counter()
        f_arr, d_nu, d_p, T_arr = solve_burgers_with_Fourier_spectral_ETDRK(
            num_spatial_dims, domain_extent, num_points, dt, p, nu,
            maximum_time_step=maximum_time_step,
            n_time_samples=n_time_samples,
            compute_jacobians=jac_on)
        f_arr.block_until_ready()
        if jac_on:
            d_nu.block_until_ready()
            d_p.block_until_ready()
        return f_arr, d_nu, d_p, T_arr, time.perf_counter() - t0

    for _ in range(max_retries):
        try:
            if benchmark_jacobian_overhead:
                f_off, _, _, T_off, w_off = _run(False)
                f_on,  d_nu, d_p, T_on, w_on  = _run(True)
                ratio = w_on / w_off if w_off > 0 else float('nan')
                print(f"[pid {pid}] bench nu={nu:.4g} p={p:.4g} "
                      f"jac=OFF wall={w_off:.3f}s | jac=ON wall={w_on:.3f}s | ratio={ratio:.2f}",
                      flush=True)
                if compute_jacobians:
                    fields_arr, T = f_on, T_on
                    jfields_arr = np.concatenate(
                        (np.asarray(d_nu)[None, ...],
                         np.asarray(d_p)[None, ...]),
                        axis=0)
                    fields = {'solution': np.asarray(fields_arr, dtype=np.float32)}
                    jacobians = {'solution': np.asarray(jfields_arr, dtype=np.float32)}
                else:
                    fields_arr, T = f_off, T_off
                    fields = {'solution': np.asarray(fields_arr, dtype=np.float32)}
                    jacobians = None
                T = np.asarray(T, dtype=np.float32)
            elif compute_jacobians:
                fields_arr, d_nu, d_p, T, wall = _run(True)
                print(f"[pid {pid}] solve jac=ON  nu={nu:.4g} p={p:.4g} wall={wall:.3f}s", flush=True)
                jfields_arr = np.concatenate(
                    (np.asarray(d_nu)[None, ...],
                     np.asarray(d_p)[None, ...]),
                    axis=0)
                fields = {'solution': np.asarray(fields_arr, dtype=np.float32)}
                jacobians = {'solution': np.asarray(jfields_arr, dtype=np.float32)}
                T = np.asarray(T, dtype=np.float32)
            else:
                fields_arr, _, _, T, wall = _run(False)
                print(f"[pid {pid}] solve jac=OFF nu={nu:.4g} p={p:.4g} wall={wall:.3f}s", flush=True)
                fields = {'solution': np.asarray(fields_arr, dtype=np.float32)}
                jacobians = None
                T = np.asarray(T, dtype=np.float32)
            return (nu, p), fields, T, jacobians, None
        except Exception as e:
            last_err = repr(e)
    return (nu, p), None, None, None, last_err


class Burger_1D_Dataset(Generate_Dataset):

    dataset_name = 'burgers_1D'
    _solve_one_task = staticmethod(_solve_one_task)

    def __init__(self, config_dataset: dict, config_dataset_general: dict):
        super().__init__(config_dataset, config_dataset_general)
        self.max_retries = config_dataset.get('max_retries', 5)
        self.dt = config_dataset.get('dt', 0.1)
        self.num_spatial_dims = config_dataset.get('num_spatial_dims', 1)
        self.domain_extent = config_dataset.get('domain_extent', 1)
        self.num_points = config_dataset.get('num_points', 256)
        self.maximum_time_step = config_dataset.get('maximum_time_step', 1.0)
        self.n_time_samples = config_dataset.get('n_time_samples', 41)
        # self.compute_jacobians is defined in config_dataset_general
        self.benchmark_jacobian_overhead = config_dataset.get(
            'benchmark_jacobian_overhead', False)

    def _build_task_args(self, parameters, seed: int):
        nu, p = parameters[0], parameters[1]
        return (self.max_retries, self.dt, self.num_spatial_dims, self.domain_extent, self.num_points,
                nu, p, self.compute_jacobians, self.maximum_time_step,
                self.n_time_samples, self.benchmark_jacobian_overhead)
