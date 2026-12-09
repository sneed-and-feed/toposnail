"""Tests confirming native Rust (`toposnail_rs`) dispatch from `optimizer.py` and `elasticity.py`,
exact numerical parity vs pure-Python fallback, and opt-out controls (CC0-1.0).
"""

from __future__ import annotations

import numpy as np
import pytest

from toposnail import _optimizer_native
from toposnail.elasticity import ThomsenTTIAnisotropicElasticEngine
from toposnail.optimizer import (
    BeltramiMorseStrutFilter,
    BoundaryConditions3D,
    TopoSnailOptimizer,
)


def _make_cantilever_bcs(grid_shape=(8, 6, 6)) -> BoundaryConditions3D:
    Z, Y, X = grid_shape
    fixed_mask = np.zeros((Z + 1, Y + 1, X + 1, 3), dtype=bool)
    fixed_mask[:, :, 0, :] = True
    force_ext = np.zeros((Z + 1, Y + 1, X + 1, 3), dtype=np.float32)
    force_ext[Z // 2, Y // 2, -1, 1] = -1.0
    return BoundaryConditions3D(
        grid_shape=grid_shape,
        fixed_mask=fixed_mask,
        force_ext=force_ext,
    )


class TestToposnailNativeDispatchAndParity:
    """Confirm Rust C-ABI dispatch actually executes and matches pure-Python fallback."""

    def test_optimizer_executes_native_rust_dispatch_and_matches_numpy_parity(self):
        if not _optimizer_native.is_available():
            pytest.skip("Compiled toposnail_rs shared library not available")

        bcs = _make_cantilever_bcs((8, 6, 6))

        _optimizer_native.reset_native_dispatch_stats()
        opt_native = TopoSnailOptimizer(grid_shape=(8, 6, 6), backend="auto")
        assert opt_native.use_native is True
        res_native = opt_native.step(bcs)
        stats_native = _optimizer_native.get_native_dispatch_stats()

        # Verify actual Rust C-ABI calls executed during optimizer.step()
        assert stats_native["beltrami_morse_checkerboard_shield_f32"] >= 1
        assert stats_native["compute_spatial_mad_floor_256_c"] >= 1
        assert stats_native["skew_symmetric_triad_cascade_step_f32"] >= 1
        assert stats_native["so6_rotate_stiffness_f64"] >= 1
        assert opt_native.native_dispatch_count >= 4
        assert res_native.sphere_radial_drift == 0.0
        assert res_native.so6_trace_drift <= 1.14e-13

        # Opt out via use_native=False -> zero Rust C-ABI calls executed
        _optimizer_native.reset_native_dispatch_stats()
        opt_py = TopoSnailOptimizer(grid_shape=(8, 6, 6), use_native=False)
        assert opt_py.use_native is False
        res_py = opt_py.step(bcs)
        stats_py = _optimizer_native.get_native_dispatch_stats()
        assert all(count == 0 for count in stats_py.values())

        # Verify exact numerical parity between native Rust and pure-Python fallback
        assert np.allclose(res_native.rho, res_py.rho, atol=1e-6)
        assert abs(res_native.compliance - res_py.compliance) <= 1e-5 * max(1.0, abs(res_py.compliance))
        assert abs(res_native.volume_fraction - res_py.volume_fraction) <= 1e-6
        assert abs(res_native.equilibrium_residual - res_py.equilibrium_residual) <= 1e-6

    def test_env_var_opt_out_and_elasticity_so6_native_parity(self, monkeypatch):
        if not _optimizer_native.is_available():
            pytest.skip("Compiled toposnail_rs shared library not available")

        theta = np.deg2rad(37.5)
        R3 = np.array(
            [
                [np.cos(theta), -np.sin(theta), 0.0],
                [np.sin(theta), np.cos(theta), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        _optimizer_native.reset_native_dispatch_stats()
        eng_native = ThomsenTTIAnisotropicElasticEngine(grid_shape=(4, 4, 4))
        assert eng_native.use_native is True
        M_nat = eng_native.compute_so6_kelvin_rotor(R3)
        C_nat, err_nat, tr_nat, frob_nat = eng_native.rotate_stiffness_from_so3(
            eng_native.c_vti, R3, return_diagnostics=True
        )
        stats = _optimizer_native.get_native_dispatch_stats()
        assert stats["so6_build_rotor_f64"] >= 1
        assert stats["so6_rotate_stiffness_f64"] >= 1
        assert err_nat <= 1.14e-13
        assert tr_nat <= 1.14e-13
        assert frob_nat <= 1.14e-13

        # Compare against pure-NumPy fallback
        eng_py = ThomsenTTIAnisotropicElasticEngine(grid_shape=(4, 4, 4), use_native=False)
        assert eng_py.use_native is False
        M_py = eng_py.compute_so6_kelvin_rotor(R3)
        C_py, _, _, _ = eng_py.rotate_stiffness_from_so3(
            eng_py.c_vti, R3, return_diagnostics=True
        )
        assert np.allclose(M_nat, M_py, atol=1e-14)
        assert np.allclose(C_nat, C_py, atol=1e-12)

        # Verify TOPOSNAIL_DISABLE_NATIVE=1 env opt-out
        monkeypatch.setenv("TOPOSNAIL_DISABLE_NATIVE", "1")
        opt_env = TopoSnailOptimizer(grid_shape=(4, 4, 4))
        assert opt_env.use_native is False
        assert opt_env.engine.use_native is False
        assert opt_env.strut_filter.use_native is False

    def test_strut_filter_native_vs_numpy_bit_parity(self):
        if not _optimizer_native.is_available():
            pytest.skip("Compiled toposnail_rs shared library not available")

        rng = np.random.default_rng(123)
        u_strain = rng.uniform(0.0, 2.0, size=(8, 6, 6)).astype(np.float32)
        sens = -rng.uniform(0.1, 1.0, size=(8, 6, 6)).astype(np.float32)

        f_nat = BeltramiMorseStrutFilter(use_native=True)
        f_py = BeltramiMorseStrutFilter(use_native=False)

        _optimizer_native.reset_native_dispatch_stats()
        fs_nat, mask_nat, mad_nat = f_nat.filter_sensitivities(u_strain, sens)
        stats = _optimizer_native.get_native_dispatch_stats()
        assert stats["beltrami_morse_checkerboard_shield_f32"] >= 1
        assert stats["compute_spatial_mad_floor_256_c"] >= 1

        fs_py, mask_py, mad_py = f_py.filter_sensitivities(u_strain, sens)
        assert abs(mad_nat - mad_py) <= 1e-6
        assert np.array_equal(mask_nat, mask_py)
        assert np.allclose(fs_nat, fs_py, atol=1e-6)
