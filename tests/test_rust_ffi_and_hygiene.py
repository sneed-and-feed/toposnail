"""Native Rust FFI ABI parity, 64B alignment, soundness regression, and repository hygiene tests."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path

import numpy as np
import pytest

from toposnail._optimizer_native import (
    ARENA_ALIGNMENT_BYTES,
    ARENA_SIZE_BYTES,
    CASCADE_DIM,
    CTopoStateArena,
    NativeTopoOptimizerArenaWrapper,
    allocate_aligned_arena,
    get_loaded_library_path,
    is_available,
    native_beltrami_morse_shield,
    native_so6_rotate_stiffness,
    native_triad_cascade_step,
    verify_native_parity,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_native_library_loaded_and_abi_size_matches() -> None:
    assert is_available(), "Compiled toposnail_rs native library must be loaded"
    assert get_loaded_library_path() is not None
    assert ctypes.sizeof(CTopoStateArena) == ARENA_SIZE_BYTES == 1_472_448


def test_allocate_aligned_arena_64b_and_instance_isolation() -> None:
    buf1, arena1 = allocate_aligned_arena()
    buf2, arena2 = allocate_aligned_arena()
    assert len(buf1) >= ARENA_SIZE_BYTES
    assert len(buf2) >= ARENA_SIZE_BYTES
    assert ctypes.addressof(arena1) % ARENA_ALIGNMENT_BYTES == 0
    assert ctypes.addressof(arena2) % ARENA_ALIGNMENT_BYTES == 0
    assert ctypes.addressof(arena1) != ctypes.addressof(arena2)

    w1 = NativeTopoOptimizerArenaWrapper(grid_shape=(8, 8, 8), init_vol=0.25)
    w2 = NativeTopoOptimizerArenaWrapper(grid_shape=(8, 8, 8), init_vol=0.35)
    assert w1._arena_ptr is not None and w1._arena_ptr % 64 == 0
    assert w2._arena_ptr is not None and w2._arena_ptr % 64 == 0
    assert w1._arena_ptr != w2._arena_ptr

    c1 = w1.step_iter(vol_target=0.25, simp_penalty=3.0, filter_radius=1.5, dt=1.0)
    assert np.isfinite(c1) and c1 >= 0.0
    assert w1.telemetry()["iteration"] == 1
    assert w2.telemetry()["iteration"] == 0


def test_native_parity_and_non_null_mask_and_weights_soundness() -> None:
    parity = verify_native_parity()
    assert parity["passed"], f"Native parity failed: {parity}"

    # Regression: non-null masks must remain alive through FFI call (zero dangling pointers)
    u = np.linspace(0.0, 1.0, 8 * 8 * 8, dtype=np.float32).reshape((8, 8, 8))
    ld = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    m_clock = (u > 0.9).astype(np.uint8)
    m_koz = (u < 0.05).astype(np.uint8)
    m_wash = np.zeros_like(m_clock)
    sal, mad_val, cb = native_beltrami_morse_shield(u, ld, m_clock, m_koz, m_wash)
    assert sal.shape == u.shape and cb.shape == u.shape
    assert np.isfinite(mad_val)
    assert np.all(sal[m_clock != 0] == 0.0)
    assert np.all(sal[m_koz != 0] == 0.0)

    # Regression: non-null 512-float recurrent weights in triad cascade
    w_rec = np.zeros((CASCADE_DIM, CASCADE_DIM, CASCADE_DIM), dtype=np.float32)
    w_rec[0, 1, 2] = 0.25
    w_rec[0, 2, 1] = -0.25
    v_out, drift = native_triad_cascade_step(w_rec=w_rec, k_steps=16, gamma=0.05)
    assert v_out.shape == (CASCADE_DIM,)
    assert np.all(np.isfinite(v_out))
    assert drift == 0.0


def test_ffi_rejects_nan_and_invalid_shapes() -> None:
    with pytest.raises(ValueError):
        NativeTopoOptimizerArenaWrapper(grid_shape=(64, 64, 64), init_vol=0.25)
    with pytest.raises(ValueError):
        NativeTopoOptimizerArenaWrapper(grid_shape=(8, 8, 8), init_vol=float("nan"))
    with pytest.raises(ValueError):
        native_so6_rotate_stiffness(np.full((3, 3), np.nan))
    with pytest.raises(ValueError):
        native_so6_rotate_stiffness(np.eye(4))
    with pytest.raises(ValueError):
        native_triad_cascade_step(w_rec=np.zeros(64, dtype=np.float32))


def test_c_header_and_results_hygiene() -> None:
    header_path = REPO_ROOT / "rust" / "toposnail_rs" / "include" / "toposnail.h"
    assert header_path.is_file(), "ANSI C header rust/toposnail_rs/include/toposnail.h missing"
    header_text = header_path.read_text(encoding="utf-8")
    assert "TOPOSNAIL_ARENA_SIZE_BYTES 1472448" in header_text
    assert "TOPOSNAIL_STATIC_ASSERT(sizeof(TopoStateArena) == TOPOSNAIL_ARENA_SIZE_BYTES" in header_text

    bcm_path = REPO_ROOT / "results" / "bcm2712_cache_receipts.json"
    bcm_data = json.loads(bcm_path.read_text(encoding="utf-8"))
    audit = bcm_data["arenas"]["toposnail"]["allocator_static_audit"]
    assert audit["status"] == "ZERO_DYNAMIC_ALLOCATIONS_VERIFIED"
    assert audit["compiled_arena_size_bytes"] == 1_472_448
    assert len(audit["stepping_symbols_verified"]) == 13

    forbidden_host_win = "c:" + "\\users\\"
    forbidden_host_posix = "c:" + "/users/"
    forbidden_legacy_tag = "st" + "ealth"
    for json_file in (REPO_ROOT / "results").glob("*.json"):
        raw = json_file.read_text(encoding="utf-8")
        assert forbidden_host_win not in raw.lower(), f"Host path leak in {json_file.name}"
        assert forbidden_host_posix not in raw.lower(), f"Host path leak in {json_file.name}"
        assert forbidden_legacy_tag not in raw.lower(), f"Forbidden legacy token in {json_file.name}"
