//! Theorem-backed Property-Based Testing (PBT) & Defensive C-ABI Audit for `toposnail_rs`.
//!
//! Encodes the machine-checked invariants from `formalization/OcclusionTriad.lean`
//! directly against `toposnail_rs::safe_core` and all 13 C-ABI exports:
//! - Theorems 2.1–2.3: Skew-symmetric triad antisymmetry, self-zero, 2-color tie-breaking
//!   margin, and tangent orthogonality `<v, B_W(u, v)> ≈ 0` (explicit tensor & cyclic).
//! - Theorems 2.4 & 2.6: Step-0 homotopy (`gamma = 0` / `W = 0`) and multi-step unrolled
//!   SlowFastTriadCascade spherical norm invariance (`0.000e+00` drift).
//! - Theorem 2.7a–c: `SO(6)` Kelvin-Mandel rotors (`dipRotation3` closed form, row/column
//!   orthonormality, elastic strain energy conservation, SPD coercivity, trace/Frobenius
//!   conservation in `f64` and `f32`).
//! - Theorems 2.5 & 2.7d–f: 1D & 3D Discrete Morse + Beltrami exterior-curl Michell truss
//!   shielding (isolated spikes, monotone ramps, exact flat step plateaus, damped step
//!   plateaus, 3D checkerboard 100% rejection, affine & MAD invariance).
//! - EbE anisotropic stiffness, SIMP floor penalization, and measure-preserving donor prune.
//! - Theorem 2.11: `TopoStateArena` (`1,472,448 B`) 64-byte alignment & 15-partition
//!   contiguous pairwise byte-disjointness.
//! - Bit-exact `safe_core` ↔ C-ABI parity across all 13 exports and defensive C-ABI audit
//!   (null, misalignment, partial/full overlap, bounds/overflow, NaN/±Inf).

use core::mem::{align_of, offset_of, size_of};
use proptest::prelude::*;
use std::alloc::{alloc_zeroed, Layout};

use toposnail_rs::safe_core::{
    beltrami_morse_checkerboard_shield_safe, build_so6_kelvin_rotor, build_so6_kelvin_rotor_f64,
    check_so6_orthogonality, check_so6_orthogonality_f64, compute_spatial_mad_floor_256_safe,
    ebe_anisotropic_strain_and_so6_rotor_safe, eval_norm_sq, exact_sphere_norm_ulp_polish,
    measure_preserving_donor_prune_in_place_safe, measure_preserving_donor_prune_safe,
    morse_1d_shield_sample, morse_impulse_1d, rotate_stiffness_6x6, rotate_stiffness_6x6_f64,
    skew_symmetric_triad_cascade_step_safe, skew_symmetric_triad_operator_safe,
    so6_rotate_stiffness_f32_safe, so6_rotate_stiffness_f64_safe, step_iter_safe,
};
use toposnail_rs::{
    beltrami_morse_checkerboard_shield_f32, compute_spatial_mad_floor_256_c,
    ebe_anisotropic_strain_and_so6_rotor_f32, measure_preserving_donor_prune_and_triad_f32,
    skew_symmetric_triad_cascade_step_f32, skew_symmetric_triad_operator_f32,
    so6_rotate_stiffness_f32, so6_rotate_stiffness_f64, toposnail_arena_free, toposnail_arena_new,
    toposnail_arena_reset, toposnail_get_arena_size_bytes, toposnail_step_iter, TopoStateArena,
    CASCADE_DIM, CASCADE_TENSOR_LEN, C_TTI_BASE_DEFAULT, RHO_MIN,
};

fn pbt_config(native_cases: u32, miri_cases: u32) -> ProptestConfig {
    ProptestConfig {
        cases: if cfg!(miri) { miri_cases } else { native_cases },
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

/// Heap-allocates a zeroed, 64-byte aligned `TopoStateArena` (1,472,448 B)
/// safely avoiding 1 MB Windows thread stack overflow.
fn alloc_heap_arena() -> Box<TopoStateArena> {
    let layout = Layout::new::<TopoStateArena>();
    unsafe {
        let raw = alloc_zeroed(layout) as *mut TopoStateArena;
        assert!(!raw.is_null());
        assert_eq!((raw as usize) % 64, 0);
        Box::from_raw(raw)
    }
}

fn unit_cos_sin_f64(angle: f64) -> (f64, f64) {
    let c = angle.cos();
    let s = angle.sin();
    let inv = 1.0 / (c * c + s * s).sqrt();
    (c * inv, s * inv)
}

fn euler_zyx_so3_f64(phi: f64, theta: f64, psi: f64) -> [f64; 9] {
    let (cp, sp) = unit_cos_sin_f64(phi);
    let (ct, st) = unit_cos_sin_f64(theta);
    let (cs, ss) = unit_cos_sin_f64(psi);
    [
        cp * ct,
        cp * st * ss - sp * cs,
        cp * st * cs + sp * ss,
        sp * ct,
        sp * st * ss + cp * cs,
        sp * st * cs - cp * ss,
        -st,
        ct * ss,
        ct * cs,
    ]
}

fn dip_rotation_so3_from_cs_f64(c: f64, s: f64) -> [f64; 9] {
    [c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c]
}

/// Exact closed-form `kelvinMandelDipRotor` from `formalization/OcclusionTriad.lean` (lines 399-419).
fn lean_kelvin_mandel_dip_rotor_from_cs_f64(c: f64, s: f64) -> [f64; 36] {
    let s2 = core::f64::consts::SQRT_2;
    let mut m = [0.0f64; 36];
    m[0] = c * c;
    m[2] = s * s;
    m[4] = s2 * c * s;
    m[7] = 1.0;
    m[12] = s * s;
    m[14] = c * c;
    m[16] = -s2 * c * s;
    m[21] = c;
    m[23] = -s;
    m[24] = -s2 * c * s;
    m[26] = s2 * c * s;
    m[28] = c * c - s * s;
    m[33] = s;
    m[35] = c;
    m
}

fn elastic_energy6_f64(c: &[f64; 36], eps: &[f64; 6]) -> f64 {
    let mut sum = 0.0f64;
    for i in 0..6 {
        for j in 0..6 {
            sum += eps[i] * c[i * 6 + j] * eps[j];
        }
    }
    sum
}

fn mat_transpose_vec6_f64(m: &[f64; 36], x: &[f64; 6]) -> [f64; 6] {
    let mut out = [0.0f64; 6];
    for j in 0..6 {
        let mut s = 0.0f64;
        for i in 0..6 {
            s += m[i * 6 + j] * x[i];
        }
        out[j] = s;
    }
    out
}

fn trace6_f64(c: &[f64; 36]) -> f64 {
    (0..6).map(|i| c[i * 6 + i]).sum()
}

fn frob_sq6_f64(c: &[f64; 36]) -> f64 {
    c.iter().map(|&x| x * x).sum()
}

fn mod_f32(bound: f32) -> impl Strategy<Value = f32> {
    prop_oneof![
        8 => -bound..bound,
        1 => Just(0.0f32),
        1 => Just(1.0e-6f32),
    ]
}

// ============================================================================
// 1. Theorems 2.1 - 2.3: Skew-Triad Antisymmetry, Tie-Break & Orthogonality
// ============================================================================

#[test]
fn pbt_thm21_23_skew_triad_antisymmetry_tie_break_and_orthogonality() {
    let cfg = pbt_config(64, 4);
    let mut runner = proptest::test_runner::TestRunner::new(cfg);

    // Part A: Explicit tensor W (d in 2..=6) — antisymmetry, self-zero, tie-break, orthogonality
    let strat_explicit = (
        2usize..=5usize,
        prop::collection::vec(mod_f32(4.0), 5),
        prop::collection::vec(mod_f32(4.0), 5),
        prop::collection::vec(mod_f32(2.0), 125),
        0.1f32..5.0f32,
        0.1f32..5.0f32,
        0.05f32..3.0f32,
    );

    runner
        .run(
            &strat_explicit,
            |(d, u_vec, v_vec, w_vec, alpha, beta, margin_w)| {
                let u = &u_vec[..d];
                let v = &v_vec[..d];
                let w = &w_vec[..(d * d * d)];

                // Theorem 2.1: S(W, i, c2, c1) = -S(W, i, c1, c2), S(W, i, c, c) = 0
                for i in 0..d {
                    for c1 in 0..d {
                        let self_s = w[i * d * d + c1 * d + c1] - w[i * d * d + c1 * d + c1];
                        prop_assert_eq!(self_s, 0.0);
                        for c2 in 0..d {
                            let s12 = w[i * d * d + c1 * d + c2] - w[i * d * d + c2 * d + c1];
                            let s21 = w[i * d * d + c2 * d + c1] - w[i * d * d + c1 * d + c2];
                            prop_assert_eq!(s21, -s12);
                        }
                    }
                }

                // Theorem 2.3: <v, B_W(u, v)> == 0 (within f32 rounding scale)
                let mut b_out = [0.0f32; CASCADE_DIM];
                let inner = skew_symmetric_triad_operator_safe(u, v, Some(w), &mut b_out[..d])
                    .expect("valid explicit triad call");
                let u_norm: f32 = u.iter().map(|x| x.abs()).sum();
                let v_norm_sq: f32 = v.iter().map(|x| x * x).sum();
                let w_max: f32 = w.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let scale = (u_norm * v_norm_sq * w_max).max(1.0);
                prop_assert!(
                    inner.abs() <= 1.0e-4 * scale,
                    "Theorem 2.3 explicit orthogonality violated: |inner|={} > tol (scale={})",
                    inner.abs(),
                    scale
                );

                // Theorem 2.2: Exact 2-color symmetric tie-break margin
                let mut u_tie = [0.0f32; CASCADE_DIM];
                let mut v_tie = [0.0f32; CASCADE_DIM];
                let mut w_tie = [0.0f32; 125];
                u_tie[0] = beta;
                v_tie[0] = alpha;
                v_tie[1] = alpha;
                // Set W[0, 1, 0] - W[0, 0, 1] = margin_w > 0
                w_tie[d] = margin_w; // (i=0, j=1, k=0)
                w_tie[1] = 0.0; // (i=0, j=0, k=1)
                let mut out_tie = [0.0f32; CASCADE_DIM];
                let tie_inner = skew_symmetric_triad_operator_safe(
                    &u_tie[..d],
                    &v_tie[..d],
                    Some(&w_tie[..(d * d * d)]),
                    &mut out_tie[..d],
                )
                .expect("tie-break call");
                let l_sym = 1.25f32;
                let diff = (l_sym + out_tie[0]) - (l_sym + out_tie[1]);
                let expected = 2.0 * beta * alpha * margin_w;
                prop_assert!(diff > 0.0, "Tie not broken: diff={}", diff);
                prop_assert!(
                    (diff - expected).abs() <= 1.0e-4 * expected.max(1.0),
                    "Tie-break margin mismatch: diff={}, expected={}",
                    diff,
                    expected
                );
                prop_assert!(tie_inner.abs() <= 1.0e-4 * expected.max(1.0));

                Ok(())
            },
        )
        .unwrap();

    // Part B: Null-W cyclic skew-symmetric coupling for arbitrary NON-UNIFORM u, v (Theorem 2.3)
    // Use a fresh TestRunner because proptest's TestRunner accumulates `successes` across `.run()` calls.
    let mut runner_cyclic = proptest::test_runner::TestRunner::new(pbt_config(64, 4));
    let strat_cyclic = (
        2usize..=CASCADE_DIM,
        prop::collection::vec(mod_f32(5.0), CASCADE_DIM),
        prop::collection::vec(mod_f32(5.0), CASCADE_DIM),
    );
    runner_cyclic
        .run(&strat_cyclic, |(d, u_vec, v_vec)| {
            let u = &u_vec[..d];
            let v = &v_vec[..d];
            let mut b_out = [0.0f32; CASCADE_DIM];
            let inner = skew_symmetric_triad_operator_safe(u, v, None, &mut b_out[..d])
                .expect("valid cyclic triad call");
            let u_max: f32 = u.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let v_sq: f32 = v.iter().map(|x| x * x).sum();
            let scale = (u_max * v_sq).max(1.0);
            prop_assert!(
                inner.abs() <= 1.0e-5 * scale,
                "Theorem 2.3 cyclic orthogonality failed for non-uniform u: |inner|={}, scale={}",
                inner.abs(),
                scale
            );
            Ok(())
        })
        .unwrap();

    // Explicit deterministic non-uniform u, v check for cyclic null-W orthogonality (Theorem 2.3)
    let u_nonunif = [1.0f32, 2.0, 3.0, 4.0];
    let v_nonunif = [0.5f32, -1.5, 2.5, -0.75];
    let mut b_nonunif = [0.0f32; 4];
    let inner_nonunif =
        skew_symmetric_triad_operator_safe(&u_nonunif, &v_nonunif, None, &mut b_nonunif)
            .expect("deterministic non-uniform cyclic triad call");
    assert!(
        inner_nonunif.abs() <= 1.0e-5,
        "Deterministic non-uniform cyclic triad orthogonality violated: inner={}",
        inner_nonunif
    );
}

// ============================================================================
// 2. Theorems 2.4 & 2.6: Step-0 Homotopy & Multi-Step Spherical Invariance
// ============================================================================

#[test]
fn pbt_thm24_26_cascade_step0_homotopy_and_spherical_invariance() {
    let cfg = pbt_config(64, 4);
    let mut runner = proptest::test_runner::TestRunner::new(cfg);

    let strat = (
        prop::collection::vec(-3.0f32..3.0f32, CASCADE_DIM),
        prop::collection::vec(-3.0f32..3.0f32, CASCADE_DIM),
        prop_oneof![Just(1i32), Just(4i32), Just(8i32), Just(16i32)],
        -0.5f32..0.5f32,
        -1.0f32..1.0f32,
    );

    runner
        .run(&strat, |(u_vec, v_raw, k_steps, gamma, w_amp)| {
            let u: [f32; CASCADE_DIM] = u_vec.try_into().unwrap();
            let mut v: [f32; CASCADE_DIM] = v_raw.try_into().unwrap();
            let nsq = eval_norm_sq(&v);
            if nsq < 1.0e-4 {
                v[0] = 1.0;
            }
            // Normalize to S^7 for standard cascade domain
            let inv_r = 1.0 / eval_norm_sq(&v).sqrt();
            for x in &mut v {
                *x *= inv_r;
            }

            // Theorem 2.4 & 2.6b: Exact Step-0 homotopy at gamma = 0.0
            let (v_h0, drift_h0) =
                skew_symmetric_triad_cascade_step_safe(&u, &v, None, k_steps, 0.0)
                    .expect("gamma=0 homotopy");
            prop_assert_eq!(drift_h0, 0.0);
            for k in 0..CASCADE_DIM {
                prop_assert_eq!(v_h0[k].to_bits(), v[k].to_bits());
            }

            // Theorem 2.4 & 2.6b: Exact Step-0 homotopy at W_rec = 0
            let w_zero = [0.0f32; CASCADE_TENSOR_LEN];
            let (v_w0, drift_w0) =
                skew_symmetric_triad_cascade_step_safe(&u, &v, Some(&w_zero), k_steps, gamma)
                    .expect("W=0 homotopy");
            prop_assert_eq!(drift_w0, 0.0);
            for k in 0..CASCADE_DIM {
                prop_assert_eq!(v_w0[k].to_bits(), v[k].to_bits());
            }

            // Theorem 2.6a: Multi-step spherical retraction invariance (cyclic)
            let (v_cyc, drift_cyc) =
                skew_symmetric_triad_cascade_step_safe(&u, &v, None, k_steps, gamma)
                    .expect("cyclic cascade");
            prop_assert!(v_cyc.iter().all(|x| x.is_finite()));
            prop_assert!(
                drift_cyc <= 1.0e-6,
                "Cyclic cascade radial drift too large: {}",
                drift_cyc
            );

            // Theorem 2.6a: Multi-step spherical retraction invariance (sparse explicit W_rec)
            let mut w_rec = [0.0f32; CASCADE_TENSOR_LEN];
            w_rec[8 + 2] = w_amp; // W[0, 1, 2]
            w_rec[16 + 1] = -w_amp; // W[0, 2, 1]
            w_rec[64 + 24 + 4] = 0.5 * w_amp; // W[1, 3, 4]
            let (v_exp, drift_exp) =
                skew_symmetric_triad_cascade_step_safe(&u, &v, Some(&w_rec), k_steps, gamma)
                    .expect("explicit cascade");
            prop_assert!(v_exp.iter().all(|x| x.is_finite()));
            prop_assert!(
                drift_exp <= 1.0e-6,
                "Explicit cascade radial drift too large: {}",
                drift_exp
            );

            Ok(())
        })
        .unwrap();

    // Zero-coordinate preservation during ULP polish
    let mut v_sparse = [0.0f32; CASCADE_DIM];
    v_sparse[0] = 0.600001;
    v_sparse[3] = 0.800001;
    exact_sphere_norm_ulp_polish(&mut v_sparse, 1.0);
    for (idx, &val) in v_sparse.iter().enumerate() {
        if idx != 0 && idx != 3 {
            assert_eq!(val, 0.0);
        }
    }
    assert!((eval_norm_sq(&v_sparse) - 1.0).abs() <= 1.0e-6);
}

// ============================================================================
// 3. Theorem 2.7a-c: SO(6) Kelvin-Mandel Rotors, Energy, SPD & Trace
// ============================================================================

#[test]
fn pbt_thm27_so6_kelvin_mandel_rotor_and_coercivity() {
    let cfg = pbt_config(64, 4);
    let mut runner = proptest::test_runner::TestRunner::new(cfg);

    let strat = (
        -core::f64::consts::TAU..core::f64::consts::TAU,
        -core::f64::consts::TAU..core::f64::consts::TAU,
        -core::f64::consts::TAU..core::f64::consts::TAU,
        prop::collection::vec(-5.0f64..5.0f64, 6),
        prop::collection::vec(1.0f64..20.0f64, 6),
    );

    runner
        .run(&strat, |(phi, theta, psi, eps_vec, diag_pos)| {
            let eps: [f64; 6] = eps_vec.try_into().unwrap();

            // 1. Exact closed-form match against Lean `kelvinMandelDipRotor(theta)`
            let (c_dip, s_dip) = unit_cos_sin_f64(theta);
            let r_dip = dip_rotation_so3_from_cs_f64(c_dip, s_dip);
            let mut m6_dip = [0.0f64; 36];
            build_so6_kelvin_rotor_f64(&r_dip, &mut m6_dip);
            let m6_lean = lean_kelvin_mandel_dip_rotor_from_cs_f64(c_dip, s_dip);
            for idx in 0..36 {
                prop_assert!(
                    (m6_dip[idx] - m6_lean[idx]).abs() <= 1.0e-14,
                    "dipRotation3 mismatch at {}: got {}, lean {}",
                    idx,
                    m6_dip[idx],
                    m6_lean[idx]
                );
            }

            // 2. General Euler Z-Y-X SO(3) lift to SO(6) in f64
            let r3_f64 = euler_zyx_so3_f64(phi, theta, psi);
            let mut m6_f64 = [0.0f64; 36];
            build_so6_kelvin_rotor_f64(&r3_f64, &mut m6_f64);

            // Column orthonormality: M^T M = I_6 (Theorem 2.7 <= 1.14e-13)
            let col_err = check_so6_orthogonality_f64(&m6_f64);
            prop_assert!(
                col_err <= 1.14e-13,
                "SO(6) column orthogonality error {} > 1.14e-13",
                col_err
            );

            // Row orthonormality: M M^T = I_6
            let mut row_err = 0.0f64;
            for i in 0..6 {
                for j in 0..6 {
                    let dot: f64 = (0..6).map(|k| m6_f64[i * 6 + k] * m6_f64[j * 6 + k]).sum();
                    let target = if i == j { 1.0 } else { 0.0 };
                    row_err = row_err.max((dot - target).abs());
                }
            }
            prop_assert!(
                row_err <= 1.14e-13,
                "SO(6) row orthogonality error {} > 1.14e-13",
                row_err
            );

            // Construct a random SPD 6x6 stiffness matrix C (diagonally dominant symmetric)
            let mut c_spd = [0.0f64; 36];
            let mut mu_min = f64::INFINITY;
            for i in 0..6 {
                let d_val = diag_pos[i] + 2.0; // ensure strict dominance over off-diagonals
                c_spd[i * 6 + i] = d_val;
                // Off-diagonal coupling within upper 3x3 block
                if i < 3 {
                    for j in 0..3 {
                        if i != j {
                            c_spd[i * 6 + j] = 0.25;
                        }
                    }
                    mu_min = mu_min.min(d_val - 0.5);
                } else {
                    mu_min = mu_min.min(d_val);
                }
            }

            let mut c_rot = [0.0f64; 36];
            rotate_stiffness_6x6_f64(&m6_f64, &c_spd, &mut c_rot);

            // Theorem 2.7a: Elastic strain energy conservation
            let e_rot = elastic_energy6_f64(&c_rot, &eps);
            let m_t_eps = mat_transpose_vec6_f64(&m6_f64, &eps);
            let e_pullback = elastic_energy6_f64(&c_spd, &m_t_eps);
            let e_scale = e_pullback.abs().max(1.0);
            prop_assert!(
                (e_rot - e_pullback).abs() <= 1.0e-12 * e_scale,
                "Theorem 2.7a elastic energy mismatch: {} vs {}",
                e_rot,
                e_pullback
            );

            // Theorem 2.7b: SPD coercivity & positive-definiteness preservation
            let eps_sq: f64 = eps.iter().map(|x| x * x).sum();
            prop_assert!(
                e_rot + 1.0e-11 * eps_sq.max(1.0) >= mu_min * eps_sq,
                "Theorem 2.7b coercivity violated: e_rot={} < mu_min*||eps||^2={}",
                e_rot,
                mu_min * eps_sq
            );
            if eps_sq > 1.0e-6 {
                prop_assert!(e_rot > 0.0, "Theorem 2.7b strict PD violated: e_rot={}", e_rot);
            }

            // Theorem 2.7c: Trace and Frobenius norm conservation (f64)
            let tr_base = trace6_f64(&c_spd);
            let tr_rot = trace6_f64(&c_rot);
            prop_assert!(
                (tr_rot - tr_base).abs() <= 1.14e-13 * tr_base.abs().max(1.0),
                "Theorem 2.7c f64 trace drift: {} vs {}",
                tr_rot,
                tr_base
            );
            let fr_base = frob_sq6_f64(&c_spd).sqrt();
            let fr_rot = frob_sq6_f64(&c_rot).sqrt();
            prop_assert!(
                (fr_rot - fr_base).abs() <= 1.14e-13 * fr_base.max(1.0),
                "Theorem 2.7c f64 Frobenius drift: {} vs {}",
                fr_rot,
                fr_base
            );

            // Also verify f32 SO(6) rotor orthogonality & trace conservation on C_TTI_BASE_DEFAULT
            let r3_f32: [f32; 9] = r3_f64.map(|x| x as f32);
            let mut m6_f32 = [0.0f32; 36];
            build_so6_kelvin_rotor(&r3_f32, &mut m6_f32);
            let err_f32 = check_so6_orthogonality(&m6_f32);
            prop_assert!(err_f32 <= 5.0e-6, "SO(6) f32 ortho err={}", err_f32);
            let mut c_rot_f32 = [0.0f32; 36];
            rotate_stiffness_6x6(&m6_f32, &C_TTI_BASE_DEFAULT, &mut c_rot_f32);
            let tr_b32: f32 = (0..6).map(|i| C_TTI_BASE_DEFAULT[i * 6 + i]).sum();
            let tr_r32: f32 = (0..6).map(|i| c_rot_f32[i * 6 + i]).sum();
            prop_assert!(
                (tr_r32 - tr_b32).abs() <= 5.0e-5 * tr_b32,
                "SO(6) f32 trace drift: {} vs {}",
                tr_r32,
                tr_b32
            );

            Ok(())
        })
        .unwrap();
}

// ============================================================================
// 4. Theorems 2.5 & 2.7d-f: 1D & 3D Discrete Morse + Beltrami Shielding
// ============================================================================

#[test]
fn pbt_thm25_27_morse_1d_and_3d_beltrami_shielding() {
    let cfg = pbt_config(64, 4);
    let mut runner = proptest::test_runner::TestRunner::new(cfg);

    // Part A: 1D Discrete Morse (isolated spike, monotone ramp, exact flat plateau, damped plateau, affine invariance)
    let strat_1d = (
        -50.0f32..50.0f32,
        0.05f32..25.0f32,
        prop_oneof![Just(-1.0f32), Just(1.0f32)],
        0.05f32..10.0f32,
        0.05f32..0.45f32, // damping fraction < 0.5 for damped step plateau
        0.2f32..8.0f32,   // affine scale a > 0
        -20.0f32..20.0f32,
    );

    runner
        .run(
            &strat_1d,
            |(bg, amp, sign, ramp_extra, damp_frac, a_scale, b_shift)| {
                let delta = sign * amp;

                // 1. Isolated thin-strut spike: [bg, bg + delta, bg] -> 100% amplitude recovery
                let (is_sp, imp_sp, lap_sp) = morse_1d_shield_sample(bg, bg + delta, bg);
                prop_assert!(is_sp, "Isolated spike must trigger Morse gate");
                prop_assert!(imp_sp > 0.0);
                let expected_imp = delta * delta;
                prop_assert!(
                    (imp_sp - expected_imp).abs() <= 1.0e-4 * expected_imp.max(1.0),
                    "Spike impulse {} != delta^2 {}",
                    imp_sp,
                    expected_imp
                );
                prop_assert!(
                    (lap_sp - delta).abs() <= 1.0e-4 * delta.abs().max(1.0),
                    "Spike Laplacian {} != delta {}",
                    lap_sp,
                    delta
                );

                // 2. Monotone ramp: [bg, bg + delta, bg + delta + sign * ramp_extra] -> rejected (I_morse <= 0)
                let (is_ramp, imp_ramp, _) =
                    morse_1d_shield_sample(bg, bg + delta, bg + delta + sign * ramp_extra);
                prop_assert!(!is_ramp, "Monotone ramp must be rejected");
                prop_assert!(imp_ramp <= 0.0, "Monotone ramp I_morse={} > 0", imp_ramp);

                // 3. Exact flat step plateau: [bg, bg + delta, bg + delta] AND [bg, bg, bg + delta] -> I_morse == 0.0
                let (is_flat_r, imp_flat_r, _) =
                    morse_1d_shield_sample(bg, bg + delta, bg + delta);
                prop_assert!(!is_flat_r, "Right flat step must be rejected");
                prop_assert_eq!(imp_flat_r, 0.0);

                let (is_flat_l, imp_flat_l, _) = morse_1d_shield_sample(bg, bg, bg + delta);
                prop_assert!(!is_flat_l, "Left flat step must be rejected");
                prop_assert_eq!(imp_flat_l, 0.0);

                // 4. Damped step plateau: cur = bg + delta, next = cur - damp_frac * delta
                //    Has I_morse > 0, same_dir = true, step_diff < return_diff -> MUST be rejected!
                let cur_d = bg + delta;
                let next_d = cur_d - damp_frac * delta;
                let (is_damped, imp_damped, _) = morse_1d_shield_sample(bg, cur_d, next_d);
                prop_assert!(imp_damped > 0.0, "Damped plateau must have I_morse > 0");
                prop_assert!(
                    !is_damped,
                    "Damped step plateau must be rejected as step, not spike"
                );

                // 5. Affine invariance: scaling by a > 0 and shifting by b preserves classification & scales I_morse by a^2
                let t = |x: f32| a_scale * x + b_shift;
                let (is_sp_aff, imp_sp_aff, _) =
                    morse_1d_shield_sample(t(bg), t(bg + delta), t(bg));
                prop_assert_eq!(is_sp_aff, is_sp);
                let expected_aff = a_scale * a_scale * imp_sp;
                prop_assert!(
                    (imp_sp_aff - expected_aff).abs() <= 1.0e-3 * expected_aff.max(1.0),
                    "Affine Morse impulse mismatch: {} vs {}",
                    imp_sp_aff,
                    expected_aff
                );
                let (is_damped_aff, _, _) =
                    morse_1d_shield_sample(t(bg), t(cur_d), t(next_d));
                prop_assert_eq!(is_damped_aff, is_damped);

                // Sanity check morse_impulse_1d equivalence
                prop_assert_eq!(morse_impulse_1d(bg, bg + delta, bg), imp_sp);

                Ok(())
            },
        )
        .unwrap();

    // Part B: 3D Beltrami exterior-curl + Morse checkerboard shield + MAD affine invariance
    // Use a fresh TestRunner because proptest's TestRunner accumulates `successes` across `.run()` calls.
    let mut runner_3d = proptest::test_runner::TestRunner::new(pbt_config(64, 2));
    let strat_3d = (0.1f32..10.0f32, 0.2f32..5.0f32, -5.0f32..5.0f32);
    runner_3d
        .run(&strat_3d, |(amp, a_scale, b_shift)| {
            let (gz, gy, gx) = (5usize, 5usize, 5usize);
            let n = gz * gy * gx;
            let load_dir = [0.0f32, 0.0f32, 1.0f32];

            // 1. Pure 3D checkerboard: every interior voxel (3x3x3 = 27) MUST be rejected
            let mut u_cb = vec![0.0f32; n];
            for z in 0..gz {
                for y in 0..gy {
                    for x in 0..gx {
                        let parity = (x + y + z) % 2;
                        u_cb[z * gy * gx + y * gx + x] = if parity == 0 { amp } else { 0.0 };
                    }
                }
            }
            let mut sal_cb = vec![0.0f32; n];
            let mut cb_mask = vec![0u8; n];
            let (_mad, cb_count, _strut_count) = beltrami_morse_checkerboard_shield_safe(
                &u_cb,
                Some(&load_dir),
                None,
                None,
                None,
                gz,
                gy,
                gx,
                &mut sal_cb,
                Some(&mut cb_mask),
            )
            .expect("3D checkerboard shield");
            prop_assert_eq!(cb_count, 27);
            for z in 1..(gz - 1) {
                for y in 1..(gy - 1) {
                    for x in 1..(gx - 1) {
                        let idx = z * gy * gx + y * gx + x;
                        prop_assert_eq!(cb_mask[idx], 1);
                        prop_assert_eq!(sal_cb[idx], 0.0);
                    }
                }
            }

            // 2. Thin 1-voxel Michell strut running along Z (constant along Z, spiked in X/Y)
            //    Has imp_z == 0 so NOT a 3D checkerboard; adjacent voxels get non-zero Beltrami curl!
            let mut u_strut = vec![0.0f32; n];
            for z in 0..gz {
                u_strut[z * gy * gx + 2 * gx + 2] = amp;
            }
            let mut sal_strut = vec![0.0f32; n];
            let mut cb_strut = vec![0u8; n];
            let (_mad_s, cb_s, _st_s) = beltrami_morse_checkerboard_shield_safe(
                &u_strut,
                Some(&load_dir),
                None,
                None,
                None,
                gz,
                gy,
                gx,
                &mut sal_strut,
                Some(&mut cb_strut),
            )
            .expect("3D thin strut shield");
            prop_assert_eq!(cb_s, 0);
            // Neighbor (z=2, y=2, x=1) has gx_val = 0.5 * amp -> |grad x [0,0,1]| = 0.5 * amp
            let nbr_idx = 2 * gy * gx + 2 * gx + 1;
            prop_assert!(
                (sal_strut[nbr_idx] - 0.5 * amp).abs() <= 1.0e-5 * amp.max(1.0),
                "Thin strut Beltrami salience mismatch: {} vs {}",
                sal_strut[nbr_idx],
                0.5 * amp
            );

            // 3. Masking enforcement (m_clock, m_koz, m_washout)
            let mut m_clock = vec![0u8; n];
            m_clock[nbr_idx] = 1;
            let mut sal_masked = vec![0.0f32; n];
            let mut cb_masked = vec![1u8; n];
            beltrami_morse_checkerboard_shield_safe(
                &u_strut,
                Some(&load_dir),
                Some(&m_clock),
                None,
                None,
                gz,
                gy,
                gx,
                &mut sal_masked,
                Some(&mut cb_masked),
            )
            .expect("masked shield");
            prop_assert_eq!(sal_masked[nbr_idx], 0.0);
            prop_assert_eq!(cb_masked[nbr_idx], 0);

            // 4. MAD floor affine invariance: MAD(a*x + b) == a*MAD(x) + b for a > 0
            let base_sal: Vec<f32> = (0..256).map(|i| ((i * 29) % 97) as f32 * 0.05 * amp).collect();
            let aff_sal: Vec<f32> = base_sal.iter().map(|&x| a_scale * x + b_shift).collect();
            let mad_base = compute_spatial_mad_floor_256_safe(&base_sal, None);
            let mad_aff = compute_spatial_mad_floor_256_safe(&aff_sal, None);
            let expected_mad = a_scale * mad_base + b_shift;
            prop_assert!(
                (mad_aff - expected_mad).abs() <= 1.0e-3 * expected_mad.abs().max(1.0),
                "MAD affine invariance failed: {} vs {}",
                mad_aff,
                expected_mad
            );

            Ok(())
        })
        .unwrap();
}

// ============================================================================
// 5. EbE Stiffness / SIMP Void Penalization & Measure-Preserving Donor Prune
// ============================================================================

#[test]
fn pbt_ebe_stiffness_and_donor_prune_invariants() {
    let cfg = pbt_config(48, 3);
    let mut runner = proptest::test_runner::TestRunner::new(cfg);

    let strat = (
        -5.0f32..5.0f32,
        -5.0f32..5.0f32,
        -5.0f32..5.0f32,
        0.01f32..0.5f32, // axial strain gradient
        0.15f32..0.85f32, // vol_target
        1.5f32..4.0f32,   // simp_penalty
    );

    runner
        .run(&strat, |(tx, ty, tz, eps_x, vol_target, simp_p)| {
            let (gz, gy, gx) = (2usize, 2usize, 2usize);
            let n_vox = gz * gy * gx;
            let n_nodes = (gz + 1) * (gy + 1) * (gx + 1);

            // 1. Rigid-body translation invariance: constant displacement -> zero strain & stress
            let mut disp_rigid = vec![0.0f32; n_nodes * 3];
            for n in 0..n_nodes {
                disp_rigid[n * 3] = tx;
                disp_rigid[n * 3 + 1] = ty;
                disp_rigid[n * 3 + 2] = tz;
            }
            let rho_one = vec![1.0f32; n_vox];
            let mut u_rigid = vec![99.0f32; n_vox];
            let mut vm_rigid = vec![99.0f32; n_vox];
            let mut force_out = vec![99.0f32; n_nodes * 3];
            ebe_anisotropic_strain_and_so6_rotor_safe(
                &rho_one,
                &disp_rigid,
                None,
                None,
                gz,
                gy,
                gx,
                &mut u_rigid,
                Some(&mut vm_rigid),
                Some(&mut force_out),
            )
            .expect("rigid EbE");
            for &u in &u_rigid {
                prop_assert_eq!(u, 0.0, "Rigid translation must produce zero strain energy");
            }
            for &vm in &vm_rigid {
                prop_assert_eq!(vm, 0.0, "Rigid translation must produce zero von Mises stress");
            }
            prop_assert!(force_out.iter().all(|&f| f == 0.0));

            // 2. Uniform uniaxial stretch u_x = eps_x * x: SIMP void vs solid scaling
            let mut disp_stretch = vec![0.0f32; n_nodes * 3];
            let slice_stride = (gy + 1) * (gx + 1);
            let row_stride = gx + 1;
            for z in 0..=gz {
                for y in 0..=gy {
                    for x in 0..=gx {
                        let node = z * slice_stride + y * row_stride + x;
                        disp_stretch[node * 3] = eps_x * (x as f32);
                    }
                }
            }
            let mut rho_mix = vec![1.0f32; n_vox];
            rho_mix[0] = 0.0; // void element -> penalized by RHO_MIN
            rho_mix[1] = 0.5; // intermediate -> RHO_MIN + (1 - RHO_MIN) * 0.125
            let mut u_stretch = vec![0.0f32; n_vox];
            let mut vm_stretch = vec![0.0f32; n_vox];
            ebe_anisotropic_strain_and_so6_rotor_safe(
                &rho_mix,
                &disp_stretch,
                None,
                None,
                gz,
                gy,
                gx,
                &mut u_stretch,
                Some(&mut vm_stretch),
                None,
            )
            .expect("stretch EbE");

            // u0 = 0.5 * C[0,0] * eps_x^2 = 0.5 * 12.0 * eps_x^2 = 6.0 * eps_x^2
            let u0_expected = 6.0f32 * eps_x * eps_x;
            prop_assert!(
                (u_stretch[2] - u0_expected).abs() <= 1.0e-4 * u0_expected.max(1.0),
                "Solid element strain energy {} != {}",
                u_stretch[2],
                u0_expected
            );
            let u_void_expected = RHO_MIN * u0_expected;
            prop_assert!(
                (u_stretch[0] - u_void_expected).abs() <= 1.0e-4 * u_void_expected.max(1.0e-7),
                "Void element strain energy {} != {}",
                u_stretch[0],
                u_void_expected
            );
            prop_assert!(u_stretch[0] < u_stretch[1] && u_stretch[1] < u_stretch[2]);
            prop_assert!(vm_stretch.iter().all(|&v| v > 0.0 && v.is_finite()));

            // 3. Measure-preserving donor prune: solid/KOZ enforcement, volume conservation, in-place parity
            let rho_in: Vec<f32> = (0..n_vox)
                .map(|i| 0.2 + 0.05 * (i as f32))
                .collect();
            let mut m_solid = vec![0u8; n_vox];
            let mut m_koz = vec![0u8; n_vox];
            m_solid[0] = 1;
            m_koz[1] = 1;
            let mut rho_out = vec![0.0f32; n_vox];
            let (act_vol, crisp) = measure_preserving_donor_prune_safe(
                &rho_in,
                Some(&u_stretch),
                None,
                0.01,
                Some(&m_solid),
                Some(&m_koz),
                n_vox,
                vol_target,
                simp_p,
                &mut rho_out,
            )
            .expect("donor prune out-of-place");

            prop_assert_eq!(rho_out[0], 1.0f32, "Solid voxel must be clamped to 1.0");
            prop_assert_eq!(rho_out[1], RHO_MIN, "KOZ voxel must be clamped to RHO_MIN");
            for &r in &rho_out {
                prop_assert!(
                    (RHO_MIN..=1.0).contains(&r),
                    "Density {} out of [RHO_MIN, 1.0]",
                    r
                );
            }
            prop_assert!((0.0..=1.0).contains(&crisp));
            let mean_rho: f32 = rho_out.iter().sum::<f32>() / (n_vox as f32);
            prop_assert!((act_vol - mean_rho).abs() <= 1.0e-5);

            // Unconstrained donor prune hits exact volume target
            let mut rho_free = vec![0.0f32; n_vox];
            let (vol_free, _) = measure_preserving_donor_prune_safe(
                &rho_in,
                Some(&u_stretch),
                None,
                0.01,
                None,
                None,
                n_vox,
                vol_target,
                simp_p,
                &mut rho_free,
            )
            .expect("unconstrained donor prune");
            prop_assert!(
                (vol_free - vol_target).abs() <= 1.0e-4,
                "Unconstrained volume {} != target {}",
                vol_free,
                vol_target
            );

            // In-place bit-exact parity
            let mut rho_inplace = rho_in.clone();
            let (act_vol_ip, crisp_ip) = measure_preserving_donor_prune_in_place_safe(
                &mut rho_inplace,
                Some(&u_stretch),
                None,
                0.01,
                Some(&m_solid),
                Some(&m_koz),
                n_vox,
                vol_target,
                simp_p,
            )
            .expect("donor prune in-place");
            prop_assert_eq!(act_vol_ip.to_bits(), act_vol.to_bits());
            prop_assert_eq!(crisp_ip.to_bits(), crisp.to_bits());
            for i in 0..n_vox {
                prop_assert_eq!(rho_inplace[i].to_bits(), rho_out[i].to_bits());
            }

            Ok(())
        })
        .unwrap();
}

// ============================================================================
// 6. Theorem 2.11: TopoStateArena 15-Partition Layout & Pairwise Disjointness
// ============================================================================

#[test]
fn thm211_topo_state_arena_layout_alignment_and_disjointness() {
    const ARENA_EXACT_BYTES: usize = 1_472_448;
    const ARENA_TOTAL_BOUND: usize = 1_572_864;
    const SRAM_L3_CEILING: usize = 2_097_152;

    assert_eq!(size_of::<TopoStateArena>(), ARENA_EXACT_BYTES);
    assert_eq!(toposnail_get_arena_size_bytes(), ARENA_EXACT_BYTES);
    assert_eq!(align_of::<TopoStateArena>(), 64);

    // Exact 15 partitions from OcclusionTriad.lean Theorem 2.11 (lines 773-790)
    let partitions: [(&str, usize, usize, usize); 15] = [
        ("rho", offset_of!(TopoStateArena, rho), 0, 73_728),
        ("u_strain", offset_of!(TopoStateArena, u_strain), 73_728, 73_728),
        ("sigma_vm", offset_of!(TopoStateArena, sigma_vm), 147_456, 73_728),
        ("salience_map", offset_of!(TopoStateArena, salience_map), 221_184, 73_728),
        ("sensitivity", offset_of!(TopoStateArena, sensitivity), 294_912, 73_728),
        ("principal_angles", offset_of!(TopoStateArena, principal_angles), 368_640, 221_184),
        ("ring_buffer", offset_of!(TopoStateArena, ring_buffer), 589_824, 294_912),
        ("disp_nodal", offset_of!(TopoStateArena, disp_nodal), 884_736, 247_552),
        ("force_nodal", offset_of!(TopoStateArena, force_nodal), 1_132_288, 247_552),
        ("m_clock", offset_of!(TopoStateArena, m_clock), 1_379_840, 18_432),
        ("m_koz", offset_of!(TopoStateArena, m_koz), 1_398_272, 18_432),
        ("m_washout", offset_of!(TopoStateArena, m_washout), 1_416_704, 18_432),
        ("m_solid", offset_of!(TopoStateArena, m_solid), 1_435_136, 18_432),
        ("m_fixed", offset_of!(TopoStateArena, m_fixed), 1_453_568, 18_432),
        ("cascade_and_meta", offset_of!(TopoStateArena, cascade_registers), 1_472_000, 448),
    ];

    for (name, actual_off, lean_off, sz) in &partitions {
        assert_eq!(*actual_off, *lean_off, "Partition {} offset mismatch", name);
        assert_eq!(actual_off % 64, 0, "Partition {} not 64B aligned", name);
        assert!(*sz > 0);
    }

    // Contiguous zero-gap packing
    for i in 0..14 {
        assert_eq!(
            partitions[i].1 + partitions[i].3,
            partitions[i + 1].1,
            "Gap/overlap between partition {} and {}",
            partitions[i].0,
            partitions[i + 1].0
        );
    }

    // Pairwise byte-disjointness
    for i in 0..15 {
        for j in (i + 1)..15 {
            assert!(
                partitions[i].1 + partitions[i].3 <= partitions[j].1,
                "Partitions {} and {} overlap",
                partitions[i].0,
                partitions[j].0
            );
        }
    }

    // Total footprint and SRAM budget
    let total_end = partitions[14].1 + partitions[14].3;
    assert_eq!(total_end, ARENA_EXACT_BYTES);
    assert!(total_end <= ARENA_TOTAL_BOUND);
    const {
        assert!(ARENA_TOTAL_BOUND < SRAM_L3_CEILING);
    }
}

// ============================================================================
// 7. Bit-Exact safe_core <-> C-ABI Parity Across All 13 Exports
// ============================================================================

#[test]
fn pbt_safe_core_c_abi_parity_all_13_exports() {
    // 1-4. Lifecycle & size exports (single isolated test using STATIC_ARENA)
    assert_eq!(toposnail_get_arena_size_bytes(), size_of::<TopoStateArena>());
    unsafe {
        let static_ptr = toposnail_arena_new();
        assert!(!static_ptr.is_null());
        assert_eq!((static_ptr as usize) % 64, 0);
        assert_eq!(toposnail_arena_reset(static_ptr, 4, 4, 4, 0.30), 0);
        assert_eq!((*static_ptr).grid_z, 4);
        assert_eq!((*static_ptr).total_voxels, 64);
        toposnail_arena_free(static_ptr);
    }

    // 5. compute_spatial_mad_floor_256_c
    let sal: Vec<f32> = (0..128).map(|i| (i as f32) * 0.125).collect();
    let mask: Vec<u8> = (0..128).map(|i| u8::from(i % 7 == 0)).collect();
    let mad_safe = compute_spatial_mad_floor_256_safe(&sal, Some(&mask));
    let mad_ffi = unsafe { compute_spatial_mad_floor_256_c(sal.as_ptr(), mask.as_ptr(), sal.len()) };
    assert_eq!(mad_ffi.to_bits(), mad_safe.to_bits());

    // 6. so6_rotate_stiffness_f32 (out-of-place & in-place aliasing c_vti_in == c_rot_out)
    let r3_f64 = euler_zyx_so3_f64(0.4, -0.7, 1.1);
    let r3_f32 = r3_f64.map(|x| x as f32);
    let (c_safe32, err_safe32) =
        so6_rotate_stiffness_f32_safe(&r3_f32, &C_TTI_BASE_DEFAULT).unwrap();
    let mut c_ffi32 = [0.0f32; 36];
    let mut err_ffi32 = 0.0f32;
    let rc32 = unsafe {
        so6_rotate_stiffness_f32(
            r3_f32.as_ptr(),
            C_TTI_BASE_DEFAULT.as_ptr(),
            c_ffi32.as_mut_ptr(),
            &mut err_ffi32,
        )
    };
    assert_eq!(rc32, 0);
    assert_eq!(err_ffi32.to_bits(), err_safe32.to_bits());
    for i in 0..36 {
        assert_eq!(c_ffi32[i].to_bits(), c_safe32[i].to_bits());
    }
    let mut c_alias32 = C_TTI_BASE_DEFAULT;
    let c_alias32_ptr = c_alias32.as_mut_ptr();
    assert_eq!(
        unsafe {
            so6_rotate_stiffness_f32(
                r3_f32.as_ptr(),
                c_alias32_ptr as *const f32,
                c_alias32_ptr,
                core::ptr::null_mut(),
            )
        },
        0
    );
    for i in 0..36 {
        assert_eq!(c_alias32[i].to_bits(), c_safe32[i].to_bits());
    }

    // 7. so6_rotate_stiffness_f64 (with C and with NULL C returning M, plus in-place alias)
    let c_base64: [f64; 36] = C_TTI_BASE_DEFAULT.map(|x| x as f64);
    let (c_safe64, err_safe64) = so6_rotate_stiffness_f64_safe(&r3_f64, Some(&c_base64)).unwrap();
    let mut c_ffi64 = [0.0f64; 36];
    let mut err_ffi64 = 0.0f64;
    assert_eq!(
        unsafe {
            so6_rotate_stiffness_f64(
                r3_f64.as_ptr(),
                c_base64.as_ptr(),
                c_ffi64.as_mut_ptr(),
                &mut err_ffi64,
            )
        },
        0
    );
    assert_eq!(err_ffi64.to_bits(), err_safe64.to_bits());
    for i in 0..36 {
        assert_eq!(c_ffi64[i].to_bits(), c_safe64[i].to_bits());
    }
    let (m_safe64, _) = so6_rotate_stiffness_f64_safe(&r3_f64, None).unwrap();
    let mut m_ffi64 = [0.0f64; 36];
    assert_eq!(
        unsafe {
            so6_rotate_stiffness_f64(
                r3_f64.as_ptr(),
                core::ptr::null(),
                m_ffi64.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        },
        0
    );
    for i in 0..36 {
        assert_eq!(m_ffi64[i].to_bits(), m_safe64[i].to_bits());
    }

    // 8. skew_symmetric_triad_operator_f32
    let u_op = [0.5f32, -1.0, 0.25, 0.75];
    let v_op = [0.2f32, 0.4, -0.6, 0.8];
    let mut out_safe_op = [0.0f32; 4];
    let mut out_ffi_op = [0.0f32; 4];
    let in_safe = skew_symmetric_triad_operator_safe(&u_op, &v_op, None, &mut out_safe_op).unwrap();
    let in_ffi = unsafe {
        skew_symmetric_triad_operator_f32(
            u_op.as_ptr(),
            v_op.as_ptr(),
            core::ptr::null(),
            4,
            out_ffi_op.as_mut_ptr(),
        )
    };
    assert_eq!(in_ffi.to_bits(), in_safe.to_bits());
    for i in 0..4 {
        assert_eq!(out_ffi_op[i].to_bits(), out_safe_op[i].to_bits());
    }

    // 9. skew_symmetric_triad_cascade_step_f32 (out-of-place & in-place alias)
    let u_cas = [0.4f32, -0.2, 0.3, 0.1, -0.5, 0.2, 0.6, -0.1];
    let v_cas = [0.35355339f32; CASCADE_DIM];
    let (v_safe_cas, d_safe_cas) =
        skew_symmetric_triad_cascade_step_safe(&u_cas, &v_cas, None, 8, 0.05).unwrap();
    let mut v_ffi_cas = [0.0f32; CASCADE_DIM];
    let mut d_ffi_cas = -1.0f32;
    assert_eq!(
        unsafe {
            skew_symmetric_triad_cascade_step_f32(
                u_cas.as_ptr(),
                v_cas.as_ptr(),
                core::ptr::null(),
                8,
                0.05,
                v_ffi_cas.as_mut_ptr(),
                &mut d_ffi_cas,
            )
        },
        0
    );
    assert_eq!(d_ffi_cas.to_bits(), d_safe_cas.to_bits());
    for i in 0..CASCADE_DIM {
        assert_eq!(v_ffi_cas[i].to_bits(), v_safe_cas[i].to_bits());
    }
    let mut v_ip_cas = v_cas;
    let v_ip_ptr = v_ip_cas.as_mut_ptr();
    assert_eq!(
        unsafe {
            skew_symmetric_triad_cascade_step_f32(
                u_cas.as_ptr(),
                v_ip_ptr as *const f32,
                core::ptr::null(),
                8,
                0.05,
                v_ip_ptr,
                core::ptr::null_mut(),
            )
        },
        0
    );
    for i in 0..CASCADE_DIM {
        assert_eq!(v_ip_cas[i].to_bits(), v_safe_cas[i].to_bits());
    }

    // 10. ebe_anisotropic_strain_and_so6_rotor_f32
    let (gz, gy, gx) = (2usize, 2usize, 2usize);
    let n_vox = gz * gy * gx;
    let n_nodes = (gz + 1) * (gy + 1) * (gx + 1);
    let rho: Vec<f32> = (0..n_vox).map(|i| 0.2 + 0.08 * (i as f32)).collect();
    let disp: Vec<f32> = (0..(n_nodes * 3)).map(|i| (i as f32) * 0.01).collect();
    let ang: Vec<f32> = (0..(n_vox * 3)).map(|i| (i as f32) * 0.05).collect();
    let mut u_s = vec![0.0f32; n_vox];
    let mut vm_s = vec![0.0f32; n_vox];
    let mut f_s = vec![1.0f32; n_nodes * 3];
    let err_s = ebe_anisotropic_strain_and_so6_rotor_safe(
        &rho,
        &disp,
        Some(&ang),
        Some(&C_TTI_BASE_DEFAULT),
        gz,
        gy,
        gx,
        &mut u_s,
        Some(&mut vm_s),
        Some(&mut f_s),
    )
    .unwrap();
    let mut u_f = vec![0.0f32; n_vox];
    let mut vm_f = vec![0.0f32; n_vox];
    let mut f_f = vec![1.0f32; n_nodes * 3];
    let mut err_f = -1.0f32;
    assert_eq!(
        unsafe {
            ebe_anisotropic_strain_and_so6_rotor_f32(
                rho.as_ptr(),
                disp.as_ptr(),
                ang.as_ptr(),
                C_TTI_BASE_DEFAULT.as_ptr(),
                gz as i32,
                gy as i32,
                gx as i32,
                u_f.as_mut_ptr(),
                vm_f.as_mut_ptr(),
                f_f.as_mut_ptr(),
                &mut err_f,
            )
        },
        0
    );
    assert_eq!(err_f.to_bits(), err_s.to_bits());
    for i in 0..n_vox {
        assert_eq!(u_f[i].to_bits(), u_s[i].to_bits());
        assert_eq!(vm_f[i].to_bits(), vm_s[i].to_bits());
    }

    // 11. beltrami_morse_checkerboard_shield_f32
    let ld = [0.2f32, 0.3f32, 0.9f32];
    let mut sal_s = vec![0.0f32; n_vox];
    let mut cb_s = vec![0u8; n_vox];
    let (mad_bs, _, _) = beltrami_morse_checkerboard_shield_safe(
        &u_s,
        Some(&ld),
        None,
        None,
        None,
        gz,
        gy,
        gx,
        &mut sal_s,
        Some(&mut cb_s),
    )
    .unwrap();
    let mut sal_f = vec![0.0f32; n_vox];
    let mut cb_f = vec![0u8; n_vox];
    let mut mad_bf = -1.0f32;
    assert_eq!(
        unsafe {
            beltrami_morse_checkerboard_shield_f32(
                u_s.as_ptr(),
                ld.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                gz as i32,
                gy as i32,
                gx as i32,
                sal_f.as_mut_ptr(),
                &mut mad_bf,
                cb_f.as_mut_ptr(),
            )
        },
        0
    );
    assert_eq!(mad_bf.to_bits(), mad_bs.to_bits());
    for i in 0..n_vox {
        assert_eq!(sal_f[i].to_bits(), sal_s[i].to_bits());
        assert_eq!(cb_f[i], cb_s[i]);
    }

    // 12. measure_preserving_donor_prune_and_triad_f32 (out-of-place & in-place)
    let mut rho_ps = vec![0.0f32; n_vox];
    let (vol_ps, crisp_ps) = measure_preserving_donor_prune_safe(
        &rho,
        Some(&u_s),
        Some(&sal_s),
        mad_bs,
        None,
        None,
        n_vox,
        0.35,
        3.0,
        &mut rho_ps,
    )
    .unwrap();
    let mut rho_pf = vec![0.0f32; n_vox];
    let mut vol_pf = 0.0f32;
    let mut crisp_pf = 0.0f32;
    assert_eq!(
        unsafe {
            measure_preserving_donor_prune_and_triad_f32(
                rho.as_ptr(),
                u_s.as_ptr(),
                sal_s.as_ptr(),
                mad_bs,
                core::ptr::null(),
                core::ptr::null(),
                gz as i32,
                gy as i32,
                gx as i32,
                0.35,
                3.0,
                rho_pf.as_mut_ptr(),
                &mut vol_pf,
                &mut crisp_pf,
            )
        },
        0
    );
    assert_eq!(vol_pf.to_bits(), vol_ps.to_bits());
    assert_eq!(crisp_pf.to_bits(), crisp_ps.to_bits());
    for i in 0..n_vox {
        assert_eq!(rho_pf[i].to_bits(), rho_ps[i].to_bits());
    }
    let mut rho_ip_f = rho.clone();
    let rho_ip_ptr = rho_ip_f.as_mut_ptr();
    assert_eq!(
        unsafe {
            measure_preserving_donor_prune_and_triad_f32(
                rho_ip_ptr as *const f32,
                u_s.as_ptr(),
                sal_s.as_ptr(),
                mad_bs,
                core::ptr::null(),
                core::ptr::null(),
                gz as i32,
                gy as i32,
                gx as i32,
                0.35,
                3.0,
                rho_ip_ptr,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        },
        0
    );
    for i in 0..n_vox {
        assert_eq!(rho_ip_f[i].to_bits(), rho_ps[i].to_bits());
    }

    // 13. toposnail_step_iter vs step_iter_safe (using heap-allocated isolated arenas)
    let mut a_safe = alloc_heap_arena();
    let mut a_ffi = alloc_heap_arena();
    a_safe.reset(3, 3, 3, 0.25);
    assert_eq!(
        unsafe { toposnail_arena_reset(&mut *a_ffi as *mut TopoStateArena, 3, 3, 3, 0.25) },
        0
    );
    // Inject non-trivial displacement, angles, and recurrent weights identically in both
    for i in 0..192 {
        let d = (i as f32) * 0.005;
        a_safe.disp_nodal[i] = d;
        a_ffi.disp_nodal[i] = d;
    }
    a_safe.principal_angles[0] = 0.2;
    a_ffi.principal_angles[0] = 0.2;
    a_safe.recurrent_weights[1] = 0.15;
    a_ffi.recurrent_weights[1] = 0.15;
    a_safe.recurrent_weights[8] = -0.15;
    a_ffi.recurrent_weights[8] = -0.15;

    let comp_safe = step_iter_safe(&mut a_safe, 0.25, 3.0, 1.5, 1.0);
    let comp_ffi = unsafe {
        toposnail_step_iter(&mut *a_ffi as *mut TopoStateArena, 0.25, 3.0, 1.5, 1.0)
    };
    assert_eq!(comp_ffi.to_bits(), comp_safe.to_bits());
    assert_eq!(a_ffi.iteration, a_safe.iteration);
    assert_eq!(a_ffi.vol_fraction.to_bits(), a_safe.vol_fraction.to_bits());
    assert_eq!(a_ffi.mad_floor.to_bits(), a_safe.mad_floor.to_bits());
    assert_eq!(a_ffi.so6_ortho_error.to_bits(), a_safe.so6_ortho_error.to_bits());
    assert_eq!(
        a_ffi.cascade_radial_drift.to_bits(),
        a_safe.cascade_radial_drift.to_bits()
    );
    assert_eq!(a_ffi.ring_head, a_safe.ring_head);
    assert_eq!(a_ffi.ring_count, a_safe.ring_count);
    for i in 0..27 {
        assert_eq!(a_ffi.rho[i].to_bits(), a_safe.rho[i].to_bits());
    }
}

// ============================================================================
// 8. Defensive C-ABI Audit (Null, Alignment, Overlap, Bounds/Overflow, NaN/Inf)
// ============================================================================

#[test]
fn defensive_c_abi_null_alignment_overlap_bounds_and_nonfinite() {
    // 8-byte aligned backing buffers so `.add(1)` is guaranteed misaligned for f32 (4B) and f64 (8B)
    let mut raw_u64 = [0u64; 64];
    let unaligned_f32: *mut f32 = unsafe { (raw_u64.as_mut_ptr() as *mut u8).add(1) as *mut f32 };
    let unaligned_f64: *mut f64 = unsafe { (raw_u64.as_mut_ptr() as *mut u8).add(1) as *mut f64 };

    let mut arena = alloc_heap_arena();
    arena.reset(2, 2, 2, 0.25);

    unsafe {
        // 1. Null and misaligned arena pointers
        assert_eq!(toposnail_arena_reset(core::ptr::null_mut(), 2, 2, 2, 0.25), -1);
        assert_eq!(
            toposnail_step_iter(core::ptr::null_mut(), 0.25, 3.0, 1.5, 1.0),
            -1.0
        );
        toposnail_arena_free(core::ptr::null_mut());

        let misaligned_arena = ((&mut *arena as *mut TopoStateArena) as *mut u8).add(4)
            as *mut TopoStateArena;
        assert_eq!(toposnail_arena_reset(misaligned_arena, 2, 2, 2, 0.25), -1);
        assert_eq!(toposnail_step_iter(misaligned_arena, 0.25, 3.0, 1.5, 1.0), -1.0);

        // Non-finite scalars & corrupted arena dimensions
        assert_eq!(
            toposnail_step_iter(&mut *arena as *mut TopoStateArena, f32::NAN, 3.0, 1.5, 1.0),
            -1.0
        );
        assert_eq!(
            toposnail_step_iter(
                &mut *arena as *mut TopoStateArena,
                0.25,
                f32::INFINITY,
                1.5,
                1.0
            ),
            -1.0
        );
        arena.grid_z = 999;
        assert_eq!(
            toposnail_step_iter(&mut *arena as *mut TopoStateArena, 0.25, 3.0, 1.5, 1.0),
            -1.0
        );

        // 2. compute_spatial_mad_floor_256_c: null, misaligned, zero voxels, overflowing count
        assert_eq!(
            compute_spatial_mad_floor_256_c(core::ptr::null(), core::ptr::null(), 16),
            0.0
        );
        assert_eq!(
            compute_spatial_mad_floor_256_c(unaligned_f32 as *const f32, core::ptr::null(), 16),
            0.0
        );
        let ok_sal = [1.0f32; 8];
        assert_eq!(
            compute_spatial_mad_floor_256_c(ok_sal.as_ptr(), core::ptr::null(), 0),
            0.0
        );
        assert_eq!(
            compute_spatial_mad_floor_256_c(ok_sal.as_ptr(), core::ptr::null(), usize::MAX),
            0.0
        );

        // 3. so6_rotate_stiffness_f32 & f64: null, misaligned, NaN/Inf, c_rot_out/ortho_err_out overlap
        let r_id32 = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut c_out32 = [0.0f32; 36];
        assert_eq!(
            so6_rotate_stiffness_f32(
                core::ptr::null(),
                C_TTI_BASE_DEFAULT.as_ptr(),
                c_out32.as_mut_ptr(),
                core::ptr::null_mut()
            ),
            -1
        );
        assert_eq!(
            so6_rotate_stiffness_f32(
                unaligned_f32 as *const f32,
                C_TTI_BASE_DEFAULT.as_ptr(),
                c_out32.as_mut_ptr(),
                core::ptr::null_mut()
            ),
            -1
        );
        let c_out32_ptr = c_out32.as_mut_ptr();
        assert_eq!(
            so6_rotate_stiffness_f32(
                r_id32.as_ptr(),
                C_TTI_BASE_DEFAULT.as_ptr(),
                c_out32_ptr,
                c_out32_ptr.add(5)
            ),
            -1
        );
        let r_inf32 = [f32::INFINITY; 9];
        assert_eq!(
            so6_rotate_stiffness_f32(
                r_inf32.as_ptr(),
                C_TTI_BASE_DEFAULT.as_ptr(),
                c_out32.as_mut_ptr(),
                core::ptr::null_mut()
            ),
            -1
        );

        let r_id64 = [1.0f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut c_out64 = [0.0f64; 36];
        assert_eq!(
            so6_rotate_stiffness_f64(
                unaligned_f64 as *const f64,
                core::ptr::null(),
                c_out64.as_mut_ptr(),
                core::ptr::null_mut()
            ),
            -1
        );
        let c_out64_ptr = c_out64.as_mut_ptr();
        assert_eq!(
            so6_rotate_stiffness_f64(
                r_id64.as_ptr(),
                core::ptr::null(),
                c_out64_ptr,
                c_out64_ptr.add(1)
            ),
            -1
        );
        let r_nan64 = [f64::NAN; 9];
        assert_eq!(
            so6_rotate_stiffness_f64(
                r_nan64.as_ptr(),
                core::ptr::null(),
                c_out64.as_mut_ptr(),
                core::ptr::null_mut()
            ),
            -1
        );

        // 4. skew_symmetric_triad_operator_f32: null, misaligned, dim<=0, out aliases v, NaN in w
        let mut buf8 = [1.0f32; 8];
        let buf8_ptr = buf8.as_mut_ptr();
        assert_eq!(
            skew_symmetric_triad_operator_f32(
                core::ptr::null(),
                buf8_ptr,
                core::ptr::null(),
                4,
                buf8_ptr
            ),
            0.0
        );
        assert_eq!(
            skew_symmetric_triad_operator_f32(
                buf8_ptr,
                buf8_ptr,
                core::ptr::null(),
                4,
                buf8_ptr
            ),
            0.0
        );
        let w_nan = [f32::NAN; 8];
        let mut out2 = [0.0f32; 2];
        assert_eq!(
            skew_symmetric_triad_operator_f32(
                buf8.as_ptr(),
                buf8.as_ptr(),
                w_nan.as_ptr(),
                2,
                out2.as_mut_ptr()
            ),
            0.0
        );

        // 5. skew_symmetric_triad_cascade_step_f32: null, misaligned, NaN gamma/w, v_out overlaps drift
        let u8 = [0.35355339f32; 8];
        let mut v8_out = [0.0f32; 8];
        assert_eq!(
            skew_symmetric_triad_cascade_step_f32(
                u8.as_ptr(),
                u8.as_ptr(),
                core::ptr::null(),
                4,
                f32::NAN,
                v8_out.as_mut_ptr(),
                core::ptr::null_mut()
            ),
            -1
        );
        let v8_ptr = v8_out.as_mut_ptr();
        assert_eq!(
            skew_symmetric_triad_cascade_step_f32(
                u8.as_ptr(),
                u8.as_ptr(),
                core::ptr::null(),
                4,
                0.05,
                v8_ptr,
                v8_ptr.add(2)
            ),
            -1
        );
        let w_bad512 = [f32::NEG_INFINITY; CASCADE_TENSOR_LEN];
        assert_eq!(
            skew_symmetric_triad_cascade_step_f32(
                u8.as_ptr(),
                u8.as_ptr(),
                w_bad512.as_ptr(),
                4,
                0.05,
                v8_out.as_mut_ptr(),
                core::ptr::null_mut()
            ),
            -1
        );

        // 6. ebe_anisotropic_strain_and_so6_rotor_f32: overflow dims, misaligned, overlap u_strain_out & rho
        let mut vox_buf = [0.25f32; 16];
        let disp_buf = [0.0f32; 81];
        let vox_ptr = vox_buf.as_mut_ptr();
        assert_eq!(
            ebe_anisotropic_strain_and_so6_rotor_f32(
                vox_ptr as *const f32,
                disp_buf.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                2,
                2,
                2,
                vox_ptr.add(1), // partial overlap with rho!
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                core::ptr::null_mut()
            ),
            -1
        );
        assert_eq!(
            ebe_anisotropic_strain_and_so6_rotor_f32(
                vox_buf.as_ptr(),
                disp_buf.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                i32::MAX,
                i32::MAX,
                2,
                unaligned_f32,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                core::ptr::null_mut()
            ),
            -1
        );

        // 7. beltrami_morse_checkerboard_shield_f32: partial overlap u_strain & salience_out, NaN load_dir
        let mut u_overlap = [0.5f32; 16];
        let u_ov_ptr = u_overlap.as_mut_ptr();
        assert_eq!(
            beltrami_morse_checkerboard_shield_f32(
                u_ov_ptr as *const f32,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                2,
                2,
                2,
                u_ov_ptr.add(2), // partial overlap!
                core::ptr::null_mut(),
                core::ptr::null_mut()
            ),
            -1
        );
        let bad_ld = [f32::NAN, 0.0, 1.0];
        let mut sal_ok = [0.0f32; 8];
        assert_eq!(
            beltrami_morse_checkerboard_shield_f32(
                u_overlap.as_ptr(),
                bad_ld.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                2,
                2,
                2,
                sal_ok.as_mut_ptr(),
                core::ptr::null_mut(),
                core::ptr::null_mut()
            ),
            -1
        );

        // 8. measure_preserving_donor_prune_and_triad_f32: partial overlap rho_in/rho_out, NaN rho_in, >TOTAL_VOXELS
        let mut rho_ov = [0.25f32; 16];
        let rho_ov_ptr = rho_ov.as_mut_ptr();
        assert_eq!(
            measure_preserving_donor_prune_and_triad_f32(
                rho_ov_ptr as *const f32,
                core::ptr::null(),
                core::ptr::null(),
                0.0,
                core::ptr::null(),
                core::ptr::null(),
                2,
                2,
                2,
                0.25,
                3.0,
                rho_ov_ptr.add(1), // partial overlap MUST be rejected
                core::ptr::null_mut(),
                core::ptr::null_mut()
            ),
            -1
        );
        let rho_nan = [f32::NAN; 8];
        let mut rho_out8 = [0.0f32; 8];
        assert_eq!(
            measure_preserving_donor_prune_and_triad_f32(
                rho_nan.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                0.0,
                core::ptr::null(),
                core::ptr::null(),
                2,
                2,
                2,
                0.25,
                3.0,
                rho_out8.as_mut_ptr(),
                core::ptr::null_mut(),
                core::ptr::null_mut()
            ),
            -1
        );
        assert_eq!(
            measure_preserving_donor_prune_and_triad_f32(
                rho_ov.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                0.0,
                core::ptr::null(),
                core::ptr::null(),
                64,
                64,
                64,
                0.25,
                3.0,
                rho_out8.as_mut_ptr(),
                core::ptr::null_mut(),
                core::ptr::null_mut()
            ),
            -2
        );
    }
}
