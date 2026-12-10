//! toposnail_rs: Bare-metal `#![no_std]` Rust SIMD and WASM 3D anisotropic topology optimization kernel.
//!
//! Architecture:
//! - [`safe_core`]: `#![forbid(unsafe_code)]` computational, algebraic, and state-machine core.
//! - [`simd`]: Isolated Quad-SIMD leaf kernels (`AVX2+FMA`, `SSE2`, `NEON`, `wasm32 simd128`, scalar).
//! - `lib.rs`: Thin defensive `extern "C"` FFI shell preserving all 13 C-ABI symbols and exact
//!   `#[repr(C, align(64))]` `TopoStateArena` (`1,472,448 B < 1.5 MB`).

#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![allow(dead_code)]

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler")
))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::asm!("ud2", options(noreturn, nostack, nomem));
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("brk #1", options(noreturn, nostack, nomem));
    }
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::unreachable();
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler"),
    not(windows),
    not(target_arch = "wasm32")
))]
#[export_name = "rust_eh_personality"]
pub extern "C" fn toposnail_eh_personality() {}

#[cfg(all(not(feature = "std"), not(test), target_vendor = "apple"))]
#[link(name = "System")]
extern "C" {}

#[cfg(any(feature = "std", test))]
extern crate std;

pub mod safe_core;
pub mod simd;

pub use safe_core::*;
pub use simd::*;

// --- Defensive FFI Pointer & Aliasing Guards ---

#[inline(always)]
fn is_aligned_non_null<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize).is_multiple_of(core::mem::align_of::<T>())
}

#[inline(always)]
fn checked_byte_len<T>(count: usize) -> Option<usize> {
    let bytes = count.checked_mul(core::mem::size_of::<T>())?;
    if bytes > isize::MAX as usize {
        return None;
    }
    Some(bytes)
}

#[inline(always)]
fn ranges_overlap<A, B>(a: *const A, a_elems: usize, b: *const B, b_elems: usize) -> bool {
    if a.is_null() || b.is_null() || a_elems == 0 || b_elems == 0 {
        return false;
    }
    let a_bytes = match checked_byte_len::<A>(a_elems) {
        Some(n) => n,
        None => return true,
    };
    let b_bytes = match checked_byte_len::<B>(b_elems) {
        Some(n) => n,
        None => return true,
    };
    let a0 = a as usize;
    let b0 = b as usize;
    let a1 = a0.saturating_add(a_bytes);
    let b1 = b0.saturating_add(b_bytes);
    a0 < b1 && b0 < a1
}

#[inline(always)]
unsafe fn arena_as_mut<'a>(arena: *mut TopoStateArena) -> Option<&'a mut TopoStateArena> {
    if !is_aligned_non_null(arena) {
        return None;
    }
    Some(&mut *arena)
}

/// Computes the spatial MAD floor over 256 strided samples (raw-pointer helper).
///
/// # Safety
/// If non-null, `salience` and `clock_mask` must point to at least `total_voxels` valid elements.
#[inline]
pub unsafe fn compute_spatial_mad_floor_256(
    salience: *const f32,
    clock_mask: *const u8,
    total_voxels: usize,
) -> f32 {
    if !is_aligned_non_null(salience) || total_voxels == 0 {
        return 0.0;
    }
    if checked_byte_len::<f32>(total_voxels).is_none() {
        return 0.0;
    }
    let sal_slice = core::slice::from_raw_parts(salience, total_voxels);
    let mask_opt = if !clock_mask.is_null() {
        Some(core::slice::from_raw_parts(clock_mask, total_voxels))
    } else {
        None
    };
    compute_spatial_mad_floor_256_safe(sal_slice, mask_opt)
}

// --- Exported C-ABI Functions (13 Symbols) ---

struct SyncStaticArena {
    in_use: core::sync::atomic::AtomicBool,
    arena: core::cell::UnsafeCell<TopoStateArena>,
}

// SAFETY: Mutable access to `arena` is exclusively synchronized by the Acquire/Release
// `in_use` flag checked out in `toposnail_arena_new` and released in `toposnail_arena_free`.
unsafe impl Sync for SyncStaticArena {}

static STATIC_ARENA: SyncStaticArena = SyncStaticArena {
    in_use: core::sync::atomic::AtomicBool::new(false),
    arena: core::cell::UnsafeCell::new(TopoStateArena::new_const()),
};

/// Atomically checks out and initializes the static `TopoStateArena`.
///
/// Returns `NULL` if the static arena is already checked out on another thread/handle
/// (callers requiring concurrent instances should allocate a 64-byte aligned
/// `TopoStateArena` and initialize it via `toposnail_arena_reset`).
///
/// # Safety
/// The returned non-null pointer references static arena memory with
/// `size_of::<TopoStateArena>()` bytes until released via `toposnail_arena_free`.
#[no_mangle]
pub unsafe extern "C" fn toposnail_arena_new() -> *mut TopoStateArena {
    if STATIC_ARENA
        .in_use
        .compare_exchange(
            false,
            true,
            core::sync::atomic::Ordering::Acquire,
            core::sync::atomic::Ordering::Relaxed,
        )
        .is_err()
    {
        return core::ptr::null_mut();
    }
    let ptr = STATIC_ARENA.arena.get();
    (*ptr).reset(MAX_GRID_Z as u32, MAX_GRID_Y as u32, MAX_GRID_X as u32, 0.25);
    ptr
}

/// Releases the static `TopoStateArena` checkout (no-op for NULL or caller-owned buffers).
///
/// # Safety
/// `arena` may be null or must point to a valid `TopoStateArena`.
#[no_mangle]
pub unsafe extern "C" fn toposnail_arena_free(arena: *mut TopoStateArena) {
    if !arena.is_null() && core::ptr::eq(arena, STATIC_ARENA.arena.get()) {
        STATIC_ARENA
            .in_use
            .store(false, core::sync::atomic::Ordering::Release);
    }
}

/// Resets arena state and dimensions.
///
/// # Safety
/// If non-null, `arena` must point to a valid, 64-byte aligned, writable `TopoStateArena`.
#[no_mangle]
pub unsafe extern "C" fn toposnail_arena_reset(
    arena: *mut TopoStateArena,
    grid_z: u32,
    grid_y: u32,
    grid_x: u32,
    init_vol: f32,
) -> i32 {
    let a = match arena_as_mut(arena) {
        Some(ptr) => ptr,
        None => return -1,
    };
    a.reset(grid_z, grid_y, grid_x, init_vol);
    0
}

/// Returns the size of `TopoStateArena` in bytes.
#[no_mangle]
pub extern "C" fn toposnail_get_arena_size_bytes() -> usize {
    core::mem::size_of::<TopoStateArena>()
}

/// C-ABI wrapper for computing spatial MAD floor.
///
/// # Safety
/// `salience` must point to at least `total_voxels` valid f32 values, and
/// `clock_mask` (if non-null) must point to at least `total_voxels` valid u8 values.
#[no_mangle]
pub unsafe extern "C" fn compute_spatial_mad_floor_256_c(
    salience: *const f32,
    clock_mask: *const u8,
    total_voxels: usize,
) -> f32 {
    compute_spatial_mad_floor_256(salience, clock_mask, total_voxels)
}

/// Rotates 6x6 Kelvin-Mandel stiffness matrix in `f32`.
///
/// # Safety
/// `r3_in` must point to 9 f32 elements (3x3 rotation matrix).
/// `c_vti_in` must point to 36 f32 elements (6x6 stiffness matrix).
/// `c_rot_out` must point to 36 writable f32 elements (safe to alias `c_vti_in`).
/// `ortho_err_out`, if non-null, must point to 1 writable f32 disjoint from `c_rot_out`.
#[no_mangle]
pub unsafe extern "C" fn so6_rotate_stiffness_f32(
    r3_in: *const f32,
    c_vti_in: *const f32,
    c_rot_out: *mut f32,
    ortho_err_out: *mut f32,
) -> i32 {
    if !is_aligned_non_null(r3_in)
        || !is_aligned_non_null(c_vti_in)
        || !is_aligned_non_null(c_rot_out)
    {
        return -1;
    }
    if !ortho_err_out.is_null()
        && (!is_aligned_non_null(ortho_err_out) || ranges_overlap(c_rot_out, 36, ortho_err_out, 1))
    {
        return -1;
    }
    // Copy inputs by value first so exact/partial aliasing with c_rot_out is sound.
    let mut r3 = [0.0f32; 9];
    for (i, val) in r3.iter_mut().enumerate() {
        *val = *r3_in.add(i);
    }
    let mut c_vti = [0.0f32; 36];
    for (i, val) in c_vti.iter_mut().enumerate() {
        *val = *c_vti_in.add(i);
    }
    let (c_rot, err) = match so6_rotate_stiffness_f32_safe(&r3, &c_vti) {
        Some(res) => res,
        None => return -1,
    };
    for (i, &val) in c_rot.iter().enumerate() {
        *c_rot_out.add(i) = val;
    }
    if !ortho_err_out.is_null() {
        *ortho_err_out = err;
    }
    0
}

/// Rotates 6x6 Kelvin-Mandel stiffness matrix in `f64`.
///
/// # Safety
/// `r3_in` must point to at least 9 f64 values (3x3 rotation matrix).
/// `c_vti_in` (if non-null) must point to at least 36 f64 values.
/// `c_rot_out` must point to at least 36 writable f64 values (safe to alias `c_vti_in`).
/// `ortho_err_out` (if non-null) must point to 1 writable f64 disjoint from `c_rot_out`.
#[no_mangle]
pub unsafe extern "C" fn so6_rotate_stiffness_f64(
    r3_in: *const f64,
    c_vti_in: *const f64,
    c_rot_out: *mut f64,
    ortho_err_out: *mut f64,
) -> i32 {
    if !is_aligned_non_null(r3_in) || !is_aligned_non_null(c_rot_out) {
        return -1;
    }
    if (!c_vti_in.is_null() && !is_aligned_non_null(c_vti_in))
        || (!ortho_err_out.is_null()
            && (!is_aligned_non_null(ortho_err_out)
                || ranges_overlap(c_rot_out, 36, ortho_err_out, 1)))
    {
        return -1;
    }
    let mut r3 = [0.0f64; 9];
    for (i, val) in r3.iter_mut().enumerate() {
        *val = *r3_in.add(i);
    }
    let mut c_vti_buf = [0.0f64; 36];
    let c_opt = if !c_vti_in.is_null() {
        for (i, val) in c_vti_buf.iter_mut().enumerate() {
            *val = *c_vti_in.add(i);
        }
        Some(&c_vti_buf)
    } else {
        None
    };
    let (out_mat, err) = match so6_rotate_stiffness_f64_safe(&r3, c_opt) {
        Some(res) => res,
        None => return -1,
    };
    for (i, &val) in out_mat.iter().enumerate() {
        *c_rot_out.add(i) = val;
    }
    if !ortho_err_out.is_null() {
        *ortho_err_out = err;
    }
    0
}

/// Evaluates skew-symmetric bilinear triad operator in `f32`.
///
/// # Safety
/// `u`, `v`, and `out` must point to at least `dim` valid f32 values (`out` must not alias `v` or `w`).
/// `w`, if non-null, must point to at least `dim * dim * dim` valid f32 values.
#[no_mangle]
pub unsafe extern "C" fn skew_symmetric_triad_operator_f32(
    u: *const f32,
    v: *const f32,
    w: *const f32,
    dim: i32,
    out: *mut f32,
) -> f32 {
    if !is_aligned_non_null(u) || !is_aligned_non_null(v) || !is_aligned_non_null(out) || dim <= 0 {
        return 0.0;
    }
    if !w.is_null() && !is_aligned_non_null(w) {
        return 0.0;
    }
    let d = (dim as usize).min(CASCADE_DIM);
    if ranges_overlap(out, d, v, d) || (!w.is_null() && ranges_overlap(out, d, w, d * d * d)) {
        return 0.0;
    }

    let mut u_loc = [0.0f32; CASCADE_DIM];
    let mut v_loc = [0.0f32; CASCADE_DIM];
    for i in 0..d {
        u_loc[i] = *u.add(i);
        v_loc[i] = *v.add(i);
    }
    let w_opt = if !w.is_null() {
        Some(core::slice::from_raw_parts(w, d * d * d))
    } else {
        None
    };
    let mut out_loc = [0.0f32; CASCADE_DIM];
    let inner = match skew_symmetric_triad_operator_safe(
        &u_loc[..d],
        &v_loc[..d],
        w_opt,
        &mut out_loc[..d],
    ) {
        Some(val) => val,
        None => return 0.0,
    };
    for (i, &val) in out_loc.iter().enumerate().take(d) {
        *out.add(i) = val;
    }
    inner
}

/// Advances SlowFastTriadCascade on `S^{D-1}` with radial norm ULP polish.
///
/// # Safety
/// `u`, `v_in`, and `v_out` must point to at least `CASCADE_DIM` (8) valid f32 values (`v_out` may alias `v_in`).
/// `w_rec`, if non-null, must point to at least 512 valid f32 values.
/// `radial_drift_out`, if non-null, must point to 1 writable f32 disjoint from `v_out`.
#[no_mangle]
pub unsafe extern "C" fn skew_symmetric_triad_cascade_step_f32(
    u: *const f32,
    v_in: *const f32,
    w_rec: *const f32,
    k_steps: i32,
    gamma: f32,
    v_out: *mut f32,
    radial_drift_out: *mut f32,
) -> i32 {
    if !is_aligned_non_null(u)
        || !is_aligned_non_null(v_in)
        || !is_aligned_non_null(v_out)
        || !gamma.is_finite()
    {
        return -1;
    }
    if (!w_rec.is_null()
        && (!is_aligned_non_null(w_rec) || ranges_overlap(v_out, CASCADE_DIM, w_rec, CASCADE_TENSOR_LEN)))
        || (!radial_drift_out.is_null()
            && (!is_aligned_non_null(radial_drift_out)
                || ranges_overlap(v_out, CASCADE_DIM, radial_drift_out, 1)))
    {
        return -1;
    }

    let mut u_vec = [0.0f32; CASCADE_DIM];
    let mut v_vec = [0.0f32; CASCADE_DIM];
    for i in 0..CASCADE_DIM {
        u_vec[i] = *u.add(i);
        v_vec[i] = *v_in.add(i);
    }

    let mut w_buf = [0.0f32; CASCADE_TENSOR_LEN];
    let w_opt = if !w_rec.is_null() {
        for (i, slot) in w_buf.iter_mut().enumerate() {
            *slot = *w_rec.add(i);
        }
        Some(&w_buf)
    } else {
        None
    };

    let (v_res, drift) =
        match skew_symmetric_triad_cascade_step_safe(&u_vec, &v_vec, w_opt, k_steps, gamma) {
            Some(res) => res,
            None => return -1,
        };

    for (i, &vi) in v_res.iter().enumerate() {
        *v_out.add(i) = vi;
    }
    if !radial_drift_out.is_null() {
        *radial_drift_out = drift;
    }
    0
}

/// Fused element-by-element anisotropic strain energy and SO(6) Kelvin-Mandel rotor evaluation.
///
/// # Safety
/// All non-null pointers must be properly aligned, valid for their respective element counts,
/// and output buffers must be pairwise disjoint and disjoint from input buffers.
#[no_mangle]
pub unsafe extern "C" fn ebe_anisotropic_strain_and_so6_rotor_f32(
    rho: *const f32,
    disp_nodal: *const f32,
    angles: *const f32,
    c_tti_base: *const f32,
    grid_z: i32,
    grid_y: i32,
    grid_x: i32,
    u_strain_out: *mut f32,
    sigma_vm_out: *mut f32,
    force_nodal_out: *mut f32,
    so6_ortho_err_out: *mut f32,
) -> i32 {
    if !is_aligned_non_null(rho)
        || !is_aligned_non_null(disp_nodal)
        || !is_aligned_non_null(u_strain_out)
    {
        return -1;
    }
    if (!angles.is_null() && !is_aligned_non_null(angles))
        || (!c_tti_base.is_null() && !is_aligned_non_null(c_tti_base))
        || (!sigma_vm_out.is_null() && !is_aligned_non_null(sigma_vm_out))
        || (!force_nodal_out.is_null() && !is_aligned_non_null(force_nodal_out))
        || (!so6_ortho_err_out.is_null() && !is_aligned_non_null(so6_ortho_err_out))
    {
        return -1;
    }
    let (gz, gy, gx, n_vox) = match checked_grid_voxels(grid_z, grid_y, grid_x) {
        Some(dims) => dims,
        None => return -1,
    };
    let total_nodes = match (gz + 1)
        .checked_mul(gy + 1)
        .and_then(|v| v.checked_mul(gx + 1))
    {
        Some(n) => n,
        None => return -1,
    };
    let nodal_floats = match total_nodes.checked_mul(3) {
        Some(n) if checked_byte_len::<f32>(n).is_some() => n,
        _ => return -1,
    };
    let angle_floats = match n_vox.checked_mul(3) {
        Some(n) if checked_byte_len::<f32>(n).is_some() => n,
        _ => return -1,
    };

    // Defensive non-overlap check between all mutable outputs and inputs / pairwise outputs
    let mut_outputs: [(*const f32, usize); 4] = [
        (u_strain_out as *const f32, n_vox),
        (sigma_vm_out as *const f32, n_vox),
        (force_nodal_out as *const f32, nodal_floats),
        (so6_ortho_err_out as *const f32, 1),
    ];
    let inputs: [(*const f32, usize); 4] = [
        (rho, n_vox),
        (disp_nodal, nodal_floats),
        (angles, angle_floats),
        (c_tti_base, 36),
    ];
    for (i, &(op, olen)) in mut_outputs.iter().enumerate() {
        if op.is_null() {
            continue;
        }
        for &(ip, ilen) in &inputs {
            if ranges_overlap(op, olen, ip, ilen) {
                return -1;
            }
        }
        for &(op2, olen2) in &mut_outputs[(i + 1)..] {
            if ranges_overlap(op, olen, op2, olen2) {
                return -1;
            }
        }
    }

    let rho_slice = core::slice::from_raw_parts(rho, n_vox);
    let disp_slice = core::slice::from_raw_parts(disp_nodal, nodal_floats);
    let angles_opt = if !angles.is_null() {
        Some(core::slice::from_raw_parts(angles, angle_floats))
    } else {
        None
    };
    let mut c_base_buf = [0.0f32; 36];
    let c_opt = if !c_tti_base.is_null() {
        for (i, slot) in c_base_buf.iter_mut().enumerate() {
            *slot = *c_tti_base.add(i);
        }
        Some(&c_base_buf)
    } else {
        None
    };

    let u_out_slice = core::slice::from_raw_parts_mut(u_strain_out, n_vox);
    let vm_opt = if !sigma_vm_out.is_null() {
        Some(core::slice::from_raw_parts_mut(sigma_vm_out, n_vox))
    } else {
        None
    };
    let force_opt = if !force_nodal_out.is_null() {
        Some(core::slice::from_raw_parts_mut(force_nodal_out, nodal_floats))
    } else {
        None
    };

    match ebe_anisotropic_strain_and_so6_rotor_safe(
        rho_slice,
        disp_slice,
        angles_opt,
        c_opt,
        gz,
        gy,
        gx,
        u_out_slice,
        vm_opt,
        force_opt,
    ) {
        Ok(max_ortho_err) => {
            if !so6_ortho_err_out.is_null() {
                *so6_ortho_err_out = max_ortho_err;
            }
            0
        }
        Err(rc) => rc,
    }
}

/// Beltrami exterior-curl and 3-point discrete Morse checkerboard shielding filter.
///
/// # Safety
/// All non-null pointers must be properly aligned, valid for their element counts,
/// and output buffers (`salience_out`, `mad_floor_out`, `checkerboard_mask_out`)
/// must be pairwise disjoint and disjoint from all input buffers.
#[no_mangle]
pub unsafe extern "C" fn beltrami_morse_checkerboard_shield_f32(
    u_strain: *const f32,
    load_dir: *const f32,
    m_clock: *const u8,
    m_koz: *const u8,
    m_washout: *const u8,
    grid_z: i32,
    grid_y: i32,
    grid_x: i32,
    salience_out: *mut f32,
    mad_floor_out: *mut f32,
    checkerboard_mask_out: *mut u8,
) -> i32 {
    if !is_aligned_non_null(u_strain) || !is_aligned_non_null(salience_out) {
        return -1;
    }
    if (!load_dir.is_null() && !is_aligned_non_null(load_dir))
        || (!mad_floor_out.is_null() && !is_aligned_non_null(mad_floor_out))
    {
        return -1;
    }
    let (gz, gy, gx, total_vox) = match checked_grid_voxels(grid_z, grid_y, grid_x) {
        Some(dims) => dims,
        None => return -1,
    };

    // Defensive non-overlap check (full byte range, catches partial overlaps too)
    let sal_bytes = match checked_byte_len::<f32>(total_vox) {
        Some(b) => b,
        None => return -1,
    };
    let out_ranges: [(*const u8, usize); 3] = [
        (salience_out as *const u8, sal_bytes),
        (mad_floor_out as *const u8, core::mem::size_of::<f32>()),
        (checkerboard_mask_out as *const u8, total_vox),
    ];
    let in_ranges: [(*const u8, usize); 5] = [
        (u_strain as *const u8, sal_bytes),
        (load_dir as *const u8, 3 * core::mem::size_of::<f32>()),
        (m_clock, total_vox),
        (m_koz, total_vox),
        (m_washout, total_vox),
    ];
    for (i, &(op, olen)) in out_ranges.iter().enumerate() {
        if op.is_null() {
            continue;
        }
        for &(ip, ilen) in &in_ranges {
            if ranges_overlap(op, olen, ip, ilen) {
                return -1;
            }
        }
        for &(op2, olen2) in &out_ranges[(i + 1)..] {
            if ranges_overlap(op, olen, op2, olen2) {
                return -1;
            }
        }
    }

    let u_slice = core::slice::from_raw_parts(u_strain, total_vox);
    let ld_buf = if !load_dir.is_null() {
        Some([*load_dir, *load_dir.add(1), *load_dir.add(2)])
    } else {
        None
    };
    let clock_opt = if !m_clock.is_null() {
        Some(core::slice::from_raw_parts(m_clock, total_vox))
    } else {
        None
    };
    let koz_opt = if !m_koz.is_null() {
        Some(core::slice::from_raw_parts(m_koz, total_vox))
    } else {
        None
    };
    let wash_opt = if !m_washout.is_null() {
        Some(core::slice::from_raw_parts(m_washout, total_vox))
    } else {
        None
    };
    let sal_slice = core::slice::from_raw_parts_mut(salience_out, total_vox);
    let cb_opt = if !checkerboard_mask_out.is_null() {
        Some(core::slice::from_raw_parts_mut(
            checkerboard_mask_out,
            total_vox,
        ))
    } else {
        None
    };

    match beltrami_morse_checkerboard_shield_safe(
        u_slice,
        ld_buf.as_ref(),
        clock_opt,
        koz_opt,
        wash_opt,
        gz,
        gy,
        gx,
        sal_slice,
        cb_opt,
    ) {
        Ok((floor, _cb_count, _strut_count)) => {
            if !mad_floor_out.is_null() {
                *mad_floor_out = floor;
            }
            0
        }
        Err(rc) => rc,
    }
}

/// Measure-preserving donor prune and sensitivity update.
///
/// # Safety
/// All non-null pointers must be properly aligned and valid for their element counts.
/// `rho_out` may alias `rho_in` identically (in-place), but must not partially overlap
/// `rho_in` or overlap any other input/output buffer.
#[no_mangle]
pub unsafe extern "C" fn measure_preserving_donor_prune_and_triad_f32(
    rho_in: *const f32,
    u_strain: *const f32,
    salience: *const f32,
    mad_floor: f32,
    m_solid: *const u8,
    m_koz: *const u8,
    grid_z: i32,
    grid_y: i32,
    grid_x: i32,
    vol_target: f32,
    simp_penalty: f32,
    rho_out: *mut f32,
    actual_vol_out: *mut f32,
    binary_crispness_out: *mut f32,
) -> i32 {
    if !is_aligned_non_null(rho_in)
        || !is_aligned_non_null(rho_out)
        || !mad_floor.is_finite()
        || !vol_target.is_finite()
        || !simp_penalty.is_finite()
    {
        return -1;
    }
    if (!u_strain.is_null() && !is_aligned_non_null(u_strain))
        || (!salience.is_null() && !is_aligned_non_null(salience))
        || (!actual_vol_out.is_null() && !is_aligned_non_null(actual_vol_out))
        || (!binary_crispness_out.is_null() && !is_aligned_non_null(binary_crispness_out))
    {
        return -1;
    }
    let (_gz, _gy, _gx, total_vox) = match checked_grid_voxels(grid_z, grid_y, grid_x) {
        Some(dims) => dims,
        None => return -1,
    };
    if total_vox > TOTAL_VOXELS {
        return -2;
    }

    let is_in_place = core::ptr::eq(rho_in, rho_out as *const f32);
    // Reject partial overlap between rho_in and rho_out
    if !is_in_place && ranges_overlap(rho_in, total_vox, rho_out, total_vox) {
        return -1;
    }

    let vox_bytes = total_vox * core::mem::size_of::<f32>();
    let out_ranges: [(*const u8, usize); 3] = [
        (rho_out as *const u8, vox_bytes),
        (actual_vol_out as *const u8, core::mem::size_of::<f32>()),
        (
            binary_crispness_out as *const u8,
            core::mem::size_of::<f32>(),
        ),
    ];
    let other_inputs: [(*const u8, usize); 4] = [
        (u_strain as *const u8, vox_bytes),
        (salience as *const u8, vox_bytes),
        (m_solid, total_vox),
        (m_koz, total_vox),
    ];
    for (i, &(op, olen)) in out_ranges.iter().enumerate() {
        if op.is_null() {
            continue;
        }
        for &(ip, ilen) in &other_inputs {
            if ranges_overlap(op, olen, ip, ilen) {
                return -1;
            }
        }
        for &(op2, olen2) in &out_ranges[(i + 1)..] {
            if ranges_overlap(op, olen, op2, olen2) {
                return -1;
            }
        }
    }
    // Also prevent scalar outputs from aliasing rho_in
    if ranges_overlap(actual_vol_out, 1, rho_in, total_vox)
        || ranges_overlap(binary_crispness_out, 1, rho_in, total_vox)
    {
        return -1;
    }

    let u_opt = if !u_strain.is_null() {
        Some(core::slice::from_raw_parts(u_strain, total_vox))
    } else {
        None
    };
    let sal_opt = if !salience.is_null() {
        Some(core::slice::from_raw_parts(salience, total_vox))
    } else {
        None
    };
    let solid_opt = if !m_solid.is_null() {
        Some(core::slice::from_raw_parts(m_solid, total_vox))
    } else {
        None
    };
    let koz_opt = if !m_koz.is_null() {
        Some(core::slice::from_raw_parts(m_koz, total_vox))
    } else {
        None
    };

    let res = if is_in_place {
        let rho_io = core::slice::from_raw_parts_mut(rho_out, total_vox);
        measure_preserving_donor_prune_in_place_safe(
            rho_io,
            u_opt,
            sal_opt,
            mad_floor,
            solid_opt,
            koz_opt,
            total_vox,
            vol_target,
            simp_penalty,
        )
    } else {
        let rho_in_slice = core::slice::from_raw_parts(rho_in, total_vox);
        let rho_out_slice = core::slice::from_raw_parts_mut(rho_out, total_vox);
        measure_preserving_donor_prune_safe(
            rho_in_slice,
            u_opt,
            sal_opt,
            mad_floor,
            solid_opt,
            koz_opt,
            total_vox,
            vol_target,
            simp_penalty,
            rho_out_slice,
        )
    };

    match res {
        Ok((actual_vol, binary_crispness)) => {
            if !actual_vol_out.is_null() {
                *actual_vol_out = actual_vol;
            }
            if !binary_crispness_out.is_null() {
                *binary_crispness_out = binary_crispness;
            }
            0
        }
        Err(rc) => rc,
    }
}

/// Advances one iteration of the topology optimization loop.
///
/// # Safety
/// If non-null, `arena` must point to a valid, 64-byte aligned, initialized `TopoStateArena`.
#[no_mangle]
pub unsafe extern "C" fn toposnail_step_iter(
    arena: *mut TopoStateArena,
    vol_target: f32,
    simp_penalty: f32,
    filter_radius: f32,
    dt: f32,
) -> f32 {
    let arena = core::hint::black_box(arena);
    let vol_target = core::hint::black_box(vol_target);
    let simp_penalty = core::hint::black_box(simp_penalty);
    let filter_radius = core::hint::black_box(filter_radius);
    let dt = core::hint::black_box(dt);

    let a = match arena_as_mut(arena) {
        Some(ptr) => ptr,
        None => return -1.0,
    };
    core::hint::black_box(step_iter_safe(a, vol_target, simp_penalty, filter_radius, dt))
}

// --- Unit Tests & Verification ---

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arena_size_and_alignment() {
        assert_eq!(
            core::mem::size_of::<TopoStateArena>(),
            1_472_448,
            "TopoStateArena must be exactly 1,472,448 bytes"
        );
        assert_eq!(
            core::mem::align_of::<TopoStateArena>(),
            64,
            "TopoStateArena must be aligned to 64 bytes"
        );
    }

    #[test]
    fn test_so6_kelvin_rotor() {
        let r_id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut m6_id = [0.0f32; 36];
        build_so6_kelvin_rotor(&r_id, &mut m6_id);
        let err_id = check_so6_orthogonality(&m6_id);
        assert!(err_id <= 1e-7, "SO(6) rotor error at identity: {}", err_id);

        let theta = 30.0f32.to_radians();
        // Use the crate's deterministic #![no_std] trig (f64 polynomial -> f32) instead of
        // host f32::cos/f32::sin, which Miri intentionally perturbs by several random ULPs.
        let ct = fast_cos(theta);
        let st = fast_sin(theta);
        let r_rot = [ct, 0.0, st, 0.0, 1.0, 0.0, -st, 0.0, ct];
        let mut m6 = [0.0f32; 36];
        build_so6_kelvin_rotor(&r_rot, &mut m6);
        let err = check_so6_orthogonality(&m6);
        assert!(err <= 1e-6, "SO(6) rotor error: {}", err);

        let mut c_rot = [0.0f32; 36];
        rotate_stiffness_6x6(&m6, &C_TTI_BASE_DEFAULT, &mut c_rot);
        let tr_base: f32 = (0..6).map(|i| C_TTI_BASE_DEFAULT[i * 6 + i]).sum();
        let tr_rot: f32 = (0..6).map(|i| c_rot[i * 6 + i]).sum();
        let tr_diff = abs_f32(tr_rot - tr_base);
        assert!(tr_diff <= 1e-5, "Trace conservation error: {}", tr_diff);

        let theta_f64 = 30.0f64.to_radians();
        let ct_raw = theta_f64.cos();
        let st_raw = theta_f64.sin();
        // Renormalize (cos, sin) onto S^1 so host libm ULP jitter under Miri cannot
        // contaminate the input SO(3) rotation's orthogonality.
        let inv_r_f64 = 1.0 / (ct_raw * ct_raw + st_raw * st_raw).sqrt();
        let ct_f64 = ct_raw * inv_r_f64;
        let st_f64 = st_raw * inv_r_f64;
        let r_f64 = [ct_f64, 0.0, st_f64, 0.0, 1.0, 0.0, -st_f64, 0.0, ct_f64];
        let mut m6_f64 = [0.0f64; 36];
        build_so6_kelvin_rotor_f64(&r_f64, &mut m6_f64);
        let err_f64 = check_so6_orthogonality_f64(&m6_f64);
        assert!(
            err_f64 <= 1.14e-13,
            "SO(6) rotor double-precision error {} > 1.14e-13",
            err_f64
        );
    }

    #[test]
    fn test_mad_floor_256() {
        let mut salience = std::vec![0.0f32; TOTAL_VOXELS];
        for (i, val) in salience.iter_mut().enumerate() {
            *val = ((i * 37) % 100) as f32 / 100.0;
        }
        let floor = unsafe {
            compute_spatial_mad_floor_256(salience.as_ptr(), core::ptr::null(), TOTAL_VOXELS)
        };
        assert!(floor > 0.0, "MAD floor must be positive");
    }

    #[test]
    fn test_spherical_cascade_drift() {
        let v_in = [0.35355339f32; CASCADE_DIM];
        let u = [0.35355339f32; CASCADE_DIM];
        let mut v_out = [0.0f32; CASCADE_DIM];
        let mut drift = -1.0f32;

        unsafe {
            skew_symmetric_triad_cascade_step_f32(
                u.as_ptr(),
                v_in.as_ptr(),
                core::ptr::null(),
                16,
                0.05,
                v_out.as_mut_ptr(),
                &mut drift,
            );
        }
        assert_eq!(
            drift, 0.0f32,
            "Cascade radial drift must be exactly 0.000e+00"
        );
    }

    static TEST_STATIC_ARENA_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn test_step_iter_lifecycle() {
        let _guard = TEST_STATIC_ARENA_LOCK.lock().unwrap();
        let dim = if cfg!(miri) { 3 } else { 8 };
        unsafe {
            let arena = toposnail_arena_new();
            assert!(!arena.is_null());
            toposnail_arena_reset(arena, dim, dim, dim, 0.25);
            let comp = toposnail_step_iter(arena, 0.25, 3.0, 1.5, 1.0);
            assert!(comp >= 0.0);
            assert_eq!((*arena).iteration, 1);
            toposnail_arena_free(arena);
        }
    }

    #[test]
    fn test_ulp_polish_zero_preservation() {
        let mut v = [0.0f32; CASCADE_DIM];
        v[0] = 0.6f32;
        v[1] = 0.8f32;
        exact_sphere_norm_ulp_polish(&mut v, 1.0f32);
        for (i, &vi) in v.iter().enumerate().skip(2) {
            assert_eq!(vi, 0.0f32, "Zero coordinate {} was perturbed!", i);
        }
    }

    #[test]
    fn test_static_arena_checkout_thread_safety() {
        let _guard = TEST_STATIC_ARENA_LOCK.lock().unwrap();
        unsafe {
            let p1 = toposnail_arena_new();
            assert!(!p1.is_null(), "First static arena checkout must succeed");
            // Concurrent checkout from another thread must fail closed (NULL) rather than data-racing
            let concurrent_null = std::thread::spawn(|| toposnail_arena_new().is_null())
                .join()
                .expect("worker thread panicked");
            assert!(
                concurrent_null,
                "Concurrent static arena checkout must return NULL while in use"
            );
            toposnail_arena_free(p1);
            // After release, checkout succeeds again
            let p3 = toposnail_arena_new();
            assert!(!p3.is_null(), "Checkout must succeed after toposnail_arena_free");
            assert_eq!(p1, p3);
            toposnail_arena_free(p3);
        }
    }

    #[test]
    fn test_fast_sqrt_quad_simd() {
        assert_eq!(fast_sqrt(0.0), 0.0);
        assert_eq!(fast_sqrt(-1.0), 0.0);
        assert_eq!(fast_sqrt(4.0), 2.0);
        assert_eq!(fast_sqrt(16.0), 4.0);
        assert!(fast_sqrt(f32::INFINITY).is_infinite());
        let subnormal = f32::from_bits(0x0000_0100);
        assert!(fast_sqrt(subnormal) > 0.0);
    }

    #[test]
    fn test_ffi_null_nan_bounds_and_simd_sum() {
        let vals: [f32; 19] = core::array::from_fn(|i| (i as f32) * 0.5 + 0.25);
        let expected: f32 = vals.iter().sum();
        assert!((sum_f32_simd(&vals) - expected).abs() < 1e-5);

        unsafe {
            assert_eq!(
                toposnail_arena_reset(core::ptr::null_mut(), 8, 8, 8, 0.25),
                -1
            );
            assert_eq!(
                toposnail_step_iter(core::ptr::null_mut(), 0.25, 3.0, 1.5, 1.0),
                -1.0
            );

            let bad_r = [f32::NAN; 9];
            let mut out_c = [0.0f32; 36];
            assert_eq!(
                so6_rotate_stiffness_f32(
                    bad_r.as_ptr(),
                    C_TTI_BASE_DEFAULT.as_ptr(),
                    out_c.as_mut_ptr(),
                    core::ptr::null_mut()
                ),
                -1
            );

            let dummy = [0.25f32; 8];
            let mut dummy_out = [0.0f32; 8];
            assert_eq!(
                measure_preserving_donor_prune_and_triad_f32(
                    dummy.as_ptr(),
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
                    dummy_out.as_mut_ptr(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -2
            );

            let layout = std::alloc::Layout::new::<TopoStateArena>();
            let arena = std::alloc::alloc_zeroed(layout) as *mut TopoStateArena;
            assert!(!arena.is_null());
            assert_eq!((arena as usize) % 64, 0);
            toposnail_arena_reset(arena, 4, 4, 4, 0.25);
            (*arena).recurrent_weights[1] = 0.25;
            (*arena).recurrent_weights[8] = -0.25;
            let comp = toposnail_step_iter(arena, 0.25, 3.0, 1.5, 1.0);
            assert!(comp.is_finite() && comp >= 0.0);
            assert_eq!((*arena).cascade_radial_drift, 0.0);
            assert_eq!((*arena).iteration, 1);
            std::alloc::dealloc(arena as *mut u8, layout);
        }
    }
}
