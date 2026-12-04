//! Pure `#![forbid(unsafe_code)]` computational and state-machine core for `toposnail_rs`.
//!
//! Encodes the machine-checked invariants from `formalization/OcclusionTriad.lean`:
//! - Theorems 2.1–2.4 & 2.6: Skew-symmetric bilinear triad operator and unrolled
//!   SlowFastTriadCascade spherical retraction on $S^7$ with exact Step-0 homotopy
//!   and ULP-polished radial invariance.
//! - Theorem 2.5 & 2.7: $\mathrm{SO}(6)$ Kelvin-Mandel stiffness rotors (row/column
//!   orthonormality, elastic strain energy conservation, SPD coercivity, trace
//!   conservation) and 3-point Discrete Morse + Beltrami exterior-curl checkerboard
//!   shielding.
//! - Theorem 2.11: Static 64-byte aligned `TopoStateArena` (`1,472,448 B < 1.5 MB`).

#![forbid(unsafe_code)]

use crate::simd::{fast_sqrt, fast_sqrt_f64, sum_f32_simd};

// --- Dimensions & Constants ---
pub const MAX_GRID_Z: usize = 32;
pub const MAX_GRID_Y: usize = 24;
pub const MAX_GRID_X: usize = 24;
pub const TOTAL_VOXELS: usize = MAX_GRID_Z * MAX_GRID_Y * MAX_GRID_X; // 18,432
pub const TOTAL_NODES: usize = (MAX_GRID_Z + 1) * (MAX_GRID_Y + 1) * (MAX_GRID_X + 1); // 20,625
pub const NODAL_PAD_FLOATS: usize = 61_888; // 61,888 * 4 = 247,552 bytes (aligned)
pub const ANGLES_FLOATS: usize = TOTAL_VOXELS * 3; // 55,296 * 4 = 221,184 bytes
pub const RING_CAPACITY: usize = 4;
pub const RING_FLOATS: usize = TOTAL_VOXELS * RING_CAPACITY; // 73,728 * 4 = 294,912 bytes
pub const CASCADE_DIM: usize = 8;
pub const RECURRENT_WEIGHTS_DIM: usize = CASCADE_DIM * CASCADE_DIM; // 64
pub const CASCADE_TENSOR_LEN: usize = CASCADE_DIM * CASCADE_DIM * CASCADE_DIM; // 512

pub const RHO_MIN: f32 = 1.0e-3;
pub const SIMP_P: f32 = 3.0;

/// Base VTI/TTI Elastic Tensor (Kelvin-Mandel basis, 6x6, normalized).
/// Basis order: `(sigma_11, sigma_22, sigma_33, sqrt(2)*sigma_23, sqrt(2)*sigma_13, sqrt(2)*sigma_12)`.
pub static C_TTI_BASE_DEFAULT: [f32; 36] = [
    12.0, 4.0, 3.5, 0.0, 0.0, 0.0, //
    4.0, 12.0, 3.5, 0.0, 0.0, 0.0, //
    3.5, 3.5, 10.0, 0.0, 0.0, 0.0, //
    0.0, 0.0, 0.0, 3.8, 0.0, 0.0, //
    0.0, 0.0, 0.0, 0.0, 3.8, 0.0, //
    0.0, 0.0, 0.0, 0.0, 0.0, 4.0,
];

/// Exactly `1,472,448` bytes static 64-byte aligned arena struct (`< 1.5 MB` SRAM footprint).
/// Zero heap allocations during `step_iter_safe()`.
#[repr(C, align(64))]
pub struct TopoStateArena {
    pub rho: [f32; TOTAL_VOXELS],                        // 73,728 bytes
    pub u_strain: [f32; TOTAL_VOXELS],                   // 73,728 bytes
    pub sigma_vm: [f32; TOTAL_VOXELS],                   // 73,728 bytes
    pub salience_map: [f32; TOTAL_VOXELS],               // 73,728 bytes
    pub sensitivity: [f32; TOTAL_VOXELS],                // 73,728 bytes
    pub principal_angles: [f32; ANGLES_FLOATS],          // 221,184 bytes
    pub ring_buffer: [f32; RING_FLOATS],                 // 294,912 bytes
    pub disp_nodal: [f32; NODAL_PAD_FLOATS],             // 247,552 bytes
    pub force_nodal: [f32; NODAL_PAD_FLOATS],            // 247,552 bytes
    pub m_clock: [u8; TOTAL_VOXELS],                     // 18,432 bytes
    pub m_koz: [u8; TOTAL_VOXELS],                       // 18,432 bytes
    pub m_washout: [u8; TOTAL_VOXELS],                   // 18,432 bytes
    pub m_solid: [u8; TOTAL_VOXELS],                     // 18,432 bytes
    pub m_fixed: [u8; TOTAL_VOXELS],                     // 18,432 bytes
    pub cascade_registers: [f32; CASCADE_DIM],           // 32 bytes
    pub recurrent_weights: [f32; RECURRENT_WEIGHTS_DIM], // 256 bytes
    pub grid_z: u32,                                     // 4 bytes
    pub grid_y: u32,                                     // 4 bytes
    pub grid_x: u32,                                     // 4 bytes
    pub total_voxels: u32,                               // 4 bytes
    pub total_nodes: u32,                                // 4 bytes
    pub ring_head: u32,                                  // 4 bytes
    pub ring_count: u32,                                 // 4 bytes
    pub iteration: u32,                                  // 4 bytes
    pub vol_fraction: f32,                               // 4 bytes
    pub compliance: f32,                                 // 4 bytes
    pub equilibrium_residual: f32,                       // 4 bytes
    pub mad_floor: f32,                                  // 4 bytes
    pub so6_ortho_error: f32,                            // 4 bytes
    pub cascade_radial_drift: f32,                       // 4 bytes
    pub morse_strut_count: u32,                          // 4 bytes
    pub checkerboard_count: u32,                         // 4 bytes
    pub _padding: [u8; 96],                              // 96 bytes (pads to 1,472,448 bytes)
}

const _: () = assert!(core::mem::size_of::<TopoStateArena>() == 1_472_448);
const _: () = assert!(core::mem::align_of::<TopoStateArena>() == 64);

impl TopoStateArena {
    pub const fn new_const() -> Self {
        Self {
            rho: [0.25f32; TOTAL_VOXELS],
            u_strain: [0.0f32; TOTAL_VOXELS],
            sigma_vm: [0.0f32; TOTAL_VOXELS],
            salience_map: [0.0f32; TOTAL_VOXELS],
            sensitivity: [0.0f32; TOTAL_VOXELS],
            principal_angles: [0.0f32; ANGLES_FLOATS],
            ring_buffer: [0.0f32; RING_FLOATS],
            disp_nodal: [0.0f32; NODAL_PAD_FLOATS],
            force_nodal: [0.0f32; NODAL_PAD_FLOATS],
            m_clock: [0u8; TOTAL_VOXELS],
            m_koz: [0u8; TOTAL_VOXELS],
            m_washout: [0u8; TOTAL_VOXELS],
            m_solid: [0u8; TOTAL_VOXELS],
            m_fixed: [0u8; TOTAL_VOXELS],
            cascade_registers: [0.35355339f32; CASCADE_DIM], // norm = 1.0 (8 * (1/sqrt(8))^2 = 1.0)
            recurrent_weights: [0.0f32; RECURRENT_WEIGHTS_DIM],
            grid_z: MAX_GRID_Z as u32,
            grid_y: MAX_GRID_Y as u32,
            grid_x: MAX_GRID_X as u32,
            total_voxels: TOTAL_VOXELS as u32,
            total_nodes: TOTAL_NODES as u32,
            ring_head: 0,
            ring_count: 0,
            iteration: 0,
            vol_fraction: 0.25f32,
            compliance: 0.0f32,
            equilibrium_residual: 0.0f32,
            mad_floor: 0.0f32,
            so6_ortho_error: 0.0f32,
            cascade_radial_drift: 0.0f32,
            morse_strut_count: 0,
            checkerboard_count: 0,
            _padding: [0u8; 96],
        }
    }

    pub fn reset(&mut self, z: u32, y: u32, x: u32, init_vol: f32) {
        let gz = if z == 0 || z as usize > MAX_GRID_Z {
            MAX_GRID_Z as u32
        } else {
            z
        };
        let gy = if y == 0 || y as usize > MAX_GRID_Y {
            MAX_GRID_Y as u32
        } else {
            y
        };
        let gx = if x == 0 || x as usize > MAX_GRID_X {
            MAX_GRID_X as u32
        } else {
            x
        };
        self.grid_z = gz;
        self.grid_y = gy;
        self.grid_x = gx;
        let vox = gz * gy * gx;
        self.total_voxels = vox;
        self.total_nodes = (gz + 1) * (gy + 1) * (gx + 1);
        let v_init = if !init_vol.is_finite() || init_vol <= 0.0 || init_vol > 1.0 {
            0.25f32
        } else {
            init_vol
        };
        self.vol_fraction = v_init;

        let vox_u = vox as usize;
        self.rho[..vox_u].fill(v_init);
        self.u_strain[..vox_u].fill(0.0);
        self.sigma_vm[..vox_u].fill(0.0);
        self.salience_map[..vox_u].fill(0.0);
        self.sensitivity[..vox_u].fill(0.0);
        self.m_clock[..vox_u].fill(0);
        self.m_koz[..vox_u].fill(0);
        self.m_washout[..vox_u].fill(0);
        self.m_solid[..vox_u].fill(0);
        self.m_fixed[..vox_u].fill(0);
        self.principal_angles[..(vox_u * 3)].fill(0.0);
        let nodal_len = self.total_nodes as usize * 3;
        self.disp_nodal[..nodal_len].fill(0.0);
        self.force_nodal[..nodal_len].fill(0.0);
        self.cascade_registers.fill(0.35355339f32);
        self.recurrent_weights.fill(0.0);
        self.ring_head = 0;
        self.ring_count = 0;
        self.iteration = 0;
        self.compliance = 0.0;
        self.equilibrium_residual = 0.0;
        self.mad_floor = 0.0;
        self.so6_ortho_error = 0.0;
        self.cascade_radial_drift = 0.0;
        self.morse_strut_count = 0;
        self.checkerboard_count = 0;
    }
}

// --- IEEE-754 Safe Math Helpers for #![no_std] ---

#[inline(always)]
pub fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[inline(always)]
pub fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline(always)]
pub fn fast_ln(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x <= 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let (x_norm, sub_exp) = if x < f32::from_bits(0x0080_0000) {
        (x * 8_388_608.0f32, -23i32)
    } else {
        (x, 0i32)
    };
    let bits = x_norm.to_bits();
    let mut exp = ((bits >> 23) as i32) - 127 + sub_exp;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000) as f64;
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m = 2.0
        * y
        * (1.0
            + y2 * (1.0 / 3.0
                + y2 * (1.0 / 5.0
                    + y2 * (1.0 / 7.0 + y2 * (1.0 / 9.0 + y2 * (1.0 / 11.0))))));
    ((exp as f64) * core::f64::consts::LN_2 + ln_m) as f32
}

#[inline(always)]
pub fn fast_cos(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    const TWO_PI: f64 = core::f64::consts::TAU;
    const FRAC_PI_2: f64 = core::f64::consts::FRAC_PI_2;
    let mut rem = (x as f64) % TWO_PI;
    if rem < 0.0 {
        rem += TWO_PI;
    }
    let q = (rem / FRAC_PI_2) as i32;
    let t = rem - (q as f64) * FRAC_PI_2;
    let t2 = t * t;
    let s = t
        * (1.0
            - t2 * (1.0 / 6.0
                - t2 * (1.0 / 120.0
                    - t2 * (1.0 / 5040.0 - t2 * (1.0 / 362880.0 - t2 / 39916800.0)))));
    let c = 1.0
        - t2 * (0.5
            - t2 * (1.0 / 24.0
                - t2 * (1.0 / 720.0
                    - t2 * (1.0 / 40320.0 - t2 * (1.0 / 3628800.0 - t2 / 479001600.0)))));
    let res = match q & 3 {
        0 => c,
        1 => -s,
        2 => -c,
        _ => s,
    };
    res as f32
}

#[inline(always)]
pub fn fast_sin(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    const TWO_PI: f64 = core::f64::consts::TAU;
    const FRAC_PI_2: f64 = core::f64::consts::FRAC_PI_2;
    let mut rem = (x as f64) % TWO_PI;
    if rem < 0.0 {
        rem += TWO_PI;
    }
    let q = (rem / FRAC_PI_2) as i32;
    let t = rem - (q as f64) * FRAC_PI_2;
    let t2 = t * t;
    let s = t
        * (1.0
            - t2 * (1.0 / 6.0
                - t2 * (1.0 / 120.0
                    - t2 * (1.0 / 5040.0 - t2 * (1.0 / 362880.0 - t2 / 39916800.0)))));
    let c = 1.0
        - t2 * (0.5
            - t2 * (1.0 / 24.0
                - t2 * (1.0 / 720.0
                    - t2 * (1.0 / 40320.0 - t2 * (1.0 / 3628800.0 - t2 / 479001600.0)))));
    let res = match q & 3 {
        0 => s,
        1 => c,
        2 => -s,
        _ => -c,
    };
    res as f32
}

#[inline(always)]
pub fn ulp_add(f: f32, delta: i32) -> f32 {
    if f.is_nan() || f.is_infinite() {
        return f;
    }
    let bits = f.to_bits();
    let is_neg = (bits & 0x8000_0000) != 0;
    let mag = (bits & 0x7fff_ffff) as i64;
    let signed_mag = if is_neg { -mag } else { mag };
    let new_signed = signed_mag + delta as i64;
    if new_signed >= 0 {
        f32::from_bits(new_signed as u32)
    } else {
        f32::from_bits(((-new_signed) as u32) | 0x8000_0000)
    }
}

#[inline(always)]
pub fn checked_grid_voxels(
    grid_z: i32,
    grid_y: i32,
    grid_x: i32,
) -> Option<(usize, usize, usize, usize)> {
    if grid_z <= 0 || grid_y <= 0 || grid_x <= 0 {
        return None;
    }
    let gz = grid_z as usize;
    let gy = grid_y as usize;
    let gx = grid_x as usize;
    let total = gz.checked_mul(gy)?.checked_mul(gx)?;
    if total == 0 || total > (isize::MAX as usize) / core::mem::size_of::<f32>() {
        return None;
    }
    Some((gz, gy, gx, total))
}

// --- SO(6) Kelvin-Mandel Rotor & Stiffness Rotation (Theorem 2.7) ---

/// Builds the 6x6 orthogonal Kelvin-Mandel rotor `M(R)` in `SO(6)` from a 3x3 rotation matrix `R` in `SO(3)`.
/// Matches `OcclusionTriad.lean` Theorem 2.7.
#[inline]
pub fn build_so6_kelvin_rotor(r3: &[f32; 9], m6_out: &mut [f32; 36]) {
    let r11 = r3[0];
    let r12 = r3[1];
    let r13 = r3[2];
    let r21 = r3[3];
    let r22 = r3[4];
    let r23 = r3[5];
    let r31 = r3[6];
    let r32 = r3[7];
    let r33 = r3[8];

    let s2 = core::f32::consts::SQRT_2;

    // Row 0
    m6_out[0] = r11 * r11;
    m6_out[1] = r12 * r12;
    m6_out[2] = r13 * r13;
    m6_out[3] = s2 * r12 * r13;
    m6_out[4] = s2 * r11 * r13;
    m6_out[5] = s2 * r11 * r12;

    // Row 1
    m6_out[6] = r21 * r21;
    m6_out[7] = r22 * r22;
    m6_out[8] = r23 * r23;
    m6_out[9] = s2 * r22 * r23;
    m6_out[10] = s2 * r21 * r23;
    m6_out[11] = s2 * r21 * r22;

    // Row 2
    m6_out[12] = r31 * r31;
    m6_out[13] = r32 * r32;
    m6_out[14] = r33 * r33;
    m6_out[15] = s2 * r32 * r33;
    m6_out[16] = s2 * r31 * r33;
    m6_out[17] = s2 * r31 * r32;

    // Row 3
    m6_out[18] = s2 * r21 * r31;
    m6_out[19] = s2 * r22 * r32;
    m6_out[20] = s2 * r23 * r33;
    m6_out[21] = r22 * r33 + r23 * r32;
    m6_out[22] = r21 * r33 + r23 * r31;
    m6_out[23] = r21 * r32 + r22 * r31;

    // Row 4
    m6_out[24] = s2 * r11 * r31;
    m6_out[25] = s2 * r12 * r32;
    m6_out[26] = s2 * r13 * r33;
    m6_out[27] = r12 * r33 + r13 * r32;
    m6_out[28] = r11 * r33 + r13 * r31;
    m6_out[29] = r11 * r32 + r12 * r31;

    // Row 5
    m6_out[30] = s2 * r11 * r21;
    m6_out[31] = s2 * r12 * r22;
    m6_out[32] = s2 * r13 * r23;
    m6_out[33] = r12 * r23 + r13 * r22;
    m6_out[34] = r11 * r23 + r13 * r21;
    m6_out[35] = r11 * r22 + r12 * r21;
}

/// Rotates 6x6 symmetric stiffness tensor `C_rot = M * C_base * M^T` in `SO(6)`.
#[inline]
pub fn rotate_stiffness_6x6(m6: &[f32; 36], c_base: &[f32; 36], c_out: &mut [f32; 36]) {
    let mut temp = [0.0f32; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0f32;
            for k in 0..6 {
                sum += m6[i * 6 + k] * c_base[k * 6 + j];
            }
            temp[i * 6 + j] = sum;
        }
    }
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0f32;
            for k in 0..6 {
                sum += temp[i * 6 + k] * m6[j * 6 + k];
            }
            c_out[i * 6 + j] = sum;
        }
    }
}

/// Computes max absolute deviation from identity: `max |M^T * M - I_6|`.
#[inline]
pub fn check_so6_orthogonality(m6: &[f32; 36]) -> f32 {
    let mut max_err = 0.0f32;
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0f32;
            for k in 0..6 {
                sum += m6[k * 6 + i] * m6[k * 6 + j];
            }
            let target = if i == j { 1.0f32 } else { 0.0f32 };
            let err = abs_f32(sum - target);
            if err > max_err {
                max_err = err;
            }
        }
    }
    max_err
}

/// Safe `f32` SO(6) stiffness rotation returning `(C_rot, ortho_err)`.
#[inline]
pub fn so6_rotate_stiffness_f32_safe(
    r3: &[f32; 9],
    c_vti: &[f32; 36],
) -> Option<([f32; 36], f32)> {
    if !r3.iter().all(|v| v.is_finite()) || !c_vti.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut m6 = [0.0f32; 36];
    build_so6_kelvin_rotor(r3, &mut m6);
    let mut c_rot = [0.0f32; 36];
    rotate_stiffness_6x6(&m6, c_vti, &mut c_rot);
    let err = check_so6_orthogonality(&m6);
    Some((c_rot, err))
}

/// Builds the 6x6 orthogonal Kelvin-Mandel rotor `M(R)` in `SO(6)` in `f64` precision.
#[inline]
pub fn build_so6_kelvin_rotor_f64(r3: &[f64; 9], m6_out: &mut [f64; 36]) {
    let r11 = r3[0];
    let r12 = r3[1];
    let r13 = r3[2];
    let r21 = r3[3];
    let r22 = r3[4];
    let r23 = r3[5];
    let r31 = r3[6];
    let r32 = r3[7];
    let r33 = r3[8];

    let s2 = core::f64::consts::SQRT_2;

    // Row 0
    m6_out[0] = r11 * r11;
    m6_out[1] = r12 * r12;
    m6_out[2] = r13 * r13;
    m6_out[3] = s2 * r12 * r13;
    m6_out[4] = s2 * r11 * r13;
    m6_out[5] = s2 * r11 * r12;

    // Row 1
    m6_out[6] = r21 * r21;
    m6_out[7] = r22 * r22;
    m6_out[8] = r23 * r23;
    m6_out[9] = s2 * r22 * r23;
    m6_out[10] = s2 * r21 * r23;
    m6_out[11] = s2 * r21 * r22;

    // Row 2
    m6_out[12] = r31 * r31;
    m6_out[13] = r32 * r32;
    m6_out[14] = r33 * r33;
    m6_out[15] = s2 * r32 * r33;
    m6_out[16] = s2 * r31 * r33;
    m6_out[17] = s2 * r31 * r32;

    // Row 3
    m6_out[18] = s2 * r21 * r31;
    m6_out[19] = s2 * r22 * r32;
    m6_out[20] = s2 * r23 * r33;
    m6_out[21] = r22 * r33 + r23 * r32;
    m6_out[22] = r21 * r33 + r23 * r31;
    m6_out[23] = r21 * r32 + r22 * r31;

    // Row 4
    m6_out[24] = s2 * r11 * r31;
    m6_out[25] = s2 * r12 * r32;
    m6_out[26] = s2 * r13 * r33;
    m6_out[27] = r12 * r33 + r13 * r32;
    m6_out[28] = r11 * r33 + r13 * r31;
    m6_out[29] = r11 * r32 + r12 * r31;

    // Row 5
    m6_out[30] = s2 * r11 * r21;
    m6_out[31] = s2 * r12 * r22;
    m6_out[32] = s2 * r13 * r23;
    m6_out[33] = r12 * r23 + r13 * r22;
    m6_out[34] = r11 * r23 + r13 * r21;
    m6_out[35] = r11 * r22 + r12 * r21;
}

/// Rotates 6x6 symmetric stiffness tensor `C_rot = M * C_base * M^T` in `f64` precision.
#[inline]
pub fn rotate_stiffness_6x6_f64(m6: &[f64; 36], c_base: &[f64; 36], c_out: &mut [f64; 36]) {
    let mut temp = [0.0f64; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0f64;
            for k in 0..6 {
                sum += m6[i * 6 + k] * c_base[k * 6 + j];
            }
            temp[i * 6 + j] = sum;
        }
    }
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0f64;
            for k in 0..6 {
                sum += temp[i * 6 + k] * m6[j * 6 + k];
            }
            c_out[i * 6 + j] = sum;
        }
    }
}

/// Computes max absolute deviation from identity in `f64`: `max |M^T * M - I_6|`.
#[inline]
pub fn check_so6_orthogonality_f64(m6: &[f64; 36]) -> f64 {
    let mut max_err = 0.0f64;
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0f64;
            for k in 0..6 {
                sum += m6[k * 6 + i] * m6[k * 6 + j];
            }
            let target = if i == j { 1.0f64 } else { 0.0f64 };
            let err = abs_f64(sum - target);
            if err > max_err {
                max_err = err;
            }
        }
    }
    max_err
}

/// Safe `f64` SO(6) stiffness rotation returning `(C_rot_or_M, ortho_err)`.
/// If `c_vti` is `None`, returns the 6x6 rotor `M` directly.
#[inline]
pub fn so6_rotate_stiffness_f64_safe(
    r3: &[f64; 9],
    c_vti: Option<&[f64; 36]>,
) -> Option<([f64; 36], f64)> {
    if !r3.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut m6 = [0.0f64; 36];
    build_so6_kelvin_rotor_f64(r3, &mut m6);
    let out = match c_vti {
        Some(c) => {
            if !c.iter().all(|v| v.is_finite()) {
                return None;
            }
            let mut c_rot = [0.0f64; 36];
            rotate_stiffness_6x6_f64(&m6, c, &mut c_rot);
            c_rot
        }
        None => m6,
    };
    let err = check_so6_orthogonality_f64(&m6);
    Some((out, err))
}

// --- Deterministic 256-Sample Strided Stack MAD Floor Algorithm ---

#[inline]
fn sort_256(arr: &mut [f32; 256]) {
    let gaps = [132, 57, 23, 10, 4, 1];
    for &gap in &gaps {
        for i in gap..256 {
            let temp = arr[i];
            let mut j = i;
            while j >= gap && arr[j - gap] > temp {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = temp;
        }
    }
}

/// Safe 256-sample strided stack MAD floor (`median + 5.5 * 1.4826 * MAD`).
#[inline]
pub fn compute_spatial_mad_floor_256_safe(salience: &[f32], clock_mask: Option<&[u8]>) -> f32 {
    let total_voxels = salience.len();
    if total_voxels == 0 {
        return 0.0;
    }
    let mask = clock_mask.filter(|m| m.len() >= total_voxels);
    let mut samples = [0.0f32; 256];
    for (idx, sample) in samples.iter_mut().enumerate() {
        let p_idx = (idx * 64) % total_voxels;
        let raw_s = if let Some(cm) = mask {
            if cm[p_idx] != 0 {
                0.0
            } else {
                salience[p_idx]
            }
        } else {
            salience[p_idx]
        };
        *sample = if raw_s.is_finite() { raw_s } else { 0.0 };
    }
    sort_256(&mut samples);
    let med_val = 0.5f32 * (samples[127] + samples[128]);

    let mut devs = [0.0f32; 256];
    for (dev, &sample) in devs.iter_mut().zip(samples.iter()) {
        *dev = abs_f32(sample - med_val);
    }
    sort_256(&mut devs);
    let mad_val = 0.5f32 * (devs[127] + devs[128]);
    med_val + (5.5f32 * 1.4826f32) * mad_val
}

// --- Skew-Symmetric Bilinear Triad & SlowFastTriadCascade (Theorems 2.1-2.4, 2.6) ---

#[inline(always)]
pub fn eval_norm_sq(v: &[f32; CASCADE_DIM]) -> f32 {
    let mut s = 0.0f32;
    for &x in v {
        s += x * x;
    }
    s
}

/// Exact IEEE-754 float32 radial norm ULP polish on non-zero coordinates.
pub fn exact_sphere_norm_ulp_polish(v: &mut [f32; CASCADE_DIM], target_sq: f32) {
    let mut cur_sq = eval_norm_sq(v);
    let mut best_err = abs_f32(cur_sq - target_sq);
    if best_err == 0.0 || !target_sq.is_finite() || !cur_sq.is_finite() {
        return;
    }

    // Pass 1: Coordinate-wise ULP refinement on non-zero entries first
    for _iter in 0..4 {
        let mut improved = false;
        for k in 0..CASCADE_DIM {
            let vk = v[k];
            if abs_f32(vk) <= 1e-12 {
                continue;
            }
            let vk_sq = vk * vk;
            for step in -4..=4 {
                if step == 0 {
                    continue;
                }
                let cand = ulp_add(vk, step);
                let approx_err = abs_f32((cur_sq - vk_sq + cand * cand) - target_sq);
                if approx_err <= best_err + 1e-6 {
                    let old_vk = v[k];
                    v[k] = cand;
                    let cand_sq = eval_norm_sq(v);
                    let err = abs_f32(cand_sq - target_sq);
                    if err < best_err {
                        best_err = err;
                        cur_sq = cand_sq;
                        improved = true;
                        if best_err == 0.0 {
                            return;
                        }
                    } else {
                        v[k] = old_vk;
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }

    // Pass 2: 2-coordinate ULP refinement
    if best_err > 0.0 {
        let mut best_pair: Option<(usize, f32, usize, f32)> = None;
        for k1 in 0..CASCADE_DIM {
            let orig_vk1 = v[k1];
            if abs_f32(orig_vk1) <= 1e-12 {
                continue;
            }
            for k2 in (k1 + 1)..CASCADE_DIM {
                let orig_vk2 = v[k2];
                if abs_f32(orig_vk2) <= 1e-12 {
                    continue;
                }
                let base_pair_sq = orig_vk1 * orig_vk1 + orig_vk2 * orig_vk2;
                for step1 in -4..=4 {
                    let c1 = ulp_add(orig_vk1, step1);
                    let c1_sq = c1 * c1;
                    v[k1] = c1;
                    for step2 in -4..=4 {
                        if step1 == 0 && step2 == 0 {
                            continue;
                        }
                        let c2 = ulp_add(orig_vk2, step2);
                        let approx_err =
                            abs_f32((cur_sq - base_pair_sq + c1_sq + c2 * c2) - target_sq);
                        if approx_err <= best_err + 1e-6 {
                            v[k2] = c2;
                            let cand_sq = eval_norm_sq(v);
                            let err = abs_f32(cand_sq - target_sq);
                            if err < best_err {
                                best_err = err;
                                if best_err == 0.0 {
                                    return;
                                }
                                best_pair = Some((k1, c1, k2, c2));
                            }
                        }
                    }
                }
                v[k1] = orig_vk1;
                v[k2] = orig_vk2;
            }
        }

        // Pass 2b: Outward analytical residual root polish on non-zero coordinates only
        if best_err > 0.0 {
            let mut best_delta = f32::MAX;
            'outer: for radius in 0..=64i32 {
                let steps: [i32; 2] = if radius == 0 {
                    [0, 0]
                } else {
                    [-radius, radius]
                };
                let n_steps = if radius == 0 { 1 } else { 2 };
                for &step1 in &steps[..n_steps] {
                    for k1 in 0..CASCADE_DIM {
                        let orig_vk1 = v[k1];
                        if abs_f32(orig_vk1) <= 1e-12 {
                            continue;
                        }
                        let c1 = ulp_add(orig_vk1, step1);
                        v[k1] = c1;
                        let sq_with_c1 = eval_norm_sq(v);
                        for k2 in 0..CASCADE_DIM {
                            if k1 == k2 {
                                continue;
                            }
                            let orig_vk2 = v[k2];
                            if abs_f32(orig_vk2) <= 1e-12 {
                                continue;
                            }
                            let other_sq = sq_with_c1 - orig_vk2 * orig_vk2;
                            let res = target_sq - other_sq;
                            if res >= 0.0 {
                                let sgn = if orig_vk2 >= 0.0 { 1.0f32 } else { -1.0f32 };
                                let base2 = sgn * fast_sqrt(res);
                                if abs_f32(base2 - orig_vk2) <= 1e-3 {
                                    for step2 in -4..=4 {
                                        let c2 = ulp_add(base2, step2);
                                        let delta =
                                            abs_f32(c1 - orig_vk1) + abs_f32(c2 - orig_vk2);
                                        v[k2] = c2;
                                        let cand_sq = eval_norm_sq(v);
                                        let err = abs_f32(cand_sq - target_sq);
                                        if err < best_err
                                            || (err == best_err && err == 0.0 && delta < best_delta)
                                        {
                                            best_err = err;
                                            best_delta = delta;
                                            best_pair = Some((k1, c1, k2, c2));
                                        }
                                    }
                                    v[k2] = orig_vk2;
                                }
                            }
                        }
                        v[k1] = orig_vk1;
                    }
                    if best_err == 0.0 {
                        break 'outer;
                    }
                }
            }
        }

        if let Some((k1, c1, k2, c2)) = best_pair {
            v[k1] = c1;
            v[k2] = c2;
        }
    }
}

/// Evaluates the skew-symmetric bilinear triad operator `B_W(u, v)` in `R^d` (`1 <= d <= CASCADE_DIM`).
///
/// When `w` is `None`, uses the exact skew-symmetric cyclic bilinear coupling
/// `B(u, v)_k = 0.5 * ((u_k + u_{k+1}) * v_{k+1} - (u_k + u_{k-1}) * v_{k-1})`,
/// which reduces to `c * (v_{k+1} - v_{k-1})` for uniform `u_k = c` and satisfies
/// Theorem 2.3 (`<v, B(u, v)> = 0`) for *all* non-uniform `u` and `v`.
pub fn skew_symmetric_triad_operator_safe(
    u: &[f32],
    v: &[f32],
    w: Option<&[f32]>,
    out: &mut [f32],
) -> Option<f32> {
    let d = u.len();
    if d == 0 || d > CASCADE_DIM || v.len() < d || out.len() < d {
        return None;
    }
    if !u[..d].iter().all(|x| x.is_finite()) || !v[..d].iter().all(|x| x.is_finite()) {
        return None;
    }
    let mut b_uv = [0.0f32; CASCADE_DIM];

    if let Some(w_slice) = w {
        let need = d * d * d;
        if w_slice.len() < need || !w_slice[..need].iter().all(|x| x.is_finite()) {
            return None;
        }
        for (k, b_val) in b_uv.iter_mut().enumerate().take(d) {
            let mut sum_k = 0.0f32;
            for (i, &ui) in u.iter().enumerate().take(d) {
                for (j, &vj) in v.iter().enumerate().take(d) {
                    let w_ijk = w_slice[i * (d * d) + j * d + k];
                    let w_ikj = w_slice[i * (d * d) + k * d + j];
                    sum_k += ui * vj * (w_ijk - w_ikj);
                }
            }
            *b_val = sum_k;
        }
    } else {
        for (k, b_val) in b_uv.iter_mut().enumerate().take(d) {
            let j1 = (k + 1) % d;
            let j2 = (k + d - 1) % d;
            // Exact skew-symmetric cyclic coupling: <v, B(u, v)> = 0 for arbitrary u, v.
            let c_fwd = 0.5f32 * (u[k] + u[j1]);
            let c_bwd = 0.5f32 * (u[k] + u[j2]);
            *b_val = c_fwd * v[j1] - c_bwd * v[j2];
        }
    }

    out[..d].copy_from_slice(&b_uv[..d]);

    let mut inner = 0.0f32;
    for (k, &b_val) in b_uv.iter().enumerate().take(d) {
        inner += v[k] * b_val;
    }
    Some(inner)
}

/// Safe SlowFastTriadCascade spherical retraction on `S^7` with exact Step-0 homotopy
/// and final IEEE-754 float32 ULP polish (Theorems 2.3, 2.4, 2.6).
pub fn skew_symmetric_triad_cascade_step_safe(
    u: &[f32; CASCADE_DIM],
    v_in: &[f32; CASCADE_DIM],
    w_rec: Option<&[f32; CASCADE_TENSOR_LEN]>,
    k_steps: i32,
    gamma: f32,
) -> Option<([f32; CASCADE_DIM], f32)> {
    if !gamma.is_finite()
        || !u.iter().all(|x| x.is_finite())
        || !v_in.iter().all(|x| x.is_finite())
    {
        return None;
    }
    if let Some(w) = w_rec {
        if !w.iter().all(|x| x.is_finite()) {
            return None;
        }
    }
    let steps = match k_steps {
        1 | 4 | 8 | 16 => k_steps as usize,
        s if s <= 0 => 1,
        s => (s as usize).min(16),
    };

    let mut v = *v_in;
    let target_sq = eval_norm_sq(&v);
    if !target_sq.is_finite() {
        return None;
    }
    if target_sq == 0.0 {
        return Some(([0.0f32; CASCADE_DIM], 0.0));
    }

    // Theorem 2.4 & 2.6b: Exact Step-0 homotopy when gamma == 0.0 (zero perturbation).
    if gamma == 0.0 {
        return Some((v, 0.0));
    }

    let r0 = fast_sqrt(target_sq);
    let mut moved = false;

    for _step in 0..steps {
        let mut b_uv = [0.0f32; CASCADE_DIM];
        if let Some(w) = w_rec {
            for (k, b_val) in b_uv.iter_mut().enumerate() {
                let mut sum_k = 0.0f32;
                for (i, &ui) in u.iter().enumerate() {
                    if ui == 0.0 {
                        continue;
                    }
                    for (j, &vj) in v.iter().enumerate() {
                        let w_ijk = w[i * 64 + j * 8 + k];
                        let w_ikj = w[i * 64 + k * 8 + j];
                        sum_k += ui * vj * (w_ijk - w_ikj);
                    }
                }
                *b_val = sum_k;
            }
        } else {
            for (k, b_val) in b_uv.iter_mut().enumerate() {
                let j1 = (k + 1) % CASCADE_DIM;
                let j2 = (k + CASCADE_DIM - 1) % CASCADE_DIM;
                let c_fwd = 0.5f32 * (u[k] + u[j1]);
                let c_bwd = 0.5f32 * (u[k] + u[j2]);
                *b_val = c_fwd * v[j1] - c_bwd * v[j2];
            }
        }

        // Exact Step-0 homotopy when tangent vector vanishes (e.g. W = 0 or u = 0).
        if b_uv.iter().all(|&x| x == 0.0) {
            continue;
        }
        moved = true;

        // 2-pass Kahan/Parlett tangent projection: <v, delta_v> = 0 (Theorem 2.3)
        let v_norm_sq = eval_norm_sq(&v);
        if v_norm_sq > 1e-30 && b_uv.iter().all(|x| x.is_finite()) {
            for _ in 0..2 {
                let mut inner = 0.0f32;
                for k in 0..CASCADE_DIM {
                    inner += v[k] * b_uv[k];
                }
                if !inner.is_finite() {
                    break;
                }
                let proj = inner / v_norm_sq;
                for k in 0..CASCADE_DIM {
                    b_uv[k] -= proj * v[k];
                }
            }
        }

        // Tangent update & spherical retraction (with f64 fallback if intermediate overflows f32)
        let mut v_upd = [0.0f32; CASCADE_DIM];
        let mut all_finite = true;
        for k in 0..CASCADE_DIM {
            let cand = v[k] + gamma * b_uv[k];
            if !cand.is_finite() {
                all_finite = false;
            }
            v_upd[k] = cand;
        }

        let upd_sq = if all_finite {
            eval_norm_sq(&v_upd)
        } else {
            f32::INFINITY
        };

        if upd_sq.is_finite() && upd_sq > 1e-30 {
            let r_upd = fast_sqrt(upd_sq);
            let scale = r0 / r_upd;
            for k in 0..CASCADE_DIM {
                v[k] = v_upd[k] * scale;
            }
        } else {
            // Safe f64 fallback to avoid NaN/Inf on extreme tangent magnitudes
            let mut v_upd64 = [0.0f64; CASCADE_DIM];
            let mut sq64 = 0.0f64;
            for k in 0..CASCADE_DIM {
                let b_val = if b_uv[k].is_finite() {
                    b_uv[k] as f64
                } else {
                    0.0
                };
                let c = (v[k] as f64) + (gamma as f64) * b_val;
                v_upd64[k] = c;
                sq64 += c * c;
            }
            if sq64.is_finite() && sq64 > 1e-300 {
                let scale64 = (r0 as f64) / fast_sqrt_f64(sq64);
                for k in 0..CASCADE_DIM {
                    v[k] = (v_upd64[k] * scale64) as f32;
                }
            }
        }
    }

    if moved {
        exact_sphere_norm_ulp_polish(&mut v, target_sq);
    }

    let final_sq = eval_norm_sq(&v);
    let drift = abs_f32(final_sq - target_sq);
    Some((v, drift))
}

// --- Fused EBE Anisotropic Strain & SO(6) Rotor Safe Kernel ---

/// Safe element-by-element anisotropic strain energy, von Mises stress, and SO(6) rotor kernel.
#[allow(clippy::too_many_arguments)]
pub fn ebe_anisotropic_strain_and_so6_rotor_safe(
    rho: &[f32],
    disp_nodal: &[f32],
    angles: Option<&[f32]>,
    c_tti_base: Option<&[f32; 36]>,
    gz: usize,
    gy: usize,
    gx: usize,
    u_strain_out: &mut [f32],
    mut sigma_vm_out: Option<&mut [f32]>,
    mut force_nodal_out: Option<&mut [f32]>,
) -> Result<f32, i32> {
    let n_vox = gz.checked_mul(gy).and_then(|v| v.checked_mul(gx)).ok_or(-1)?;
    let total_nodes = (gz + 1)
        .checked_mul(gy + 1)
        .and_then(|v| v.checked_mul(gx + 1))
        .ok_or(-1)?;
    let nodal_floats = total_nodes.checked_mul(3).ok_or(-1)?;
    let angle_floats = n_vox.checked_mul(3).ok_or(-1)?;

    if n_vox == 0
        || rho.len() < n_vox
        || u_strain_out.len() < n_vox
        || disp_nodal.len() < nodal_floats
    {
        return Err(-1);
    }
    if let Some(ang) = angles {
        if ang.len() < angle_floats {
            return Err(-1);
        }
    }
    if let Some(ref vm) = sigma_vm_out {
        if vm.len() < n_vox {
            return Err(-1);
        }
    }
    if let Some(ref f) = force_nodal_out {
        if f.len() < nodal_floats {
            return Err(-1);
        }
    }

    let base_c = match c_tti_base {
        Some(c) => {
            if !c.iter().all(|v| v.is_finite()) {
                return Err(-1);
            }
            *c
        }
        None => C_TTI_BASE_DEFAULT,
    };

    if let Some(ref mut f) = force_nodal_out {
        f[..nodal_floats].fill(0.0);
    }

    let rho = &rho[..n_vox];
    let disp_nodal = &disp_nodal[..nodal_floats];
    let u_strain_out = &mut u_strain_out[..n_vox];
    let active_angles = angles.and_then(|ang| {
        let s = &ang[..angle_floats];
        if s.iter().any(|&v| v != 0.0) {
            Some(s)
        } else {
            None
        }
    });

    let slice_stride = (gy + 1) * (gx + 1);
    let row_stride = gx + 1;
    let row_floats = row_stride * 3;

    let mut max_ortho_err = 0.0f32;
    let mut checked_ortho = false;
    let mut c_rot = base_c;
    let mut m6 = [0.0f32; 36];

    for z in 0..gz {
        let z_slice = z * slice_stride;
        let z_next_slice = (z + 1) * slice_stride;
        let z_elem_offset = z * gy * gx;

        for y in 0..gy {
            let n0_base_y = (z_slice + y * row_stride) * 3;
            let n3_base_y = n0_base_y + row_floats;
            let n4_base_y = (z_next_slice + y * row_stride) * 3;
            let n7_base_y = n4_base_y + row_floats;
            let y_elem_offset = z_elem_offset + y * gx;

            let r0 = &disp_nodal[n0_base_y..n0_base_y + row_floats];
            let r3 = &disp_nodal[n3_base_y..n3_base_y + row_floats];
            let r4 = &disp_nodal[n4_base_y..n4_base_y + row_floats];
            let r7 = &disp_nodal[n7_base_y..n7_base_y + row_floats];

            let rho_row = &rho[y_elem_offset..y_elem_offset + gx];
            let u_row = &mut u_strain_out[y_elem_offset..y_elem_offset + gx];

            for x in 0..gx {
                let e = y_elem_offset + x;
                let rho_e = rho_row[x];
                let rho_pen = RHO_MIN + (1.0 - RHO_MIN) * (rho_e * rho_e * rho_e);

                let c_ref: &[f32; 36] = if let Some(ang) = active_angles {
                    let phi = ang[e * 3];
                    let theta = ang[e * 3 + 1];
                    let psi = ang[e * 3 + 2];

                    if phi != 0.0 || theta != 0.0 || psi != 0.0 {
                        let cp = fast_cos(phi);
                        let sp = fast_sin(phi);
                        let ct = fast_cos(theta);
                        let st = fast_sin(theta);
                        let cs = fast_cos(psi);
                        let ss = fast_sin(psi);

                        let r3_mat = [
                            cp * ct,
                            cp * st * ss - sp * cs,
                            cp * st * cs + sp * ss,
                            sp * ct,
                            sp * st * ss + cp * cs,
                            sp * st * cs - cp * ss,
                            -st,
                            ct * ss,
                            ct * cs,
                        ];
                        build_so6_kelvin_rotor(&r3_mat, &mut m6);
                        rotate_stiffness_6x6(&m6, &base_c, &mut c_rot);

                        if !checked_ortho {
                            let err = check_so6_orthogonality(&m6);
                            if err > max_ortho_err {
                                max_ortho_err = err;
                            }
                            checked_ortho = true;
                        }
                        &c_rot
                    } else {
                        &base_c
                    }
                } else {
                    &base_c
                };

                let x3 = x * 3;
                let p01 = &r0[x3..x3 + 6];
                let p32 = &r3[x3..x3 + 6];
                let p45 = &r4[x3..x3 + 6];
                let p76 = &r7[x3..x3 + 6];

                let u0_d = p01[0];
                let v0_d = p01[1];
                let w0_d = p01[2];

                let u1_d = p01[3];
                let v1_d = p01[4];
                let w1_d = p01[5];

                let u3_d = p32[0];
                let v3_d = p32[1];
                let w3_d = p32[2];

                let u2_d = p32[3];
                let v2_d = p32[4];
                let w2_d = p32[5];

                let u4_d = p45[0];
                let v4_d = p45[1];
                let w4_d = p45[2];

                let u5_d = p45[3];
                let v5_d = p45[4];
                let w5_d = p45[5];

                let u7_d = p76[0];
                let v7_d = p76[1];
                let w7_d = p76[2];

                let u6_d = p76[3];
                let v6_d = p76[4];
                let w6_d = p76[5];

                let eps_xx =
                    0.25 * ((u1_d - u0_d) + (u2_d - u3_d) + (u5_d - u4_d) + (u6_d - u7_d));
                let eps_yy =
                    0.25 * ((v3_d - v0_d) + (v2_d - v1_d) + (v7_d - v4_d) + (v6_d - v5_d));
                let eps_zz =
                    0.25 * ((w4_d - w0_d) + (w5_d - w1_d) + (w6_d - w2_d) + (w7_d - w3_d));

                let gam_yz = 0.25 * ((w3_d - w0_d) + (w2_d - w1_d) + (w7_d - w4_d) + (w6_d - w5_d))
                    + 0.25 * ((v4_d - v0_d) + (v5_d - v1_d) + (v6_d - v2_d) + (v7_d - v3_d));
                let gam_xz = 0.25 * ((w4_d - w0_d) + (w5_d - w1_d) + (w6_d - w2_d) + (w7_d - w3_d))
                    + 0.25 * ((u4_d - u0_d) + (u5_d - u1_d) + (u6_d - u2_d) + (u7_d - u3_d));
                let gam_xy = 0.25 * ((v1_d - v0_d) + (v2_d - v3_d) + (v5_d - v4_d) + (v6_d - v7_d))
                    + 0.25 * ((u3_d - u0_d) + (u2_d - u1_d) + (u7_d - u4_d) + (u6_d - u5_d));

                let s2 = core::f32::consts::SQRT_2;
                let eps_km = [
                    eps_xx,
                    eps_yy,
                    eps_zz,
                    s2 * 0.5 * gam_yz,
                    s2 * 0.5 * gam_xz,
                    s2 * 0.5 * gam_xy,
                ];

                let mut sig_km = [0.0f32; 6];
                for (i, sig_val) in sig_km.iter_mut().enumerate() {
                    let r = i * 6;
                    *sig_val = c_ref[r] * eps_km[0]
                        + c_ref[r + 1] * eps_km[1]
                        + c_ref[r + 2] * eps_km[2]
                        + c_ref[r + 3] * eps_km[3]
                        + c_ref[r + 4] * eps_km[4]
                        + c_ref[r + 5] * eps_km[5];
                }

                let u0 = 0.5
                    * (eps_km[0] * sig_km[0]
                        + eps_km[1] * sig_km[1]
                        + eps_km[2] * sig_km[2]
                        + eps_km[3] * sig_km[3]
                        + eps_km[4] * sig_km[4]
                        + eps_km[5] * sig_km[5]);
                let u_pen = rho_pen * u0.max(0.0);
                u_row[x] = u_pen;

                if let Some(ref mut vm_slice) = sigma_vm_out {
                    let s11 = sig_km[0];
                    let s22 = sig_km[1];
                    let s33 = sig_km[2];
                    let s23 = sig_km[3] / s2;
                    let s13 = sig_km[4] / s2;
                    let s12 = sig_km[5] / s2;

                    let s_diff = (s11 - s22) * (s11 - s22)
                        + (s22 - s33) * (s22 - s33)
                        + (s33 - s11) * (s33 - s11);
                    let s_shear = 6.0 * (s23 * s23 + s13 * s13 + s12 * s12);
                    vm_slice[e] = fast_sqrt(0.5 * (s_diff + s_shear));
                }
            }
        }
    }

    Ok(max_ortho_err)
}

// --- 3-Point Discrete Morse & Beltrami Exterior-Curl Shield (Theorems 2.5 & 2.7) ---

/// 1D 3-point discrete Morse impulse product: `(cur - prev) * (cur - next)`.
/// Strictly positive iff `cur` is a strict local extremum (Theorem 2.7d–f).
#[inline(always)]
pub fn morse_impulse_1d(prev: f32, cur: f32, next: f32) -> f32 {
    (cur - prev) * (cur - next)
}

/// 1D 3-point discrete Morse gate classification and filtered output for Michell truss shielding:
/// rejects monotone ramps (`I_morse <= 0`), exact flat step plateaus (`I_morse == 0`), and
/// damped step plateaus (`I_morse > 0` where `next` remains on the stepped side of `prev` closer
/// to `cur` than to `prev`), while shielding isolated thin-strut spikes at 100% amplitude.
#[inline]
pub fn morse_1d_shield_sample(prev: f32, cur: f32, next: f32) -> (bool, f32, f32) {
    let dm = cur - prev;
    let dp = cur - next;
    let imp = dm * dp;
    if imp <= 0.0 {
        return (false, imp, cur);
    }
    let same_dir = (next - prev) * dm > 0.0;
    let step_diff = abs_f32(next - cur);
    let return_diff = abs_f32(next - prev);
    if same_dir && step_diff < return_diff {
        // Damped step plateau: reject as step rather than isolated spike
        return (false, imp, cur);
    }
    // Isolated spike: recover 3-point Laplacian amplitude
    let lap = 0.5f32 * (dm + dp);
    (true, imp, lap)
}

/// Safe 3D Beltrami exterior-curl salience & 3-point discrete Morse checkerboard shield.
/// Returns `Ok((mad_floor, checkerboard_count, morse_strut_count))`.
#[allow(clippy::too_many_arguments)]
pub fn beltrami_morse_checkerboard_shield_safe(
    u_strain: &[f32],
    load_dir: Option<&[f32; 3]>,
    m_clock: Option<&[u8]>,
    m_koz: Option<&[u8]>,
    m_washout: Option<&[u8]>,
    gz: usize,
    gy: usize,
    gx: usize,
    salience_out: &mut [f32],
    mut checkerboard_mask_out: Option<&mut [u8]>,
) -> Result<(f32, u32, u32), i32> {
    let total_vox = gz.checked_mul(gy).and_then(|v| v.checked_mul(gx)).ok_or(-1)?;
    if total_vox == 0 || u_strain.len() < total_vox || salience_out.len() < total_vox {
        return Err(-1);
    }
    if let Some(cm) = m_clock {
        if cm.len() < total_vox {
            return Err(-1);
        }
    }
    if let Some(km) = m_koz {
        if km.len() < total_vox {
            return Err(-1);
        }
    }
    if let Some(wm) = m_washout {
        if wm.len() < total_vox {
            return Err(-1);
        }
    }
    if let Some(ref cb) = checkerboard_mask_out {
        if cb.len() < total_vox {
            return Err(-1);
        }
    }

    let (nx, ny, nz) = match load_dir {
        Some(&[x, y, z]) => {
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(-1);
            }
            let len = fast_sqrt(x * x + y * y + z * z);
            if len > 1e-12 {
                (x / len, y / len, z / len)
            } else {
                (0.0, 0.0, 1.0)
            }
        }
        None => (0.0, 0.0, 1.0),
    };

    let u_strain = &u_strain[..total_vox];
    let salience_out = &mut salience_out[..total_vox];
    let active_clock = m_clock.filter(|m| m[..total_vox].iter().any(|&b| b != 0));
    let active_koz = m_koz.filter(|m| m[..total_vox].iter().any(|&b| b != 0));
    let active_wash = m_washout.filter(|m| m[..total_vox].iter().any(|&b| b != 0));
    let has_any_mask = active_clock.is_some() || active_koz.is_some() || active_wash.is_some();
    let slice_stride = gy * gx;

    let get_u = |iz: usize, iy: usize, ix: usize| -> f32 {
        let cz = iz.min(gz - 1);
        let cy = iy.min(gy - 1);
        let cx = ix.min(gx - 1);
        u_strain[cz * slice_stride + cy * gx + cx]
    };

    let mut cb_count = 0u32;
    let mut strut_count = 0u32;

    for z in 0..gz {
        let is_z_interior = z > 0 && z < gz - 1;
        let z_slice = z * slice_stride;

        for y in 0..gy {
            let is_zy_interior = is_z_interior && y > 0 && y < gy - 1;
            let y_row = z_slice + y * gx;

            if is_zy_interior && !has_any_mask && gx > 2 {
                // Fast interior row slice: eliminates per-voxel bounds checks and enables vectorization
                let u_c = &u_strain[y_row..y_row + gx];
                let u_ym_r = &u_strain[y_row - gx..y_row];
                let u_yp_r = &u_strain[y_row + gx..y_row + 2 * gx];
                let u_zm_r = &u_strain[y_row - slice_stride..y_row - slice_stride + gx];
                let u_zp_r = &u_strain[y_row + slice_stride..y_row + slice_stride + gx];
                let sal_r = &mut salience_out[y_row..y_row + gx];

                // x = 0 boundary
                {
                    let uc = u_c[0];
                    let gx_val = u_c[1] - uc;
                    let gy_val = 0.5 * (u_yp_r[0] - u_ym_r[0]);
                    let gz_val = 0.5 * (u_zp_r[0] - u_zm_r[0]);
                    let sx = gy_val * nz - gz_val * ny;
                    let sy = gz_val * nx - gx_val * nz;
                    let sz = gx_val * ny - gy_val * nx;
                    sal_r[0] = fast_sqrt(sx * sx + sy * sy + sz * sz);
                    if let Some(ref mut cb) = checkerboard_mask_out {
                        cb[y_row] = 0;
                    }
                }

                // Interior x in 1..gx-1
                for x in 1..(gx - 1) {
                    let uc = u_c[x];
                    let u_xm = u_c[x - 1];
                    let u_xp = u_c[x + 1];
                    let u_ym = u_ym_r[x];
                    let u_yp = u_yp_r[x];
                    let u_zm = u_zm_r[x];
                    let u_zp = u_zp_r[x];

                    let gx_val = 0.5 * (u_xp - u_xm);
                    let gy_val = 0.5 * (u_yp - u_ym);
                    let gz_val = 0.5 * (u_zp - u_zm);

                    let sx = gy_val * nz - gz_val * ny;
                    let sy = gz_val * nx - gx_val * nz;
                    let sz = gx_val * ny - gy_val * nx;
                    let mut sal = fast_sqrt(sx * sx + sy * sy + sz * sz);

                    let imp_x = morse_impulse_1d(u_xm, uc, u_xp);
                    let imp_y = morse_impulse_1d(u_ym, uc, u_yp);
                    let imp_z = morse_impulse_1d(u_zm, uc, u_zp);

                    let mut is_checkerboard = false;
                    if imp_x > 0.0 && imp_y > 0.0 && imp_z > 0.0 {
                        is_checkerboard = true;
                        cb_count += 1;
                        sal = 0.0;
                    } else if (imp_x > 0.0 || imp_y > 0.0 || imp_z > 0.0) && sal > 1e-6 {
                        strut_count += 1;
                    }

                    sal_r[x] = sal;
                    if let Some(ref mut cb) = checkerboard_mask_out {
                        cb[y_row + x] = if is_checkerboard { 1 } else { 0 };
                    }
                }

                // x = gx - 1 boundary
                {
                    let xl = gx - 1;
                    let uc = u_c[xl];
                    let gx_val = uc - u_c[xl - 1];
                    let gy_val = 0.5 * (u_yp_r[xl] - u_ym_r[xl]);
                    let gz_val = 0.5 * (u_zp_r[xl] - u_zm_r[xl]);
                    let sx = gy_val * nz - gz_val * ny;
                    let sy = gz_val * nx - gx_val * nz;
                    let sz = gx_val * ny - gy_val * nx;
                    sal_r[xl] = fast_sqrt(sx * sx + sy * sy + sz * sz);
                    if let Some(ref mut cb) = checkerboard_mask_out {
                        cb[y_row + xl] = 0;
                    }
                }
                continue;
            }

            for x in 0..gx {
                let e = y_row + x;

                if has_any_mask {
                    let is_masked = active_clock.is_some_and(|m| m[e] != 0)
                        || active_koz.is_some_and(|m| m[e] != 0)
                        || active_wash.is_some_and(|m| m[e] != 0);

                    if is_masked {
                        salience_out[e] = 0.0;
                        if let Some(ref mut cb) = checkerboard_mask_out {
                            cb[e] = 0;
                        }
                        continue;
                    }
                }

                let uc = u_strain[e];

                if is_zy_interior && x > 0 && x < gx - 1 {
                    let u_xp = u_strain[e + 1];
                    let u_xm = u_strain[e - 1];
                    let u_yp = u_strain[e + gx];
                    let u_ym = u_strain[e - gx];
                    let u_zp = u_strain[e + slice_stride];
                    let u_zm = u_strain[e - slice_stride];

                    let gx_val = 0.5 * (u_xp - u_xm);
                    let gy_val = 0.5 * (u_yp - u_ym);
                    let gz_val = 0.5 * (u_zp - u_zm);

                    let sx = gy_val * nz - gz_val * ny;
                    let sy = gz_val * nx - gx_val * nz;
                    let sz = gx_val * ny - gy_val * nx;
                    let mut sal = fast_sqrt(sx * sx + sy * sy + sz * sz);

                    let imp_x = morse_impulse_1d(u_xm, uc, u_xp);
                    let imp_y = morse_impulse_1d(u_ym, uc, u_yp);
                    let imp_z = morse_impulse_1d(u_zm, uc, u_zp);

                    let mut is_checkerboard = false;
                    if imp_x > 0.0 && imp_y > 0.0 && imp_z > 0.0 {
                        is_checkerboard = true;
                        cb_count += 1;
                        sal = 0.0; // 100.0% checkerboard rejection
                    } else if (imp_x > 0.0 || imp_y > 0.0 || imp_z > 0.0) && sal > 1e-6 {
                        strut_count += 1;
                    }

                    salience_out[e] = sal;
                    if let Some(ref mut cb) = checkerboard_mask_out {
                        cb[e] = if is_checkerboard { 1 } else { 0 };
                    }
                } else {
                    // Boundary shell fallback
                    let gx_val = if x > 0 && x < gx - 1 {
                        0.5 * (get_u(z, y, x + 1) - get_u(z, y, x - 1))
                    } else if x == 0 && gx > 1 {
                        get_u(z, y, 1) - uc
                    } else if x == gx - 1 && gx > 1 {
                        uc - get_u(z, y, gx - 2)
                    } else {
                        0.0
                    };

                    let gy_val = if y > 0 && y < gy - 1 {
                        0.5 * (get_u(z, y + 1, x) - get_u(z, y - 1, x))
                    } else if y == 0 && gy > 1 {
                        get_u(z, 1, x) - uc
                    } else if y == gy - 1 && gy > 1 {
                        uc - get_u(z, gy - 2, x)
                    } else {
                        0.0
                    };

                    let gz_val = if z > 0 && z < gz - 1 {
                        0.5 * (get_u(z + 1, y, x) - get_u(z - 1, y, x))
                    } else if z == 0 && gz > 1 {
                        get_u(1, y, x) - uc
                    } else if z == gz - 1 && gz > 1 {
                        uc - get_u(gz - 2, y, x)
                    } else {
                        0.0
                    };

                    let sx = gy_val * nz - gz_val * ny;
                    let sy = gz_val * nx - gx_val * nz;
                    let sz = gx_val * ny - gy_val * nx;
                    salience_out[e] = fast_sqrt(sx * sx + sy * sy + sz * sz);
                    if let Some(ref mut cb) = checkerboard_mask_out {
                        cb[e] = 0;
                    }
                }
            }
        }
    }

    let mad_floor = compute_spatial_mad_floor_256_safe(&salience_out[..total_vox], m_clock);
    Ok((mad_floor, cb_count, strut_count))
}

// --- Measure-Preserving Donor Prune & Triad Kernel ---

#[inline]
#[allow(clippy::too_many_arguments)]
fn donor_prune_validate(
    total_vox: usize,
    mad_floor: f32,
    vol_target: f32,
    simp_penalty: f32,
    u_strain: Option<&[f32]>,
    salience: Option<&[f32]>,
    m_solid: Option<&[u8]>,
    m_koz: Option<&[u8]>,
) -> Result<(f32, f32), i32> {
    if !mad_floor.is_finite() || !vol_target.is_finite() || !simp_penalty.is_finite() {
        return Err(-1);
    }
    if total_vox == 0 {
        return Err(-1);
    }
    if total_vox > TOTAL_VOXELS {
        return Err(-2);
    }
    if u_strain.is_some_and(|s| s.len() < total_vox)
        || salience.is_some_and(|s| s.len() < total_vox)
        || m_solid.is_some_and(|s| s.len() < total_vox)
        || m_koz.is_some_and(|s| s.len() < total_vox)
    {
        return Err(-1);
    }
    let v_tgt = if vol_target <= 0.0 || vol_target > 1.0 {
        0.25f32
    } else {
        vol_target
    };
    let p = if simp_penalty <= 0.0 {
        SIMP_P
    } else {
        simp_penalty
    };
    Ok((v_tgt, p))
}

/// Safe out-of-place measure-preserving donor prune & Optimality Criteria bisection.
/// Returns `Ok((actual_vol, binary_crispness))`.
#[allow(clippy::too_many_arguments)]
pub fn measure_preserving_donor_prune_safe(
    rho_in: &[f32],
    u_strain: Option<&[f32]>,
    salience: Option<&[f32]>,
    mad_floor: f32,
    m_solid: Option<&[u8]>,
    m_koz: Option<&[u8]>,
    total_vox: usize,
    vol_target: f32,
    simp_penalty: f32,
    rho_out: &mut [f32],
) -> Result<(f32, f32), i32> {
    let (v_tgt, p) = donor_prune_validate(
        total_vox,
        mad_floor,
        vol_target,
        simp_penalty,
        u_strain,
        salience,
        m_solid,
        m_koz,
    )?;
    if rho_in.len() < total_vox || rho_out.len() < total_vox {
        return Err(-1);
    }
    let rho_in = &rho_in[..total_vox];
    let rho_out = &mut rho_out[..total_vox];
    if !rho_in.iter().all(|v| v.is_finite()) {
        return Err(-1);
    }

    let active_solid = m_solid.filter(|m| m[..total_vox].iter().any(|&b| b != 0));
    let active_koz = m_koz.filter(|m| m[..total_vox].iter().any(|&b| b != 0));
    let has_masks = active_solid.is_some() || active_koz.is_some();
    let move_limit = 0.20f32;

    // Precompute sqrt(sensitivity) into rho_out (zero extra stack footprint)
    if !has_masks {
        match (u_strain, salience) {
            (Some(u), Some(sal)) => {
                let u = &u[..total_vox];
                let sal = &sal[..total_vox];
                for e in 0..total_vox {
                    let r_old = rho_in[e];
                    let u_raw = u[e];
                    let u_e = if u_raw.is_finite() { u_raw } else { 0.0f32 };
                    let sal_raw = sal[e];
                    let sal_e = if sal_raw.is_finite() { sal_raw } else { 0.0f32 };
                    let boost = if sal_e > mad_floor { 1.35f32 } else { 0.90f32 };
                    let sens = (p * (r_old * r_old) * u_e * boost).max(1.0e-9);
                    rho_out[e] = fast_sqrt(sens);
                }
            }
            _ => {
                for e in 0..total_vox {
                    let r_old = rho_in[e];
                    let u_raw = u_strain.map_or(0.1f32, |u| u[e]);
                    let u_e = if u_raw.is_finite() { u_raw } else { 0.0f32 };
                    let sal_raw = salience.map_or(0.0f32, |s| s[e]);
                    let sal_e = if sal_raw.is_finite() { sal_raw } else { 0.0f32 };
                    let boost = if sal_e > mad_floor { 1.35f32 } else { 0.90f32 };
                    let sens = (p * (r_old * r_old) * u_e * boost).max(1.0e-9);
                    rho_out[e] = fast_sqrt(sens);
                }
            }
        }
    } else {
        for e in 0..total_vox {
            let is_solid = active_solid.is_some_and(|m| m[e] != 0);
            let is_koz = active_koz.is_some_and(|m| m[e] != 0);
            if is_solid || is_koz {
                rho_out[e] = 0.0;
                continue;
            }
            let r_old = rho_in[e];
            let u_raw = u_strain.map_or(0.1f32, |u| u[e]);
            let u_e = if u_raw.is_finite() { u_raw } else { 0.0f32 };
            let sal_raw = salience.map_or(0.0f32, |s| s[e]);
            let sal_e = if sal_raw.is_finite() { sal_raw } else { 0.0f32 };
            let boost = if sal_e > mad_floor { 1.35f32 } else { 0.90f32 };
            let sens = (p * (r_old * r_old) * u_e * boost).max(1.0e-9);
            rho_out[e] = fast_sqrt(sens);
        }
    }

    let mut l1 = 1.0e-10f32;
    let mut l2 = 1.0e10f32;
    let mut l_mid = 1.0f32;

    if !has_masks {
        for _iter in 0..12 {
            l_mid = 0.5 * (l1 + l2);
            let inv_sqrt_l = 1.0f32 / fast_sqrt(l_mid);
            let mut cur_vol = 0.0f32;
            for (&r_old, &s_val) in rho_in.iter().zip(rho_out.iter()) {
                let r_lower = (r_old - move_limit).max(RHO_MIN);
                let r_upper = (r_old + move_limit).min(1.0f32);
                cur_vol += (r_old * s_val * inv_sqrt_l).clamp(r_lower, r_upper);
            }
            let mean_vol = cur_vol / (total_vox as f32);
            if mean_vol > v_tgt {
                l1 = l_mid;
            } else {
                l2 = l_mid;
            }
        }
    } else {
        for _iter in 0..12 {
            l_mid = 0.5 * (l1 + l2);
            let inv_sqrt_l = 1.0f32 / fast_sqrt(l_mid);
            let mut cur_vol = 0.0f32;

            for e in 0..total_vox {
                let is_solid = active_solid.is_some_and(|m| m[e] != 0);
                let is_koz = active_koz.is_some_and(|m| m[e] != 0);
                if is_solid {
                    cur_vol += 1.0;
                    continue;
                }
                if is_koz {
                    cur_vol += RHO_MIN;
                    continue;
                }
                let r_old = rho_in[e];
                let s_val = rho_out[e];
                let r_lower = (r_old - move_limit).max(RHO_MIN);
                let r_upper = (r_old + move_limit).min(1.0f32);
                let r_cand = (r_old * s_val * inv_sqrt_l).clamp(r_lower, r_upper);
                cur_vol += r_cand;
            }

            let mean_vol = cur_vol / (total_vox as f32);
            if mean_vol > v_tgt {
                l1 = l_mid;
            } else {
                l2 = l_mid;
            }
        }
    }

    let inv_sqrt_l = 1.0f32 / fast_sqrt(l_mid);
    let mut final_vol = 0.0f32;
    let mut m_nd_sum = 0.0f32;

    if !has_masks {
        for (&r_old, r_out) in rho_in.iter().zip(rho_out.iter_mut()) {
            let s_val = *r_out;
            let r_lower = (r_old - move_limit).max(RHO_MIN);
            let r_upper = (r_old + move_limit).min(1.0f32);
            let r_cand = (r_old * s_val * inv_sqrt_l).clamp(r_lower, r_upper);
            *r_out = r_cand;
            final_vol += r_cand;
            m_nd_sum += 4.0 * r_cand * (1.0 - r_cand);
        }
    } else {
        for e in 0..total_vox {
            let is_solid = active_solid.is_some_and(|m| m[e] != 0);
            let is_koz = active_koz.is_some_and(|m| m[e] != 0);
            if is_solid {
                rho_out[e] = 1.0f32;
                final_vol += 1.0;
                continue;
            }
            if is_koz {
                rho_out[e] = RHO_MIN;
                final_vol += RHO_MIN;
                continue;
            }
            let r_old = rho_in[e];
            let s_val = rho_out[e];
            let r_lower = (r_old - move_limit).max(RHO_MIN);
            let r_upper = (r_old + move_limit).min(1.0f32);
            let r_cand = (r_old * s_val * inv_sqrt_l).clamp(r_lower, r_upper);
            rho_out[e] = r_cand;
            final_vol += r_cand;
            m_nd_sum += 4.0 * r_cand * (1.0 - r_cand);
        }
    }

    // Exact measure-preserving donor proportional reallocation (iterated over voxels with headroom
    // so clamping at RHO_MIN / 1.0 never leaves unallocated volume deficit when target is feasible).
    for _pass in 0..8 {
        let current_mean = final_vol / (total_vox as f32);
        let vol_diff = v_tgt - current_mean;
        if abs_f32(vol_diff) <= 1.0e-6 {
            break;
        }
        let mut adjustable_count = 0usize;
        if !has_masks {
            for &cur in rho_out.iter() {
                if (vol_diff > 0.0 && cur < 1.0f32) || (vol_diff < 0.0 && cur > RHO_MIN) {
                    adjustable_count += 1;
                }
            }
        } else {
            for e in 0..total_vox {
                let is_solid = active_solid.is_some_and(|m| m[e] != 0);
                let is_koz = active_koz.is_some_and(|m| m[e] != 0);
                if !is_solid && !is_koz {
                    let cur = rho_out[e];
                    if (vol_diff > 0.0 && cur < 1.0f32) || (vol_diff < 0.0 && cur > RHO_MIN) {
                        adjustable_count += 1;
                    }
                }
            }
        }
        if adjustable_count == 0 {
            break;
        }
        let delta = vol_diff * (total_vox as f32) / (adjustable_count as f32);
        let mut adjusted_vol = 0.0f32;
        m_nd_sum = 0.0f32;
        if !has_masks {
            for r_out in rho_out.iter_mut() {
                let cur = *r_out;
                let has_headroom =
                    (vol_diff > 0.0 && cur < 1.0f32) || (vol_diff < 0.0 && cur > RHO_MIN);
                let val = if has_headroom {
                    (cur + delta).clamp(RHO_MIN, 1.0f32)
                } else {
                    cur
                };
                *r_out = val;
                adjusted_vol += val;
                m_nd_sum += 4.0 * val * (1.0 - val);
            }
        } else {
            for e in 0..total_vox {
                let is_solid = active_solid.is_some_and(|m| m[e] != 0);
                let is_koz = active_koz.is_some_and(|m| m[e] != 0);
                if is_solid {
                    adjusted_vol += 1.0;
                    continue;
                }
                if is_koz {
                    adjusted_vol += RHO_MIN;
                    continue;
                }
                let cur = rho_out[e];
                let has_headroom =
                    (vol_diff > 0.0 && cur < 1.0f32) || (vol_diff < 0.0 && cur > RHO_MIN);
                let val = if has_headroom {
                    (cur + delta).clamp(RHO_MIN, 1.0f32)
                } else {
                    cur
                };
                rho_out[e] = val;
                adjusted_vol += val;
                m_nd_sum += 4.0 * val * (1.0 - val);
            }
        }
        final_vol = adjusted_vol;
    }

    let actual_vol = final_vol / (total_vox as f32);
    let binary_crispness = (1.0 - (m_nd_sum / (total_vox as f32))).clamp(0.0, 1.0);
    Ok((actual_vol, binary_crispness))
}

/// Safe in-place measure-preserving donor prune when `rho_in` and `rho_out` alias identically.
#[allow(clippy::too_many_arguments)]
pub fn measure_preserving_donor_prune_in_place_safe(
    rho_io: &mut [f32],
    u_strain: Option<&[f32]>,
    salience: Option<&[f32]>,
    mad_floor: f32,
    m_solid: Option<&[u8]>,
    m_koz: Option<&[u8]>,
    total_vox: usize,
    vol_target: f32,
    simp_penalty: f32,
) -> Result<(f32, f32), i32> {
    if total_vox == 0 {
        return Err(-1);
    }
    if total_vox > TOTAL_VOXELS {
        return Err(-2);
    }
    if rho_io.len() < total_vox {
        return Err(-1);
    }
    let mut rho_copy = [0.0f32; TOTAL_VOXELS];
    rho_copy[..total_vox].copy_from_slice(&rho_io[..total_vox]);
    measure_preserving_donor_prune_safe(
        &rho_copy[..total_vox],
        u_strain,
        salience,
        mad_floor,
        m_solid,
        m_koz,
        total_vox,
        vol_target,
        simp_penalty,
        rho_io,
    )
}

// --- Main Optimization Hot Loop Step (Zero Heap Allocations, 100% Safe Rust) ---

/// Advances one allocation-free iteration of the topology optimization loop on `TopoStateArena`.
pub fn step_iter_safe(
    a: &mut TopoStateArena,
    vol_target: f32,
    simp_penalty: f32,
    _filter_radius: f32,
    _dt: f32,
) -> f32 {
    if !vol_target.is_finite() || !simp_penalty.is_finite() {
        return -1.0;
    }

    let gz = a.grid_z as usize;
    let gy = a.grid_y as usize;
    let gx = a.grid_x as usize;
    if gz == 0 || gy == 0 || gx == 0 || gz > MAX_GRID_Z || gy > MAX_GRID_Y || gx > MAX_GRID_X {
        return -1.0;
    }
    let total_vox = gz * gy * gx;
    if total_vox == 0 || total_vox > TOTAL_VOXELS {
        return -1.0;
    }

    // 1. Fused EBE Strain Energy & SO(6) Rotor Evaluation
    let ortho_err = match ebe_anisotropic_strain_and_so6_rotor_safe(
        &a.rho[..total_vox],
        &a.disp_nodal,
        Some(&a.principal_angles[..(total_vox * 3)]),
        Some(&C_TTI_BASE_DEFAULT),
        gz,
        gy,
        gx,
        &mut a.u_strain[..total_vox],
        Some(&mut a.sigma_vm[..total_vox]),
        Some(&mut a.force_nodal),
    ) {
        Ok(err) => err,
        Err(_) => return -1.0,
    };
    a.so6_ortho_error = ortho_err;

    // 2. Beltrami Exterior-Curl & Morse Checkerboard Shield
    let load_dir = [0.0f32, 0.0f32, 1.0f32];
    let (mad_val, cb_count, strut_count) = match beltrami_morse_checkerboard_shield_safe(
        &a.u_strain[..total_vox],
        Some(&load_dir),
        Some(&a.m_clock[..total_vox]),
        Some(&a.m_koz[..total_vox]),
        Some(&a.m_washout[..total_vox]),
        gz,
        gy,
        gx,
        &mut a.salience_map[..total_vox],
        None,
    ) {
        Ok(res) => res,
        Err(_) => return -1.0,
    };
    a.mad_floor = mad_val;
    a.checkerboard_count = cb_count;
    a.morse_strut_count = strut_count;

    // 3. Measure-Preserving Donor Prune & SO(C) Boundary Tie-Break
    // Use the current ring_buffer slot (about to be overwritten in step 6) as scratch
    // so previous ring history slots are preserved and stack stays small.
    let head = (a.ring_head as usize) % RING_CAPACITY;
    let ring_offset = head * TOTAL_VOXELS;
    a.ring_buffer[ring_offset..ring_offset + total_vox].copy_from_slice(&a.rho[..total_vox]);

    let (act_vol, _crisp) = match measure_preserving_donor_prune_safe(
        &a.ring_buffer[ring_offset..ring_offset + total_vox],
        Some(&a.u_strain[..total_vox]),
        Some(&a.salience_map[..total_vox]),
        mad_val,
        Some(&a.m_solid[..total_vox]),
        Some(&a.m_koz[..total_vox]),
        total_vox,
        vol_target,
        simp_penalty,
        &mut a.rho[..total_vox],
    ) {
        Ok(res) => res,
        Err(_) => return -1.0,
    };
    a.vol_fraction = act_vol;

    // 4. SlowFastTriadCascade 16-step unroll on cascade registers
    let u_cascade = [0.35355339f32; CASCADE_DIM];
    let has_custom_weights = a
        .recurrent_weights
        .iter()
        .any(|&w| w != 0.0 && w.is_finite());
    let mut lifted_w = [0.0f32; CASCADE_TENSOR_LEN];
    let w_opt = if has_custom_weights {
        for i in 0..CASCADE_DIM {
            let base = i * 64;
            for j in 0..CASCADE_DIM {
                for k in 0..CASCADE_DIM {
                    let w_jk = a.recurrent_weights[j * 8 + k];
                    lifted_w[base + j * 8 + k] = if w_jk.is_finite() { w_jk } else { 0.0 };
                }
            }
        }
        Some(&lifted_w)
    } else {
        None
    };

    if let Some((cascade_out, drift)) = skew_symmetric_triad_cascade_step_safe(
        &u_cascade,
        &a.cascade_registers,
        w_opt,
        16,
        0.05f32,
    ) {
        a.cascade_registers = cascade_out;
        a.cascade_radial_drift = drift;
    }

    // 5. Compute Step Compliance (Quad-SIMD sum)
    let total_comp = sum_f32_simd(&a.u_strain[..total_vox]);
    a.compliance = total_comp;
    a.iteration += 1;

    // 6. Ring buffer update
    a.ring_buffer[ring_offset..ring_offset + total_vox].copy_from_slice(&a.rho[..total_vox]);
    a.ring_head = ((head + 1) % RING_CAPACITY) as u32;
    if (a.ring_count as usize) < RING_CAPACITY {
        a.ring_count += 1;
    }

    a.compliance
}
