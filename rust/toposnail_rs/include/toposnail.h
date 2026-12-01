/**
 * @file toposnail.h
 * @brief Unified ANSI C99/C11/C++17 C-ABI Header for sneed-and-feed/toposnail.
 *
 * Exposes all 13 allocation-free #![no_std] Rust Quad-SIMD and WASM32 3D
 * anisotropic topology optimization symbols, exact 64-byte aligned
 * TopoStateArena geometry (1,472,448 bytes < 1.5 MB SRAM), SO(6) Kelvin-Mandel
 * stiffness rotors, Beltrami exterior-curl + 3-point discrete Morse
 * checkerboard shielding, deterministic 256-sample MAD floor, measure-preserving
 * volume bisection, and SlowFastTriadCascade spherical retraction.
 *
 * License: CC0-1.0 (Public Domain)
 */

#ifndef TOPOSNAIL_H
#define TOPOSNAIL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 64-byte cache-line alignment macros for C11, C++11, MSVC, GCC, and Clang */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define TOPOSNAIL_ALIGN64 alignas(64)
  #define TOPOSNAIL_STRUCT_ALIGN64 alignas(64)
  #define TOPOSNAIL_MEMBER_ALIGN64
#elif defined(_MSC_VER)
  #define TOPOSNAIL_ALIGN64 __declspec(align(64))
  #define TOPOSNAIL_STRUCT_ALIGN64 __declspec(align(64))
  #define TOPOSNAIL_MEMBER_ALIGN64
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  #define TOPOSNAIL_ALIGN64 _Alignas(64)
  #if defined(__GNUC__) || defined(__clang__)
    #define TOPOSNAIL_STRUCT_ALIGN64 __attribute__((aligned(64)))
    #define TOPOSNAIL_MEMBER_ALIGN64
  #else
    #define TOPOSNAIL_STRUCT_ALIGN64
    #define TOPOSNAIL_MEMBER_ALIGN64 _Alignas(64)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define TOPOSNAIL_ALIGN64 __attribute__((aligned(64)))
  #define TOPOSNAIL_STRUCT_ALIGN64 __attribute__((aligned(64)))
  #define TOPOSNAIL_MEMBER_ALIGN64
#else
  #define TOPOSNAIL_ALIGN64
  #define TOPOSNAIL_STRUCT_ALIGN64
  #define TOPOSNAIL_MEMBER_ALIGN64
#endif

/* Compile-time static assertion helper for C11, C++11, and C99 fallback */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define TOPOSNAIL_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  #define TOPOSNAIL_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
  #define TOPOSNAIL_STATIC_ASSERT_JOIN2(a, b) a##b
  #define TOPOSNAIL_STATIC_ASSERT_JOIN(a, b) TOPOSNAIL_STATIC_ASSERT_JOIN2(a, b)
  #define TOPOSNAIL_STATIC_ASSERT(cond, msg) \
      typedef char TOPOSNAIL_STATIC_ASSERT_JOIN(toposnail_static_assert_line_, __LINE__)[(cond) ? 1 : -1]
#endif

/* ========================================================================= */
/* Arena Geometry & Capacity Constants                                       */
/* ========================================================================= */

#define TOPOSNAIL_MAX_GRID_Z 32
#define TOPOSNAIL_MAX_GRID_Y 24
#define TOPOSNAIL_MAX_GRID_X 24
#define TOPOSNAIL_TOTAL_VOXELS (TOPOSNAIL_MAX_GRID_Z * TOPOSNAIL_MAX_GRID_Y * TOPOSNAIL_MAX_GRID_X)
#define TOPOSNAIL_TOTAL_NODES ((TOPOSNAIL_MAX_GRID_Z + 1) * (TOPOSNAIL_MAX_GRID_Y + 1) * (TOPOSNAIL_MAX_GRID_X + 1))
#define TOPOSNAIL_NODAL_PAD_FLOATS 61888
#define TOPOSNAIL_ANGLES_FLOATS (TOPOSNAIL_TOTAL_VOXELS * 3)
#define TOPOSNAIL_RING_CAPACITY 4
#define TOPOSNAIL_RING_FLOATS (TOPOSNAIL_TOTAL_VOXELS * TOPOSNAIL_RING_CAPACITY)
#define TOPOSNAIL_CASCADE_DIM 8
#define TOPOSNAIL_RECURRENT_WEIGHTS_DIM (TOPOSNAIL_CASCADE_DIM * TOPOSNAIL_CASCADE_DIM)
#define TOPOSNAIL_ARENA_SIZE_BYTES 1472448
#define TOPOSNAIL_ARENA_MAX_BYTES 1572864

/* ========================================================================= */
/* Static 64-Byte Aligned Topology Optimization Arena (1,472,448 bytes)      */
/* ========================================================================= */

/**
 * Static Pre-Allocated 3D Anisotropic Topology Optimization Arena (< 1.5 MB SRAM).
 * 64-byte cache-line aligned; exact size: 1,472,448 bytes (23,007 cache lines).
 */
typedef struct TOPOSNAIL_STRUCT_ALIGN64 TopoStateArena {
    TOPOSNAIL_MEMBER_ALIGN64 float rho[TOPOSNAIL_TOTAL_VOXELS];                 /* 73,728 B */
    float u_strain[TOPOSNAIL_TOTAL_VOXELS];                                     /* 73,728 B */
    float sigma_vm[TOPOSNAIL_TOTAL_VOXELS];                                     /* 73,728 B */
    float salience_map[TOPOSNAIL_TOTAL_VOXELS];                                 /* 73,728 B */
    float sensitivity[TOPOSNAIL_TOTAL_VOXELS];                                  /* 73,728 B */
    float principal_angles[TOPOSNAIL_ANGLES_FLOATS];                            /* 221,184 B */
    float ring_buffer[TOPOSNAIL_RING_FLOATS];                                   /* 294,912 B */
    float disp_nodal[TOPOSNAIL_NODAL_PAD_FLOATS];                               /* 247,552 B */
    float force_nodal[TOPOSNAIL_NODAL_PAD_FLOATS];                              /* 247,552 B */
    uint8_t m_clock[TOPOSNAIL_TOTAL_VOXELS];                                    /* 18,432 B */
    uint8_t m_koz[TOPOSNAIL_TOTAL_VOXELS];                                      /* 18,432 B */
    uint8_t m_washout[TOPOSNAIL_TOTAL_VOXELS];                                  /* 18,432 B */
    uint8_t m_solid[TOPOSNAIL_TOTAL_VOXELS];                                    /* 18,432 B */
    uint8_t m_fixed[TOPOSNAIL_TOTAL_VOXELS];                                    /* 18,432 B */
    float cascade_registers[TOPOSNAIL_CASCADE_DIM];                             /* 32 B */
    float recurrent_weights[TOPOSNAIL_RECURRENT_WEIGHTS_DIM];                   /* 256 B */
    uint32_t grid_z;
    uint32_t grid_y;
    uint32_t grid_x;
    uint32_t total_voxels;
    uint32_t total_nodes;
    uint32_t ring_head;
    uint32_t ring_count;
    uint32_t iteration;
    float vol_fraction;
    float compliance;
    float equilibrium_residual;
    float mad_floor;
    float so6_ortho_error;
    float cascade_radial_drift;
    uint32_t morse_strut_count;
    uint32_t checkerboard_count;
    uint8_t _padding[96];
} TopoStateArena;

TOPOSNAIL_STATIC_ASSERT(sizeof(TopoStateArena) == TOPOSNAIL_ARENA_SIZE_BYTES, "TopoStateArena size must be exactly 1,472,448 bytes");
TOPOSNAIL_STATIC_ASSERT(sizeof(TopoStateArena) <= TOPOSNAIL_ARENA_MAX_BYTES, "TopoStateArena must fit under 1.5 MB SRAM");

/* ========================================================================= */
/* Arena Lifecycle & Hot-Loop Stepping (5 symbols)                           */
/* ========================================================================= */

/**
 * @brief Resets and returns a pointer to the static 64-byte aligned global TopoStateArena.
 *        Performs zero dynamic heap allocations.
 * @return Non-null 64-byte aligned pointer to the process-global TopoStateArena.
 */
TopoStateArena *toposnail_arena_new(void);

/**
 * @brief No-op release hook for the static allocation-free TopoStateArena.
 * @param arena Pointer previously returned by toposnail_arena_new() (may be NULL).
 */
void toposnail_arena_free(TopoStateArena *arena);

/**
 * @brief Resets arena state, grid dimensions, and initial volume fraction.
 * @param arena 64-byte aligned pointer to a TopoStateArena.
 * @param grid_z Grid Z dimension (clamped to [1, TOPOSNAIL_MAX_GRID_Z]).
 * @param grid_y Grid Y dimension (clamped to [1, TOPOSNAIL_MAX_GRID_Y]).
 * @param grid_x Grid X dimension (clamped to [1, TOPOSNAIL_MAX_GRID_X]).
 * @param init_vol Initial uniform density in (0, 1] (defaults to 0.25 if invalid).
 * @return 0 on success, -1 on null or misaligned @p arena.
 */
int32_t toposnail_arena_reset(
    TopoStateArena *arena,
    uint32_t grid_z,
    uint32_t grid_y,
    uint32_t grid_x,
    float init_vol
);

/**
 * @brief Returns sizeof(TopoStateArena) in bytes (exactly 1,472,448).
 */
size_t toposnail_get_arena_size_bytes(void);

/**
 * @brief Advances one allocation-free topology optimization iteration inside @p arena.
 * @param arena 64-byte aligned pointer to an initialized TopoStateArena.
 * @param vol_target Target volume fraction in (0, 1].
 * @param simp_penalty SIMP penalization exponent (> 0).
 * @param filter_radius Spatial filter radius parameter.
 * @param dt Iteration pseudo-timestep.
 * @return Updated total compliance (>= 0.0f), or -1.0f on invalid/misaligned @p arena or corrupted dimensions.
 */
float toposnail_step_iter(
    TopoStateArena *arena,
    float vol_target,
    float simp_penalty,
    float filter_radius,
    float dt
);

/* ========================================================================= */
/* Core Mathematical & SIMD Operators (8 symbols)                            */
/* ========================================================================= */

/**
 * @brief Computes the deterministic 256-sample strided stack MAD floor (median + 5.5 * 1.4826 * MAD).
 * @param salience Pointer to @p total_voxels float salience values.
 * @param clock_mask Optional pointer to @p total_voxels mask bytes (non-zero entries masked to 0; may be NULL).
 * @param total_voxels Total voxel count (> 0).
 * @return Computed MAD floor (0.0f if @p salience is NULL, misaligned, or @p total_voxels == 0).
 */
float compute_spatial_mad_floor_256_c(
    const float *salience,
    const uint8_t *clock_mask,
    size_t total_voxels
);

/**
 * @brief Lifts a 3x3 SO(3) rotation to SO(6) and rotates a 6x6 Kelvin-Mandel stiffness matrix in f32.
 * @param r3_in Pointer to 9 finite floats (row-major 3x3 rotation matrix).
 * @param c_vti_in Pointer to 36 finite floats (row-major 6x6 base stiffness matrix).
 * @param c_rot_out Pointer to 36 writable floats receiving C_rot = M * C_vti * M^T (safe to alias @p c_vti_in).
 * @param ortho_err_out Optional pointer receiving max |M^T M - I_6| (may be NULL).
 * @return 0 on success, -1 on null/misaligned pointers or non-finite inputs.
 */
int32_t so6_rotate_stiffness_f32(
    const float *r3_in,
    const float *c_vti_in,
    float *c_rot_out,
    float *ortho_err_out
);

/**
 * @brief Lifts a 3x3 SO(3) rotation to SO(6) and rotates a 6x6 Kelvin-Mandel stiffness matrix in f64.
 * @param r3_in Pointer to 9 finite doubles (row-major 3x3 rotation matrix).
 * @param c_vti_in Optional pointer to 36 finite doubles (if NULL, writes the 6x6 rotor M directly into @p c_rot_out).
 * @param c_rot_out Pointer to 36 writable doubles (safe to alias @p c_vti_in).
 * @param ortho_err_out Optional pointer receiving max |M^T M - I_6| (may be NULL).
 * @return 0 on success, -1 on null/misaligned pointers or non-finite inputs.
 */
int32_t so6_rotate_stiffness_f64(
    const double *r3_in,
    const double *c_vti_in,
    double *c_rot_out,
    double *ortho_err_out
);

/**
 * @brief Evaluates the skew-symmetric bilinear triad operator B_W(u, v) in R^dim (Theorem 2.1-2.3).
 * @param u Mode weight vector of length @p dim.
 * @param v State vector of length @p dim.
 * @param w Optional 3-mode interaction tensor of length @p dim^3 (pass NULL for cyclic tie-breaker).
 * @param dim Vector dimension in [1, TOPOSNAIL_CASCADE_DIM].
 * @param out Output buffer of length @p dim (must not alias @p v).
 * @return Inner product <v, B_W(u, v)> (0.0f on error or exact tangent orthogonality).
 */
float skew_symmetric_triad_operator_f32(
    const float *u,
    const float *v,
    const float *w,
    int32_t dim,
    float *out
);

/**
 * @brief Executes up to 16 unrolled SlowFastTriadCascade spherical retraction steps on S^7
 *        with final IEEE-754 float32 ULP polish (Theorem 2.6: 0.000e+00 radial drift).
 * @param u Mode weight vector of length 8.
 * @param v_in Initial state vector of length 8.
 * @param w_rec Optional 8x8x8 interaction tensor (512 floats; pass NULL for cyclic tie-breaker).
 * @param k_steps Number of unrolled substeps in [1, 16].
 * @param gamma Finite tangent step gain.
 * @param v_out Output state vector of length 8 (safe to alias @p v_in).
 * @param radial_drift_out Optional pointer receiving | ||v_out||^2 - ||v_in||^2 | (may be NULL).
 * @return 0 on success, -1 on null/misaligned pointers or non-finite inputs.
 */
int32_t skew_symmetric_triad_cascade_step_f32(
    const float *u,
    const float *v_in,
    const float *w_rec,
    int32_t k_steps,
    float gamma,
    float *v_out,
    float *radial_drift_out
);

/**
 * @brief Evaluates fused element-by-element anisotropic strain energy, von Mises stress,
 *        and local SO(6) Kelvin-Mandel stiffness rotation over a 3D hexahedral grid.
 * @param rho Element density array of length grid_z * grid_y * grid_x.
 * @param disp_nodal Nodal displacement array of length (grid_z+1)*(grid_y+1)*(grid_x+1)*3.
 * @param angles Optional per-element Euler Z-Y-X angles (length 3 * total_voxels; may be NULL).
 * @param c_tti_base Optional 6x6 base VTI/TTI stiffness matrix (36 floats; NULL uses default).
 * @param grid_z Grid Z dimension (> 0).
 * @param grid_y Grid Y dimension (> 0).
 * @param grid_x Grid X dimension (> 0).
 * @param u_strain_out Output strain energy array of length total_voxels.
 * @param sigma_vm_out Optional output von Mises stress array of length total_voxels (may be NULL).
 * @param force_nodal_out Optional output nodal force array (zero-initialized if non-NULL).
 * @param so6_ortho_err_out Optional pointer receiving max SO(6) orthogonality error (may be NULL).
 * @return 0 on success, -1 on null/misaligned pointers or invalid/overflowing grid dimensions.
 */
int32_t ebe_anisotropic_strain_and_so6_rotor_f32(
    const float *rho,
    const float *disp_nodal,
    const float *angles,
    const float *c_tti_base,
    int32_t grid_z,
    int32_t grid_y,
    int32_t grid_x,
    float *u_strain_out,
    float *sigma_vm_out,
    float *force_nodal_out,
    float *so6_ortho_err_out
);

/**
 * @brief Evaluates 3D Beltrami exterior-curl salience, 3-point discrete Morse checkerboard
 *        rejection, and optional 256-sample post-mask MAD floor (Theorems 2.5 & 2.7b).
 * @param u_strain Input 3D strain energy array of length grid_z * grid_y * grid_x.
 * @param load_dir Optional 3-element unit load direction vector (NULL defaults to [0, 0, 1]).
 * @param m_clock Optional cyclic clutter mask of length total_voxels (may be NULL).
 * @param m_koz Optional keep-out zone mask of length total_voxels (may be NULL).
 * @param m_washout Optional washout mask of length total_voxels (may be NULL).
 * @param grid_z Grid Z dimension (> 0).
 * @param grid_y Grid Y dimension (> 0).
 * @param grid_x Grid X dimension (> 0).
 * @param salience_out Output salience array of length total_voxels (must NOT alias @p u_strain).
 * @param mad_floor_out Optional pointer receiving the 256-sample MAD floor (may be NULL).
 * @param checkerboard_mask_out Optional output binary checkerboard mask (may be NULL).
 * @return 0 on success, -1 on null/misaligned/aliased pointers or invalid grid dimensions.
 */
int32_t beltrami_morse_checkerboard_shield_f32(
    const float *u_strain,
    const float *load_dir,
    const uint8_t *m_clock,
    const uint8_t *m_koz,
    const uint8_t *m_washout,
    int32_t grid_z,
    int32_t grid_y,
    int32_t grid_x,
    float *salience_out,
    float *mad_floor_out,
    uint8_t *checkerboard_mask_out
);

/**
 * @brief Performs measure-preserving Optimality Criteria bisection and donor volume
 *        reallocation under solid and keep-out zone constraints.
 * @param rho_in Input density array of length total_voxels (<= TOPOSNAIL_TOTAL_VOXELS).
 * @param u_strain Optional strain energy array of length total_voxels (may be NULL).
 * @param salience Optional Beltrami salience array of length total_voxels (may be NULL).
 * @param mad_floor Finite salience threshold from compute_spatial_mad_floor_256_c().
 * @param m_solid Optional solid preservation mask of length total_voxels (may be NULL).
 * @param m_koz Optional keep-out zone void mask of length total_voxels (may be NULL).
 * @param grid_z Grid Z dimension (> 0).
 * @param grid_y Grid Y dimension (> 0).
 * @param grid_x Grid X dimension (> 0).
 * @param vol_target Target volume fraction in (0, 1].
 * @param simp_penalty SIMP penalization exponent (> 0).
 * @param rho_out Output density array of length total_voxels (safe to alias @p rho_in).
 * @param actual_vol_out Optional pointer receiving achieved mean density (may be NULL).
 * @param binary_crispness_out Optional pointer receiving 1 - M_nd in [0, 1] (may be NULL).
 * @return 0 on success, -1 on null/misaligned pointers or non-finite scalars, -2 if total_voxels exceeds TOPOSNAIL_TOTAL_VOXELS.
 */
int32_t measure_preserving_donor_prune_and_triad_f32(
    const float *rho_in,
    const float *u_strain,
    const float *salience,
    float mad_floor,
    const uint8_t *m_solid,
    const uint8_t *m_koz,
    int32_t grid_z,
    int32_t grid_y,
    int32_t grid_x,
    float vol_target,
    float simp_penalty,
    float *rho_out,
    float *actual_vol_out,
    float *binary_crispness_out
);

#ifdef __cplusplus
}
#endif

#endif /* TOPOSNAIL_H */
