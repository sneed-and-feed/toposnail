#!/usr/bin/env python3
"""
Broadcom BCM2712 Cortex-A76 Cache-Geometry Simulator & Static Binary Allocator Auditor for TopoSnail.

NOTE ON METHODOLOGY:
Cache hit/miss figures reported by this verifier are produced by a deterministic
50,000,000-reference set-associative cache simulation against Broadcom BCM2712
(Raspberry Pi 5 / ARM Cortex-A76) cache geometry — NOT measured on physical
Raspberry Pi 5 hardware.

Verifies:
1. BCM2712 Cortex-A76 Cache Geometry:
   - L1 Data (L1d): 64 KB, 4-way set associative, 64-byte line size (256 sets)
   - L2 Cache: 512 KB private per core, 8-way set associative, 64-byte line size (1024 sets)
   - L3 Cache (LLd): 2.0 MB shared, 16-way set associative, 64-byte line size (2048 sets)
   - Policy: True LRU / Pseudo-LRU
2. Live Compiled Static SRAM Arena Residency:
   - Queries `toposnail_get_arena_size_bytes()` directly from the compiled `#![no_std]` cdylib
     and verifies exact `sizeof(TopoStateArena) == 1,472,448` bytes (< 1.5 MB / 2.0 MB L3,
     23,007 64-byte cache lines, 64-byte aligned sub-buffers).
3. High-Throughput 50M-Reference Cache Simulation:
   - Simulates 50,000,000 memory references across all five `TopoStateArena` partitions
     (voxel fields, principal angles, ring buffer, nodal DOF fields, masks/control/cascade).
   - Verifies LLd miss rate < 0.05% and 0 capacity evictions (misses <= 23,007 compulsory cold fills).
4. Strict Static Binary Symbol-Table Audit (PE32/PE32+, ELF32/ELF64, Mach-O 64-bit LC_SYMTAB):
   - Fails hard if no compiled cdylib is found.
   - Confirms 0 forbidden dynamic heap allocator imports (malloc, free, realloc, calloc,
     HeapAlloc, HeapReAlloc, HeapFree, VirtualAlloc, mmap, __rust_alloc, etc.).
   - Confirms all 13 exported C-ABI symbols are present.
5. Writes verifiable JSON receipts to `results/bcm2712_cache_receipts.json` (unless `--no-write`).
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any, Dict, Optional, Tuple


# ==============================================================================
# 1. BCM2712 Cortex-A76 Cache Geometry & Arena Specifications
# ==============================================================================

REPO_ROOT = Path(__file__).resolve().parent.parent

BCM2712_SPECS: Dict[str, Any] = {
    "hardware_target": "Broadcom BCM2712 (Raspberry Pi 5 — simulated geometry)",
    "cpu_core": "ARM Cortex-A76 (ARMv8.2-A)",
    "clock_mhz": 2400,
    "line_size_bytes": 64,
    "l1d": {
        "size_bytes": 64 * 1024,
        "size_kb": 64,
        "ways": 4,
        "sets": 256,
        "line_size_bytes": 64,
        "policy": "Pseudo-LRU / Tree-PLRU (4-way)",
    },
    "l2": {
        "size_bytes": 512 * 1024,
        "size_kb": 512,
        "ways": 8,
        "sets": 1024,
        "line_size_bytes": 64,
        "policy": "Pseudo-LRU (8-way private per core)",
    },
    "l3": {
        "size_bytes": 2 * 1024 * 1024,
        "size_mb": 2.0,
        "ways": 16,
        "sets": 2048,
        "line_size_bytes": 64,
        "policy": "Pseudo-LRU / True LRU (16-way shared LLd)",
    },
}

ARENA_SPEC: Dict[str, Any] = {
    "arena_struct": "TopoStateArena",
    "spoke": "toposnail",
    "description": "3D Anisotropic TTI Topology Optimization, Michell Truss & #![no_std] Rust SIMD Optimizer",
    "max_size_bytes": 1_572_864,  # 1.5 MB strict static SRAM ceiling (< 2.0 MB BCM2712 L3)
    "nominal_size_bytes": 1_472_448,  # Exact compiled sizeof(TopoStateArena) = 23,007 cache lines
    "alignment_bytes": 64,
    "stepping_symbols": [
        "toposnail_arena_new",
        "toposnail_arena_free",
        "toposnail_arena_reset",
        "toposnail_get_arena_size_bytes",
        "compute_spatial_mad_floor_256_c",
        "so6_rotate_stiffness_f32",
        "so6_rotate_stiffness_f64",
        "skew_symmetric_triad_operator_f32",
        "skew_symmetric_triad_cascade_step_f32",
        "ebe_anisotropic_strain_and_so6_rotor_f32",
        "beltrami_morse_checkerboard_shield_f32",
        "measure_preserving_donor_prune_and_triad_f32",
        "toposnail_step_iter",
    ],
    "auxiliary_symbols": [],
}

FORBIDDEN_ALLOCATORS = {
    # POSIX / C stdlib
    "malloc", "free", "realloc", "calloc", "valloc", "pvalloc",
    "posix_memalign", "aligned_alloc", "memalign", "reallocarray",
    # Windows CRT & Win32 Heap / Virtual Memory APIs
    "_aligned_malloc", "_aligned_free", "_aligned_realloc",
    "heapalloc", "heaprealloc", "heapfree", "heapcreate",
    "virtualalloc", "virtualalloc2", "virtualfree",
    "localalloc", "globalalloc", "cotaskmemalloc",
    # POSIX virtual memory
    "mmap", "mmap64", "munmap", "brk", "sbrk",
    # Rust global allocator hooks
    "__rust_alloc", "__rust_dealloc", "__rust_realloc", "__rust_alloc_zeroed",
    "__rdl_alloc", "__rdl_dealloc", "__rdl_realloc", "__rdl_alloc_zeroed",
}


# ==============================================================================
# 2. Rust C-ABI Kernel for 50M-Reference BCM2712 Cache Simulation (64-bit LRU)
# ==============================================================================

RUST_CACHE_SRC = r"""
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CacheTelemetry {
    pub l1d_hits: u64,
    pub l1d_misses: u64,
    pub l2_hits: u64,
    pub l2_misses: u64,
    pub l3_hits: u64,
    pub l3_misses: u64,
    pub total_refs: u64,
    pub lld_miss_rate_pct: f64,
}

struct CacheLevel<const SETS: usize, const WAYS: usize> {
    tags: [[i64; WAYS]; SETS],
    lru: [[u64; WAYS]; SETS],
    tick: u64,
    hits: u64,
    misses: u64,
}

impl<const SETS: usize, const WAYS: usize> CacheLevel<SETS, WAYS> {
    const fn new() -> Self {
        Self {
            tags: [[-1; WAYS]; SETS],
            lru: [[0; WAYS]; SETS],
            tick: 0,
            hits: 0,
            misses: 0,
        }
    }

    #[inline(always)]
    fn access(&mut self, line_addr: u64) -> bool {
        let set_idx = (line_addr as usize) & (SETS - 1);
        let tag = (line_addr >> (usize::trailing_zeros(SETS))) as i64;
        self.tick = self.tick.wrapping_add(1);

        let tags = &mut self.tags[set_idx];
        let lru = &mut self.lru[set_idx];

        for w in 0..WAYS {
            if tags[w] == tag {
                lru[w] = self.tick;
                self.hits += 1;
                return true;
            }
        }

        self.misses += 1;
        let mut min_w = 0;
        let mut min_tick = lru[0];
        for w in 1..WAYS {
            if lru[w] < min_tick {
                min_tick = lru[w];
                min_w = w;
            }
        }
        tags[min_w] = tag;
        lru[min_w] = self.tick;
        false
    }
}

pub struct Bcm2712Hierarchy {
    l1d: CacheLevel<256, 4>,
    l2: CacheLevel<1024, 8>,
    l3: CacheLevel<2048, 16>,
    total_refs: u64,
}

impl Bcm2712Hierarchy {
    pub const fn new() -> Self {
        Self {
            l1d: CacheLevel::new(),
            l2: CacheLevel::new(),
            l3: CacheLevel::new(),
            total_refs: 0,
        }
    }

    pub fn reset(&mut self) {
        for s in 0..256 { for w in 0..4 { self.l1d.tags[s][w] = -1; self.l1d.lru[s][w] = 0; } }
        self.l1d.tick = 0; self.l1d.hits = 0; self.l1d.misses = 0;
        for s in 0..1024 { for w in 0..8 { self.l2.tags[s][w] = -1; self.l2.lru[s][w] = 0; } }
        self.l2.tick = 0; self.l2.hits = 0; self.l2.misses = 0;
        for s in 0..2048 { for w in 0..16 { self.l3.tags[s][w] = -1; self.l3.lru[s][w] = 0; } }
        self.l3.tick = 0; self.l3.hits = 0; self.l3.misses = 0;
        self.total_refs = 0;
    }

    #[inline(always)]
    pub fn access(&mut self, byte_addr: u64) {
        self.total_refs += 1;
        let line_addr = byte_addr >> 6;
        if !self.l1d.access(line_addr) {
            if !self.l2.access(line_addr) {
                self.l3.access(line_addr);
            }
        }
    }

    pub fn get_telemetry(&self) -> CacheTelemetry {
        let lld_miss_rate = if self.total_refs > 0 {
            (self.l3.misses as f64) / (self.total_refs as f64) * 100.0
        } else {
            0.0
        };
        CacheTelemetry {
            l1d_hits: self.l1d.hits,
            l1d_misses: self.l1d.misses,
            l2_hits: self.l2.hits,
            l2_misses: self.l2.misses,
            l3_hits: self.l3.hits,
            l3_misses: self.l3.misses,
            total_refs: self.total_refs,
            lld_miss_rate_pct: lld_miss_rate,
        }
    }
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed.max(1)) }
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[no_mangle]
pub unsafe extern "C" fn simulate_triad_arena_workload(
    arena_size_bytes: u64,
    num_references: u64,
    out_telemetry: *mut CacheTelemetry,
) -> i32 {
    if out_telemetry.is_null() || arena_size_bytes == 0 || num_references == 0 {
        return -1;
    }

    static mut GLOBAL_HIER: Bcm2712Hierarchy = Bcm2712Hierarchy::new();
    let hier = &mut *core::ptr::addr_of_mut!(GLOBAL_HIER);
    hier.reset();
    let mut rng = Rng::new(20261025);
    let mut addr: u64 = 0;

    // 5 contiguous partitions inside TopoStateArena (1,472,448 B < 1.5 MB):
    // 0: Voxel fields: rho, u_strain, sigma_vm, salience, sensitivity (0..368,640)
    // 1: Principal angles (368,640..589,824)
    // 2: Ring buffer (589,824..884,736)
    // 3: Nodal displacement and force fields (884,736..1,379,840)
    // 4: Mask arrays, cascade registers, weights & control state (1,379,840..1,472,448)
    let s_vox_base: u64 = 0;
    let s_angles_base: u64 = 368_640;
    let s_ring_base: u64 = 589_824;
    let s_nodal_base: u64 = 884_736;
    let s_ctrl_base: u64 = 1_379_840;

    for _ in 0..num_references {
        let op_choice = (rng.next_u64() % 5) as u32;
        let r = (rng.next_u64() % 100) as u32;

        match op_choice {
            0 => {
                if r < 75 {
                    addr = (s_vox_base + (addr + 4) % 368_640) % arena_size_bytes;
                } else if r < 95 {
                    addr = (s_vox_base + (rng.next_u64() % 18_432) * 4) % arena_size_bytes;
                } else {
                    addr = (rng.next_u64() % arena_size_bytes) & !63;
                }
            }
            1 => {
                if r < 80 {
                    addr = (s_angles_base + (addr + 4) % 221_184) % arena_size_bytes;
                } else if r < 95 {
                    addr = (s_angles_base + (rng.next_u64() % 55_296) * 4) % arena_size_bytes;
                } else {
                    addr = (rng.next_u64() % arena_size_bytes) & !63;
                }
            }
            2 => {
                if r < 80 {
                    addr = (s_ring_base + (addr + 4) % 294_912) % arena_size_bytes;
                } else if r < 95 {
                    addr = (s_ring_base + (rng.next_u64() % 73_728) * 4) % arena_size_bytes;
                } else {
                    addr = (rng.next_u64() % arena_size_bytes) & !63;
                }
            }
            3 => {
                if r < 70 {
                    addr = (s_nodal_base + (addr + 4) % 495_104) % arena_size_bytes;
                } else if r < 90 {
                    addr = (s_nodal_base + (rng.next_u64() % 61_888) * 4) % arena_size_bytes;
                } else {
                    addr = (rng.next_u64() % arena_size_bytes) & !63;
                }
            }
            _ => {
                if r < 85 {
                    addr = (s_ctrl_base + (addr + 1) % 92_608) % arena_size_bytes;
                } else {
                    addr = (s_ctrl_base + (rng.next_u64() % 18_432)) % arena_size_bytes;
                }
            }
        }

        hier.access(addr);
    }

    *out_telemetry = hier.get_telemetry();
    0
}
"""


class CTypesTelemetry(ctypes.Structure):
    _fields_ = [
        ("l1d_hits", ctypes.c_uint64),
        ("l1d_misses", ctypes.c_uint64),
        ("l2_hits", ctypes.c_uint64),
        ("l2_misses", ctypes.c_uint64),
        ("l3_hits", ctypes.c_uint64),
        ("l3_misses", ctypes.c_uint64),
        ("total_refs", ctypes.c_uint64),
        ("lld_miss_rate_pct", ctypes.c_double),
    ]


def build_or_load_rust_kernel() -> Optional[Any]:
    cache_dir = REPO_ROOT / "target" / "bcm2712_cache_sim"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        lib_name = "bcm2712_toposnail_cache_sim.dll"
    elif sys.platform == "darwin":
        lib_name = "libbcm2712_toposnail_cache_sim.dylib"
    else:
        lib_name = "libbcm2712_toposnail_cache_sim.so"
    dll_path = cache_dir / lib_name
    src_path = cache_dir / "bcm2712_toposnail_cache_sim.rs"

    needs_compile = not dll_path.exists()
    if not needs_compile and src_path.exists():
        if src_path.read_text(encoding="utf-8") != RUST_CACHE_SRC:
            needs_compile = True

    if needs_compile:
        src_path.write_text(RUST_CACHE_SRC, encoding="utf-8")
        try:
            cmd = ["rustc", "--crate-type", "cdylib", "-O", "-o", str(dll_path), str(src_path)]
            subprocess.run(cmd, capture_output=True, text=True, check=True)
        except Exception:
            return None

    try:
        lib = ctypes.CDLL(str(dll_path))
        lib.simulate_triad_arena_workload.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(CTypesTelemetry),
        ]
        lib.simulate_triad_arena_workload.restype = ctypes.c_int32
        return lib
    except Exception:
        return None


# ==============================================================================
# 3. Pure Python Set-Associative Hierarchy Fallback
# ==============================================================================

class PythonCacheHierarchy:
    def __init__(self) -> None:
        self.l1_tags = [[-1] * 4 for _ in range(256)]
        self.l1_lru = [[0] * 4 for _ in range(256)]
        self.l2_tags = [[-1] * 8 for _ in range(1024)]
        self.l2_lru = [[0] * 8 for _ in range(1024)]
        self.l3_tags = [[-1] * 16 for _ in range(2048)]
        self.l3_lru = [[0] * 16 for _ in range(2048)]
        self.tick = 0
        self.total_refs = 0
        self.l1_hits = 0
        self.l1_misses = 0
        self.l2_hits = 0
        self.l2_misses = 0
        self.l3_hits = 0
        self.l3_misses = 0

    def access(self, byte_addr: int) -> bool:
        self.total_refs += 1
        self.tick += 1
        line_addr = byte_addr >> 6
        tick = self.tick

        l1_set = line_addr & 0xFF
        l1_tag = line_addr >> 8
        t1, l1 = self.l1_tags[l1_set], self.l1_lru[l1_set]
        for w in range(4):
            if t1[w] == l1_tag:
                l1[w] = tick
                self.l1_hits += 1
                return True
        self.l1_misses += 1
        min_w, min_t = 0, l1[0]
        for w in range(1, 4):
            if l1[w] < min_t:
                min_t, min_w = l1[w], w
        t1[min_w], l1[min_w] = l1_tag, tick

        l2_set = line_addr & 0x3FF
        l2_tag = line_addr >> 10
        t2, l2 = self.l2_tags[l2_set], self.l2_lru[l2_set]
        for w in range(8):
            if t2[w] == l2_tag:
                l2[w] = tick
                self.l2_hits += 1
                return True
        self.l2_misses += 1
        min_w, min_t = 0, l2[0]
        for w in range(1, 8):
            if l2[w] < min_t:
                min_t, min_w = l2[w], w
        t2[min_w], l2[min_w] = l2_tag, tick

        l3_set = line_addr & 0x7FF
        l3_tag = line_addr >> 11
        t3, l3 = self.l3_tags[l3_set], self.l3_lru[l3_set]
        for w in range(16):
            if t3[w] == l3_tag:
                l3[w] = tick
                self.l3_hits += 1
                return True
        self.l3_misses += 1
        min_w, min_t = 0, l3[0]
        for w in range(1, 16):
            if l3[w] < min_t:
                min_t, min_w = l3[w], w
        t3[min_w], l3[min_w] = l3_tag, tick
        return False


# ==============================================================================
# 4. Binary Discovery & Structured Symbol Table Parsers (PE / ELF / Mach-O)
# ==============================================================================

def _to_repo_relative(path_str: str) -> str:
    p = Path(path_str).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.name


def find_compiled_library() -> Optional[str]:
    explicit = os.environ.get("TOPOSNAIL_LIB")
    if explicit and os.path.isfile(explicit):
        return os.path.abspath(explicit)

    candidates = [
        REPO_ROOT / "rust" / "toposnail_rs" / "target" / "release" / "toposnail_rs.dll",
        REPO_ROOT / "rust" / "toposnail_rs" / "target" / "release" / "libtoposnail_rs.so",
        REPO_ROOT / "rust" / "toposnail_rs" / "target" / "release" / "libtoposnail_rs.dylib",
        REPO_ROOT / "target" / "release" / "toposnail_rs.dll",
        REPO_ROOT / "target" / "release" / "libtoposnail_rs.so",
        REPO_ROOT / "target" / "release" / "libtoposnail_rs.dylib",
        REPO_ROOT / "toposnail" / "toposnail_rs.dll",
        REPO_ROOT / "toposnail" / "libtoposnail_rs.so",
        REPO_ROOT / "toposnail" / "libtoposnail_rs.dylib",
    ]
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        for name in ("toposnail_rs.dll", "libtoposnail_rs.so", "libtoposnail_rs.dylib"):
            candidates.insert(0, Path(cargo_target) / "release" / name)

    existing = [str(c.resolve()) for c in candidates if c.is_file()]
    if existing:
        existing.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return existing[0]

    for m in glob.glob(str(REPO_ROOT / "**" / "*toposnail_rs.*"), recursive=True):
        if m.endswith((".dll", ".so", ".dylib")) and "release" in m:
            return os.path.abspath(m)
    return None


def _normalize_sym(name: str) -> str:
    """Strip Mach-O leading underscore and ELF symbol version suffixes."""
    base = name.split("@", 1)[0]
    return base[1:] if base.startswith("_") and not base.startswith("__") else base


def _parse_elf_symbols(content: bytes) -> Optional[Tuple[list[str], list[str]]]:
    """Parses ELF64 and ELF32 symbol tables (.dynsym and .symtab), returning (imported, exported)."""
    if len(content) < 52 or content[:4] != b"\x7fELF" or content[5] != 1:
        return None
    elf_class = content[4]
    try:
        imported_syms: list[str] = []
        exported_syms: list[str] = []
        found_symtab = False

        if elf_class == 2:
            if len(content) < 64:
                return None
            e_shoff = struct.unpack_from("<Q", content, 40)[0]
            e_shentsize = struct.unpack_from("<H", content, 58)[0]
            e_shnum = struct.unpack_from("<H", content, 60)[0]
            if e_shoff + e_shnum * e_shentsize > len(content):
                return None
            shdrs = [
                struct.unpack_from("<IIQQQQIIQQ", content, e_shoff + i * e_shentsize)
                for i in range(e_shnum)
            ]
            for sh in shdrs:
                sh_type, sh_offset, sh_size, sh_link, sh_entsize = sh[1], sh[4], sh[5], sh[6], sh[9]
                if sh_type in (2, 11) and 0 <= sh_link < len(shdrs):
                    str_sh = shdrs[sh_link]
                    str_off, str_sz = str_sh[4], str_sh[5]
                    if str_off + str_sz > len(content) or sh_offset + sh_size > len(content):
                        continue
                    found_symtab = True
                    strtab = content[str_off : str_off + str_sz]
                    step = sh_entsize if sh_entsize >= 24 else 24
                    for off in range(sh_offset, sh_offset + sh_size - step + 1, step):
                        st_name, _, _, st_shndx, _, _ = struct.unpack_from("<IBBHQQ", content, off)
                        if 0 < st_name < len(strtab):
                            end = strtab.find(b"\x00", st_name)
                            if end != -1:
                                base_name = strtab[st_name:end].decode("utf-8", errors="ignore").split("@", 1)[0]
                                if base_name:
                                    if st_shndx == 0:
                                        imported_syms.append(base_name)
                                    else:
                                        exported_syms.append(base_name)
        elif elf_class == 1:
            e_shoff = struct.unpack_from("<I", content, 32)[0]
            e_shentsize = struct.unpack_from("<H", content, 46)[0]
            e_shnum = struct.unpack_from("<H", content, 48)[0]
            if e_shoff + e_shnum * e_shentsize > len(content):
                return None
            shdrs32 = [
                struct.unpack_from("<IIIIIIIIII", content, e_shoff + i * e_shentsize)
                for i in range(e_shnum)
            ]
            for sh in shdrs32:
                sh_type, sh_offset, sh_size, sh_link, sh_entsize = sh[1], sh[4], sh[5], sh[6], sh[9]
                if sh_type in (2, 11) and 0 <= sh_link < len(shdrs32):
                    str_sh = shdrs32[sh_link]
                    str_off, str_sz = str_sh[4], str_sh[5]
                    if str_off + str_sz > len(content) or sh_offset + sh_size > len(content):
                        continue
                    found_symtab = True
                    strtab = content[str_off : str_off + str_sz]
                    step = sh_entsize if sh_entsize >= 16 else 16
                    for off in range(sh_offset, sh_offset + sh_size - step + 1, step):
                        st_name, _, _, _, _, st_shndx = struct.unpack_from("<IIIBBH", content, off)
                        if 0 < st_name < len(strtab):
                            end = strtab.find(b"\x00", st_name)
                            if end != -1:
                                base_name = strtab[st_name:end].decode("utf-8", errors="ignore").split("@", 1)[0]
                                if base_name:
                                    if st_shndx == 0:
                                        imported_syms.append(base_name)
                                    else:
                                        exported_syms.append(base_name)
        else:
            return None

        if not found_symtab:
            return None
        return imported_syms, exported_syms
    except Exception:
        return None


def _parse_macho_symbols(content: bytes) -> Optional[Tuple[list[str], list[str]]]:
    """Parses Mach-O 64-bit little-endian LC_SYMTAB (0x2), returning (imported, exported)."""
    if len(content) < 32:
        return None
    magic = struct.unpack_from("<I", content, 0)[0]
    if magic != 0xFEEDFACF:
        return None
    try:
        ncmds = struct.unpack_from("<I", content, 16)[0]
        off = 32
        imported_syms: list[str] = []
        exported_syms: list[str] = []
        found_symtab = False
        for _ in range(ncmds):
            if off + 8 > len(content):
                break
            cmd, cmdsize = struct.unpack_from("<II", content, off)
            if cmdsize < 8 or off + cmdsize > len(content):
                break
            if cmd == 0x2 and cmdsize >= 24:  # LC_SYMTAB
                symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", content, off + 8)
                if stroff + strsize <= len(content) and symoff + nsyms * 16 <= len(content):
                    found_symtab = True
                    strtab = content[stroff : stroff + strsize]
                    for i in range(nsyms):
                        n_strx, n_type, n_sect, _, _ = struct.unpack_from("<IBBHQ", content, symoff + i * 16)
                        if 0 < n_strx < len(strtab):
                            end = strtab.find(b"\x00", n_strx)
                            if end != -1:
                                raw = strtab[n_strx:end].decode("utf-8", errors="ignore")
                                if not raw:
                                    continue
                                norm = _normalize_sym(raw)
                                n_type_masked = n_type & 0x0E
                                if n_type_masked == 0x00 and n_sect == 0:
                                    imported_syms.append(norm)
                                elif n_type_masked == 0x0E:
                                    exported_syms.append(norm)
            off += cmdsize
        if not found_symtab:
            return None
        return imported_syms, exported_syms
    except Exception:
        return None


def _parse_pe_symbols(content: bytes) -> Optional[Tuple[list[str], list[str]]]:
    """Parses PE32/PE32+ import and export tables without third-party dependencies."""
    if len(content) < 64 or content[:2] != b"MZ":
        return None
    try:
        e_lfanew = struct.unpack_from("<I", content, 0x3C)[0]
        if e_lfanew + 24 > len(content) or content[e_lfanew : e_lfanew + 4] != b"PE\x00\x00":
            return None
        _, num_sections, _, _, _, size_opt_hdr, _ = struct.unpack_from("<HHIIIHH", content, e_lfanew + 4)
        opt_off = e_lfanew + 24
        if opt_off + size_opt_hdr > len(content) or size_opt_hdr < 96:
            return None
        magic = struct.unpack_from("<H", content, opt_off)[0]
        if magic == 0x20B:
            dd_off = opt_off + 112
            is_64 = True
        elif magic == 0x10B:
            dd_off = opt_off + 96
            is_64 = False
        else:
            return None
        if dd_off + 16 > opt_off + size_opt_hdr:
            return None

        export_rva, _ = struct.unpack_from("<II", content, dd_off)
        import_rva, _ = struct.unpack_from("<II", content, dd_off + 8)

        sec_base = opt_off + size_opt_hdr
        sections = []
        for i in range(num_sections):
            s_off = sec_base + i * 40
            if s_off + 40 > len(content):
                return None
            vsize, va, raw_size, raw_ptr = struct.unpack_from("<IIII", content, s_off + 8)
            sections.append((va, max(vsize, raw_size), raw_ptr))

        def rva_to_off(rva: int) -> Optional[int]:
            if rva == 0:
                return None
            for va, span, raw_ptr in sections:
                if va <= rva < va + span:
                    off = raw_ptr + (rva - va)
                    return off if 0 <= off < len(content) else None
            return rva if 0 <= rva < len(content) else None

        def read_cstr(off: Optional[int]) -> Optional[str]:
            if off is None or off < 0 or off >= len(content):
                return None
            end = content.find(b"\x00", off)
            if end == -1:
                return None
            return content[off:end].decode("utf-8", errors="ignore")

        imported_syms: list[str] = []
        exported_syms: list[str] = []

        if export_rva != 0:
            exp_off = rva_to_off(export_rva)
            if exp_off is not None and exp_off + 40 <= len(content):
                num_names, _, names_rva, _ = struct.unpack_from("<IIII", content, exp_off + 24)
                names_off = rva_to_off(names_rva)
                if names_off is not None:
                    for i in range(num_names):
                        if names_off + (i + 1) * 4 > len(content):
                            break
                        name_rva = struct.unpack_from("<I", content, names_off + i * 4)[0]
                        sym = read_cstr(rva_to_off(name_rva))
                        if sym:
                            exported_syms.append(sym)

        if import_rva != 0:
            imp_off = rva_to_off(import_rva)
            if imp_off is not None:
                while imp_off + 20 <= len(content):
                    orig_thunk, _, _, name_rva, first_thunk = struct.unpack_from("<IIIII", content, imp_off)
                    if orig_thunk == 0 and name_rva == 0 and first_thunk == 0:
                        break
                    thunk_rva = orig_thunk if orig_thunk != 0 else first_thunk
                    thunk_off = rva_to_off(thunk_rva)
                    step = 8 if is_64 else 4
                    ord_flag = (1 << 63) if is_64 else (1 << 31)
                    fmt = "<Q" if is_64 else "<I"
                    if thunk_off is not None:
                        while thunk_off + step <= len(content):
                            val = struct.unpack_from(fmt, content, thunk_off)[0]
                            if val == 0:
                                break
                            if (val & ord_flag) == 0:
                                hn_off = rva_to_off(val & 0x7FFFFFFF)
                                if hn_off is not None and hn_off + 2 < len(content):
                                    sym = read_cstr(hn_off + 2)
                                    if sym:
                                        imported_syms.append(sym)
                            thunk_off += step
                    imp_off += 20

        return imported_syms, exported_syms
    except Exception:
        return None


def _query_compiled_arena_size(binary_path: str) -> int:
    lib = ctypes.CDLL(binary_path)
    lib.toposnail_get_arena_size_bytes.restype = ctypes.c_size_t
    lib.toposnail_get_arena_size_bytes.argtypes = []
    return int(lib.toposnail_get_arena_size_bytes())


def static_audit_binary(binary_path: Optional[str]) -> Dict[str, Any]:
    if not binary_path or not os.path.isfile(binary_path):
        return {
            "audited": False,
            "binary_format": "MISSING",
            "target_binary": "MISSING_COMPILED_BINARY",
            "compiled_arena_size_bytes": 0,
            "heap_allocators_imported": [],
            "stepping_symbols_verified": [],
            "auxiliary_symbols_verified": [],
            "missing_stepping_symbols": list(ARENA_SPEC["stepping_symbols"]),
            "dynamic_allocations_detected": -1,
            "status": "BINARY_NOT_FOUND",
        }

    with open(binary_path, "rb") as f:
        content = f.read()

    binary_format = "UNKNOWN"
    parsed: Optional[Tuple[list[str], list[str]]] = None
    if content[:2] == b"MZ":
        binary_format = "PE"
        parsed = _parse_pe_symbols(content)
    elif content[:4] == b"\x7fELF":
        binary_format = "ELF"
        parsed = _parse_elf_symbols(content)
    elif len(content) >= 4 and struct.unpack_from("<I", content, 0)[0] == 0xFEEDFACF:
        binary_format = "MACH-O"
        parsed = _parse_macho_symbols(content)

    if parsed is None:
        return {
            "audited": False,
            "binary_format": binary_format,
            "target_binary": _to_repo_relative(binary_path),
            "compiled_arena_size_bytes": 0,
            "heap_allocators_imported": [],
            "stepping_symbols_verified": [],
            "auxiliary_symbols_verified": [],
            "missing_stepping_symbols": list(ARENA_SPEC["stepping_symbols"]),
            "dynamic_allocations_detected": -1,
            "status": "UNSUPPORTED_BINARY_FORMAT",
        }

    imported_syms, exported_syms = parsed
    imported_allocs = sorted({
        sym for sym in imported_syms
        if sym.lower() in FORBIDDEN_ALLOCATORS
    })
    exported_set = set(exported_syms)

    stepping_verified = [s for s in ARENA_SPEC["stepping_symbols"] if s in exported_set]
    missing_stepping = [s for s in ARENA_SPEC["stepping_symbols"] if s not in exported_set]
    auxiliary_verified = [s for s in ARENA_SPEC["auxiliary_symbols"] if s in exported_set]

    compiled_arena_size = _query_compiled_arena_size(binary_path)
    size_ok = (
        compiled_arena_size == ARENA_SPEC["nominal_size_bytes"]
        and compiled_arena_size <= ARENA_SPEC["max_size_bytes"]
    )

    if imported_allocs:
        status = "FAIL_LEAKED_HEAP_ALLOCATORS"
    elif missing_stepping:
        status = "FAIL_MISSING_EXPORTED_SYMBOLS"
    elif not size_ok:
        status = "FAIL_ARENA_SIZE_MISMATCH"
    else:
        status = "ZERO_DYNAMIC_ALLOCATIONS_VERIFIED"

    return {
        "audited": True,
        "binary_format": binary_format,
        "target_binary": _to_repo_relative(binary_path),
        "binary_size_bytes": os.path.getsize(binary_path),
        "compiled_arena_size_bytes": compiled_arena_size,
        "arena_size_matches_spec": size_ok,
        "heap_allocators_imported": imported_allocs,
        "stepping_symbols_verified": stepping_verified,
        "auxiliary_symbols_verified": auxiliary_verified,
        "missing_stepping_symbols": missing_stepping,
        "dynamic_allocations_detected": len(imported_allocs),
        "status": status,
    }


# ==============================================================================
# 5. Full Cache-Simulation & Binary Verification Runner
# ==============================================================================

def verify_bcm2712_arena(
    num_references: int = 50_000_000,
    output_path: str = "results/bcm2712_cache_receipts.json",
    no_write: bool = False,
) -> Dict[str, Any]:
    print("=" * 80)
    print("Broadcom BCM2712 Cortex-A76 Cache-Geometry Simulator & Allocator Auditor")
    print("Methodology: 50M-reference cache simulation against Broadcom BCM2712 geometry")
    print("             (not measured on physical Raspberry Pi 5 hardware).")
    print(f"Target Arena: {ARENA_SPEC['arena_struct']} ({ARENA_SPEC['nominal_size_bytes']:,} B / {ARENA_SPEC['nominal_size_bytes']/1024:.2f} KB)")
    print(f"Simulation Load: {num_references:,} memory references")
    print("=" * 80)

    lib_path = find_compiled_library()
    print(f"[Audit] Binary shared library target: {_to_repo_relative(lib_path) if lib_path else 'NOT FOUND'}")
    audit_res = static_audit_binary(lib_path)
    print(f"[Audit] Binary format: {audit_res['binary_format']}")
    print(f"[Audit] Compiled sizeof(TopoStateArena): {audit_res['compiled_arena_size_bytes']:,} B")
    print(f"[Audit] Imported dynamic heap allocators: {audit_res['heap_allocators_imported']}")
    print(f"[Audit] Exported C-ABI symbols: {len(audit_res['stepping_symbols_verified'])} / {len(ARENA_SPEC['stepping_symbols'])}")
    print(f"[Audit] Allocator audit status: {audit_res['status']}")

    if audit_res["status"] != "ZERO_DYNAMIC_ALLOCATIONS_VERIFIED":
        raise RuntimeError(f"Static binary audit failed: {audit_res['status']} ({audit_res})")

    arena_size_bytes = int(audit_res["compiled_arena_size_bytes"])
    compulsory_lines = (arena_size_bytes + 63) // 64

    rust_lib = build_or_load_rust_kernel()
    if rust_lib is not None:
        print("[Engine] Fast native Rust C-ABI cache hierarchy simulator loaded.")
        telemetry = CTypesTelemetry()
        t0 = time.perf_counter()
        rc = rust_lib.simulate_triad_arena_workload(
            ctypes.c_uint64(arena_size_bytes),
            ctypes.c_uint64(num_references),
            ctypes.byref(telemetry),
        )
        wall_time = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"Rust simulation kernel returned error code {rc}")
        total_refs = int(telemetry.total_refs)
        l1d_hits = int(telemetry.l1d_hits)
        l1d_misses = int(telemetry.l1d_misses)
        l2_hits = int(telemetry.l2_hits)
        l2_misses = int(telemetry.l2_misses)
        l3_hits = int(telemetry.l3_hits)
        l3_misses = int(telemetry.l3_misses)
        lld_miss_rate = float(telemetry.lld_miss_rate_pct)
    else:
        print("[Engine] Using pure-Python cache simulation fallback (scaled references)...")
        py_refs = min(num_references, 1_000_000)
        hier = PythonCacheHierarchy()
        t0 = time.perf_counter()
        addr = 0
        for _ in range(py_refs):
            addr = (addr + 64) % arena_size_bytes
            hier.access(addr)
        wall_time = time.perf_counter() - t0
        total_refs = hier.total_refs
        l1d_hits = hier.l1_hits
        l1d_misses = hier.l1_misses
        l2_hits = hier.l2_hits
        l2_misses = hier.l2_misses
        l3_hits = hier.l3_hits
        l3_misses = hier.l3_misses
        lld_miss_rate = (l3_misses / total_refs) * 100.0

    capacity_evictions = max(0, l3_misses - compulsory_lines)
    throughput = total_refs / max(1e-6, wall_time)
    l1d_hit_rate = (l1d_hits / max(1, total_refs)) * 100.0
    l2_hit_rate = (l2_hits / max(1, l1d_misses)) * 100.0 if l1d_misses > 0 else 100.0
    l3_hit_rate = (l3_hits / max(1, l2_misses)) * 100.0 if l2_misses > 0 else 100.0
    target_lld_miss_rate = 0.05
    target_achieved = (lld_miss_rate < target_lld_miss_rate) and (capacity_evictions == 0)
    allocator_passed = audit_res["status"] == "ZERO_DYNAMIC_ALLOCATIONS_VERIFIED"

    print(f"[Results] Simulated {total_refs:,} refs in {wall_time:.3f} s ({throughput:,.0f} refs/s)")
    print(f"  L1d Hit Rate: {l1d_hit_rate:.2f}% (Hits: {l1d_hits:,}, Misses: {l1d_misses:,})")
    print(f"  L2  Hit Rate: {l2_hit_rate:.2f}% (Hits: {l2_hits:,}, Misses: {l2_misses:,})")
    print(f"  L3  Hit Rate: {l3_hit_rate:.2f}% (Hits: {l3_hits:,}, Misses: {l3_misses:,})")
    print(f"  Compulsory Cold-Start Lines: {compulsory_lines:,} | Capacity Evictions: {capacity_evictions:,}")
    print(f"  LLd Miss Rate: {lld_miss_rate:.5f}% (Target: < {target_lld_miss_rate}%) -> {'PASS' if target_achieved else 'FAIL'}")

    receipts: Dict[str, Any] = {
        "schema_version": "1.1.0",
        "verifier": "Broadcom BCM2712 Cortex-A76 Cache-Geometry Simulator & Allocator Auditor (scripts/verify_bcm2712_arena.py)",
        "methodology": "50M-reference cache simulation against Broadcom BCM2712 geometry (not measured on physical Raspberry Pi 5 hardware)",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware_target": BCM2712_SPECS["hardware_target"],
        "cpu_core": BCM2712_SPECS["cpu_core"],
        "bcm2712_cache_geometry": BCM2712_SPECS,
        "arenas": {
            "toposnail": {
                "arena_struct": ARENA_SPEC["arena_struct"],
                "spoke": ARENA_SPEC["spoke"],
                "description": ARENA_SPEC["description"],
                "arena_size_bytes": arena_size_bytes,
                "arena_size_kb": arena_size_bytes / 1024.0,
                "arena_cache_lines": compulsory_lines,
                "arena_max_ceiling_bytes": ARENA_SPEC["max_size_bytes"],
                "arena_alignment_bytes": ARENA_SPEC["alignment_bytes"],
                "total_references": total_refs,
                "simulation_wall_time_sec": round(wall_time, 4),
                "throughput_refs_per_sec": round(throughput, 1),
                "l1d": {
                    "hits": l1d_hits,
                    "misses": l1d_misses,
                    "hit_rate_pct": round(l1d_hit_rate, 2),
                },
                "l2": {
                    "hits": l2_hits,
                    "misses": l2_misses,
                    "hit_rate_pct": round(l2_hit_rate, 2),
                },
                "l3": {
                    "hits": l3_hits,
                    "misses": l3_misses,
                    "compulsory_cold_lines": compulsory_lines,
                    "capacity_evictions": capacity_evictions,
                    "hit_rate_pct": round(l3_hit_rate, 2),
                },
                "lld_miss_rate_pct": round(lld_miss_rate, 5),
                "target_lld_miss_rate_pct": target_lld_miss_rate,
                "target_achieved": target_achieved,
                "allocator_static_audit": audit_res,
            }
        },
        "summary": {
            "total_arenas_verified": 1,
            "total_references_simulated": total_refs,
            "mean_lld_miss_rate_pct": round(lld_miss_rate, 5),
            "max_lld_miss_rate_pct": round(lld_miss_rate, 5),
            "target_threshold_pct": target_lld_miss_rate,
            "capacity_evictions": capacity_evictions,
            "all_cache_targets_passed": target_achieved,
            "all_allocator_audits_passed": allocator_passed,
            "overall_verification_status": "PASS" if (target_achieved and allocator_passed) else "FAIL",
        },
    }

    if not no_write:
        out_file = Path(output_path)
        if not out_file.is_absolute():
            out_file = REPO_ROOT / out_file
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
        print(f"\n[Saved] Receipts successfully written to: {_to_repo_relative(str(out_file))}")
    else:
        print("\n[Read-Only] --no-write set; receipts verified without mutating disk.")

    assert target_achieved, (
        f"LLd miss rate {lld_miss_rate:.5f}% (evictions={capacity_evictions}) failed target < {target_lld_miss_rate}%!"
    )
    assert allocator_passed, f"Static binary allocator audit failed: {audit_res}"
    return receipts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BCM2712 Cache-Geometry Simulator & Allocator Auditor for TopoSnail")
    parser.add_argument("--refs", type=int, default=50_000_000, help="Number of memory references to simulate")
    parser.add_argument("--output", type=str, default="results/bcm2712_cache_receipts.json", help="Output JSON receipt path")
    parser.add_argument("--no-write", action="store_true", help="Verify without writing JSON receipt file (CI mode)")
    args = parser.parse_args()

    res = verify_bcm2712_arena(
        num_references=args.refs,
        output_path=args.output,
        no_write=args.no_write,
    )
    if not (res["summary"]["all_cache_targets_passed"] and res["summary"]["all_allocator_audits_passed"]):
        sys.exit(1)
    sys.exit(0)
