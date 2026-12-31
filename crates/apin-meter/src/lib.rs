//! `apin-meter`: 23-symbol BridgeStan 2.9 C-ABI atomic metering and budget-enforcement proxy
//! (plus legacy alias `bs_log_density_hvp` and R shims `bs_log_density_hessian_R` /
//! `bs_log_density_hessian_vector_product_R`).
//!
//! Designed to be `dlopen`-ed transparently as a drop-in BridgeStan `.so` by `nutpie`,
//! `walnutpie`, `numenomics-stan`, or any BridgeStan 2.9 caller while enforcing hard evaluation
//! budgets, counting non-finite outputs, and serializing non-`STAN_THREADS=true` Stan models.
//!
//! ## Gradient-equivalent cost model
//!
//! Budget enforcement (`MAX_EVALS`) and `apin_meter_get_total_evals()` charge:
//! - `bs_log_density`: `1` evaluation
//! - `bs_log_density_gradient`: `1` gradient-equivalent
//! - `bs_log_density_hessian_vector_product` (and `_hvp` / `_R`):
//!   `HVP_GRAD_EQUIV_COST = 2` gradient-equivalents (conservative forward-over-reverse AD /
//!   central finite-difference cost matching `bridgestan.h`)
//! - `bs_log_density_hessian` (and `_R`):
//!   `dim * HVP_GRAD_EQUIV_COST = 2 * dim` gradient-equivalents, where
//!   `dim = bs_param_unc_num(model)`

//! ## C-ABI v2 Sharded Counter Contract
//!
//! To eliminate 4-core cache-line contention on the hot path, `apin-meter` ABI v2
//! (`apin_meter_abi_version() == 2`) accumulates hot-path evaluation counts in per-thread
//! 128-byte cache-line-isolated shards (`ShardCounters`). Callers must read counters through
//! the snapshot C-ABI getters (`apin_meter_get_counts`, `apin_meter_get_total_evals`,
//! `apin_meter_get_grad_equiv_evals`, `apin_meter_get_hessian_grad_equiv`,
//! `apin_meter_write_counts_file`), or call `apin_meter_sync_counts()` before reading any
//! exported `BS_METER_*` static directly via `dlsym`. All control transitions
//! (`apin_meter_set_budget`, `apin_meter_reset_counts`, `apin_meter_configure`, and snapshots)
//! quiesce every shard under `CONTROL_LOCK` so concurrent budget transitions never erase
//! reservations or lose passive increments.

#![allow(non_upper_case_globals)]
#![allow(clippy::missing_safety_doc)]

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_int, c_uint, c_void};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// C-ABI version exported by `apin_meter_abi_version()`.
/// - v1: unpadded global `SeqCst` statics updated inline on every call.
/// - v2: cache-line-padded sharded per-thread hot counters synchronized via `apin_meter_get_*`
///   / `apin_meter_sync_counts()`.
pub const APIN_METER_ABI_VERSION: u32 = 2;

// ---------------------------------------------------------------------------
// Cache-Line Padding & Sharded Per-Thread Hot-Path Counters
// ---------------------------------------------------------------------------

/// 64-byte cache-line-padded `AtomicU64` with `#[repr(C, align(64))]` so the inner
/// `AtomicU64` sits at byte offset 0 (preserving direct `dlsym` C-ABI reads) while
/// guaranteeing no two exported counters share a cache line.
#[repr(C, align(64))]
pub struct CachePaddedAtomicU64 {
    value: AtomicU64,
}

impl CachePaddedAtomicU64 {
    pub const fn new(v: u64) -> Self {
        Self {
            value: AtomicU64::new(v),
        }
    }

    #[inline]
    pub fn load(&self, order: Ordering) -> u64 {
        self.value.load(order)
    }

    #[inline]
    pub fn store(&self, val: u64, order: Ordering) {
        self.value.store(val, order);
    }

    #[inline]
    pub fn fetch_add(&self, val: u64, order: Ordering) -> u64 {
        self.value.fetch_add(val, order)
    }

    #[inline]
    pub fn compare_exchange_weak(
        &self,
        current: u64,
        new: u64,
        success: Ordering,
        failure: Ordering,
    ) -> Result<u64, u64> {
        self.value
            .compare_exchange_weak(current, new, success, failure)
    }
}

#[repr(C, align(64))]
struct CachePadded<T>(T);

impl<T> CachePadded<T> {
    const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Number of cache-line-padded per-thread counter shards (eliminates 4-core false & true sharing).
pub const METER_COUNTER_SHARDS: usize = 64;

/// Per-thread counter shard (`#[repr(C, align(128))]` = 128 bytes = 2 full 64-byte cache lines).
/// `busy` acts as a thread-local quiescent-state reader counter for asymmetric control barriers
/// (`apin_meter_set_budget`, `apin_meter_reset_counts`, `snapshot_and_sync_counts`), avoiding any
/// global reader lock contention on the hot path.
#[repr(C, align(128))]
struct ShardCounters {
    busy: AtomicU64,
    log_density: AtomicU64,
    log_density_gradient: AtomicU64,
    log_density_hessian: AtomicU64,
    log_density_hessian_grad_equiv: AtomicU64,
    log_density_hvp: AtomicU64,
    param_constrain: AtomicU64,
    param_unconstrain: AtomicU64,
    nan_inf_rejects: AtomicU64,
}

impl ShardCounters {
    const fn new() -> Self {
        Self {
            busy: AtomicU64::new(0),
            log_density: AtomicU64::new(0),
            log_density_gradient: AtomicU64::new(0),
            log_density_hessian: AtomicU64::new(0),
            log_density_hessian_grad_equiv: AtomicU64::new(0),
            log_density_hvp: AtomicU64::new(0),
            param_constrain: AtomicU64::new(0),
            param_unconstrain: AtomicU64::new(0),
            nan_inf_rejects: AtomicU64::new(0),
        }
    }

    fn reset(&self) {
        self.log_density.store(0, Ordering::Relaxed);
        self.log_density_gradient.store(0, Ordering::Relaxed);
        self.log_density_hessian.store(0, Ordering::Relaxed);
        self.log_density_hessian_grad_equiv
            .store(0, Ordering::Relaxed);
        self.log_density_hvp.store(0, Ordering::Relaxed);
        self.param_constrain.store(0, Ordering::Relaxed);
        self.param_unconstrain.store(0, Ordering::Relaxed);
        self.nan_inf_rejects.store(0, Ordering::Relaxed);
    }
}

const _: () = {
    assert!(std::mem::align_of::<CachePaddedAtomicU64>() == 64);
    assert!(std::mem::size_of::<CachePaddedAtomicU64>() == 64);
    assert!(std::mem::align_of::<ShardCounters>() == 128);
    assert!(std::mem::size_of::<ShardCounters>() == 128);
};

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_SHARD: ShardCounters = ShardCounters::new();
static COUNTER_SHARDS: [ShardCounters; METER_COUNTER_SHARDS] = [EMPTY_SHARD; METER_COUNTER_SHARDS];
static NEXT_SHARD_ID: CachePadded<AtomicUsize> = CachePadded::new(AtomicUsize::new(0));
static CONTROL_LOCK: Mutex<()> = Mutex::new(());
static CONTROL_PAUSED: CachePadded<AtomicBool> = CachePadded::new(AtomicBool::new(false));

thread_local! {
    static THREAD_SHARD_IDX: usize =
        NEXT_SHARD_ID.fetch_add(1, Ordering::Relaxed) % METER_COUNTER_SHARDS;
}

#[inline]
fn current_shard() -> &'static ShardCounters {
    let idx = THREAD_SHARD_IDX.with(|&i| i);
    &COUNTER_SHARDS[idx]
}

/// Short-lived per-shard critical section (~few ns; never held across Stan `.so` calls or locks).
struct ShardGuard(&'static ShardCounters);

impl ShardGuard {
    #[inline]
    fn enter() -> Self {
        let shard = current_shard();
        loop {
            // Dekker store-load ordering paired with `ControlQuiesceGuard::enter()`:
            // ensures control either waits for this shard section to exit, or we observe
            // `CONTROL_PAUSED == true` and yield before touching counters/reservations.
            shard.busy.fetch_add(1, Ordering::SeqCst);
            if !CONTROL_PAUSED.load(Ordering::SeqCst) {
                return Self(shard);
            }
            shard.busy.fetch_sub(1, Ordering::Release);
            while CONTROL_PAUSED.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
        }
    }
}

impl Drop for ShardGuard {
    #[inline]
    fn drop(&mut self) {
        self.0.busy.fetch_sub(1, Ordering::Release);
    }
}

/// Exclusive control-plane guard: serializes snapshots, resets, and budget transitions while
/// draining all active `ShardGuard` sections so no concurrent reservation or passive increment
/// can race with `TOTAL_EVALS`, `MAX_EVALS`, or shard aggregation.
struct ControlQuiesceGuard<'a> {
    _lock: MutexGuard<'a, ()>,
}

impl<'a> ControlQuiesceGuard<'a> {
    fn enter() -> Self {
        let lock = CONTROL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        CONTROL_PAUSED.store(true, Ordering::SeqCst);
        for shard in &COUNTER_SHARDS {
            while shard.busy.load(Ordering::SeqCst) != 0 {
                std::hint::spin_loop();
            }
        }
        Self { _lock: lock }
    }
}

impl Drop for ControlQuiesceGuard<'_> {
    fn drop(&mut self) {
        CONTROL_PAUSED.store(false, Ordering::Release);
    }
}

// ---------------------------------------------------------------------------
// BridgeStan 2.9.0 Version Globals (3 symbols)
// ---------------------------------------------------------------------------

#[no_mangle]
pub static bs_major_version: c_int = 2;

#[no_mangle]
pub static bs_minor_version: c_int = 9;

#[no_mangle]
pub static bs_patch_version: c_int = 0;

// ---------------------------------------------------------------------------
// Exported Atomic Counters & Control API (each isolated on its own 64-byte cache line)
// ---------------------------------------------------------------------------

#[no_mangle]
pub static BS_METER_CALLS_LOG_DENSITY: CachePaddedAtomicU64 = CachePaddedAtomicU64::new(0);

#[no_mangle]
pub static BS_METER_CALLS_LOG_DENSITY_GRADIENT: CachePaddedAtomicU64 = CachePaddedAtomicU64::new(0);

#[no_mangle]
pub static BS_METER_CALLS_LOG_DENSITY_HESSIAN: CachePaddedAtomicU64 = CachePaddedAtomicU64::new(0);

#[no_mangle]
pub static BS_METER_CALLS_LOG_DENSITY_HVP: CachePaddedAtomicU64 = CachePaddedAtomicU64::new(0);

#[no_mangle]
pub static BS_METER_CALLS_PARAM_CONSTRAIN: CachePaddedAtomicU64 = CachePaddedAtomicU64::new(0);

#[no_mangle]
pub static BS_METER_CALLS_PARAM_UNCONSTRAIN: CachePaddedAtomicU64 = CachePaddedAtomicU64::new(0);

#[no_mangle]
pub static BS_METER_NAN_INF_REJECTS: CachePaddedAtomicU64 = CachePaddedAtomicU64::new(0);

#[no_mangle]
pub static BS_METER_BUDGET_REJECTS: CachePaddedAtomicU64 = CachePaddedAtomicU64::new(0);

/// Gradient-equivalent cost of one `bs_log_density_hessian_vector_product` (or alias
/// `bs_log_density_hvp` / `_R`) call under the conservative forward-over-reverse AD /
/// central finite-difference convention:
///   `1 HVP = 2 gradient-equivalents`.
pub const HVP_GRAD_EQUIV_COST: u64 = 2;

#[no_mangle]
pub static BS_METER_HVP_GRAD_EQUIV_COST: u64 = HVP_GRAD_EQUIV_COST;

/// Gradient-equivalent cost of one full `bs_log_density_hessian` (or `_R`) call on a model
/// with `dim = bs_param_unc_num(model)` unconstrained parameters:
///   `1 full Hessian = dim * 1 HVP = dim * 2 gradient-equivalents`.
#[inline]
pub const fn hessian_grad_equiv_cost(dim: usize) -> u64 {
    (dim as u64).saturating_mul(HVP_GRAD_EQUIV_COST)
}

#[no_mangle]
pub static BS_METER_CALLS_LOG_DENSITY_HESSIAN_GRAD_EQUIV: CachePaddedAtomicU64 =
    CachePaddedAtomicU64::new(0);

#[no_mangle]
pub static BS_METER_GRAD_EQUIV_EVALS: CachePaddedAtomicU64 = CachePaddedAtomicU64::new(0);

static TOTAL_EVALS: CachePaddedAtomicU64 = CachePaddedAtomicU64::new(0);
static MAX_EVALS: CachePaddedAtomicU64 = CachePaddedAtomicU64::new(0);
static BUDGET_SET_BY_API: CachePadded<AtomicBool> = CachePadded::new(AtomicBool::new(false));
static PRINT_CALLBACK: CachePadded<AtomicUsize> = CachePadded::new(AtomicUsize::new(0));
static COUNTS_EXIT_REGISTERED: CachePadded<AtomicBool> = CachePadded::new(AtomicBool::new(false));
static FLUSH_SEQ: CachePaddedAtomicU64 = CachePaddedAtomicU64::new(0);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApinMeterCounts {
    pub log_density: u64,
    pub log_density_gradient: u64,
    pub log_density_hessian: u64,
    pub log_density_hvp: u64,
    pub param_constrain: u64,
    pub param_unconstrain: u64,
    pub nan_inf_rejects: u64,
    pub budget_rejects: u64,
}

// ---------------------------------------------------------------------------
// Underlying BridgeStan 2.9 Function Pointer Types
// ---------------------------------------------------------------------------

type BsModelConstructFn =
    unsafe extern "C" fn(*const c_char, c_uint, *mut *mut c_char) -> *mut c_void;
type BsModelDestructFn = unsafe extern "C" fn(*mut c_void);
type BsFreeErrorMsgFn = unsafe extern "C" fn(*mut c_char);
type BsNameFn = unsafe extern "C" fn(*const c_void) -> *const c_char;
type BsModelInfoFn = unsafe extern "C" fn(*const c_void) -> *const c_char;
type BsParamUncNumFn = unsafe extern "C" fn(*const c_void) -> c_int;
type BsParamNumFn = unsafe extern "C" fn(*const c_void, bool, bool) -> c_int;
type BsParamNamesFn = unsafe extern "C" fn(*const c_void, bool, bool) -> *const c_char;
type BsParamUncNamesFn = unsafe extern "C" fn(*const c_void) -> *const c_char;
type BsLogDensityFn = unsafe extern "C" fn(
    *const c_void,
    bool,
    bool,
    *const c_double,
    *mut c_double,
    *mut *mut c_char,
) -> c_int;
type BsLogDensityGradientFn = unsafe extern "C" fn(
    *const c_void,
    bool,
    bool,
    *const c_double,
    *mut c_double,
    *mut c_double,
    *mut *mut c_char,
) -> c_int;
type BsLogDensityHessianFn = unsafe extern "C" fn(
    *const c_void,
    bool,
    bool,
    *const c_double,
    *mut c_double,
    *mut c_double,
    *mut c_double,
    *mut *mut c_char,
) -> c_int;
type BsLogDensityHvpFn = unsafe extern "C" fn(
    *const c_void,
    bool,
    bool,
    *const c_double,
    *const c_double,
    *mut c_double,
    *mut c_double,
    *mut *mut c_char,
) -> c_int;
type BsParamConstrainFn = unsafe extern "C" fn(
    *const c_void,
    bool,
    bool,
    *const c_double,
    *mut c_double,
    *mut c_void,
    *mut *mut c_char,
) -> c_int;
type BsParamUnconstrainFn =
    unsafe extern "C" fn(*const c_void, *const c_double, *mut c_double, *mut *mut c_char) -> c_int;
type BsParamUnconstrainJsonFn =
    unsafe extern "C" fn(*const c_void, *const c_char, *mut c_double, *mut *mut c_char) -> c_int;
type BsParamInitializeFn = unsafe extern "C" fn(
    *const c_void,
    *const c_char,
    *mut c_void,
    c_double,
    c_int,
    bool,
    *mut c_double,
    *mut *mut c_char,
) -> c_int;
type BsRngConstructFn = unsafe extern "C" fn(c_uint, *mut *mut c_char) -> *mut c_void;
type BsRngDestructFn = unsafe extern "C" fn(*mut c_void);
type BsSetPrintCallbackFn = unsafe extern "C" fn(*const c_void, *mut *mut c_char) -> c_int;

struct RealLib {
    handle: *mut c_void,
    serial_lock: Mutex<()>,
    bs_model_construct: BsModelConstructFn,
    bs_model_destruct: BsModelDestructFn,
    bs_free_error_msg: BsFreeErrorMsgFn,
    bs_name: BsNameFn,
    bs_model_info: BsModelInfoFn,
    bs_param_unc_num: BsParamUncNumFn,
    bs_param_num: BsParamNumFn,
    bs_param_names: BsParamNamesFn,
    bs_param_unc_names: BsParamUncNamesFn,
    bs_log_density: BsLogDensityFn,
    bs_log_density_gradient: BsLogDensityGradientFn,
    bs_log_density_hessian: BsLogDensityHessianFn,
    bs_log_density_hvp: BsLogDensityHvpFn,
    bs_param_constrain: BsParamConstrainFn,
    bs_param_unconstrain: BsParamUnconstrainFn,
    bs_param_unconstrain_json: BsParamUnconstrainJsonFn,
    bs_param_initialize: Option<BsParamInitializeFn>,
    bs_rng_construct: BsRngConstructFn,
    bs_rng_destruct: BsRngDestructFn,
    bs_set_print_callback: Option<BsSetPrintCallbackFn>,
}

unsafe impl Send for RealLib {}
unsafe impl Sync for RealLib {}

impl Drop for RealLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Result<T, String> {
    // Clear any previous dlerror before dlsym.
    let _ = libc::dlerror();
    let ptr = libc::dlsym(handle, name.as_ptr() as *const c_char);
    if ptr.is_null() {
        let err_ptr = libc::dlerror();
        let detail = if err_ptr.is_null() {
            "symbol not found".to_string()
        } else {
            CStr::from_ptr(err_ptr).to_string_lossy().into_owned()
        };
        let sym_name = CStr::from_bytes_with_nul(name)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "<invalid>".to_string());
        return Err(format!("apin_meter: missing symbol {sym_name}: {detail}"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

impl RealLib {
    fn load(path: &str) -> Result<Self, String> {
        let c_path = CString::new(path)
            .map_err(|_| "apin_meter: real_so_path contains interior NUL".to_string())?;
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let err_ptr = unsafe { libc::dlerror() };
            let detail = if err_ptr.is_null() {
                "unknown dlopen failure".to_string()
            } else {
                unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() }
            };
            return Err(format!("apin_meter: dlopen({path}) failed: {detail}"));
        }

        let init = (|| -> Result<Self, String> {
            unsafe {
                let bs_log_density_hvp = match load_sym::<BsLogDensityHvpFn>(
                    handle,
                    b"bs_log_density_hessian_vector_product\0",
                ) {
                    Ok(f) => f,
                    Err(_) => load_sym::<BsLogDensityHvpFn>(handle, b"bs_log_density_hvp\0")?,
                };
                let bs_set_print_callback =
                    load_sym::<BsSetPrintCallbackFn>(handle, b"bs_set_print_callback\0").ok();
                let lib = Self {
                    handle,
                    serial_lock: Mutex::new(()),
                    bs_model_construct: load_sym(handle, b"bs_model_construct\0")?,
                    bs_model_destruct: load_sym(handle, b"bs_model_destruct\0")?,
                    bs_free_error_msg: load_sym(handle, b"bs_free_error_msg\0")?,
                    bs_name: load_sym(handle, b"bs_name\0")?,
                    bs_model_info: load_sym(handle, b"bs_model_info\0")?,
                    bs_param_unc_num: load_sym(handle, b"bs_param_unc_num\0")?,
                    bs_param_num: load_sym(handle, b"bs_param_num\0")?,
                    bs_param_names: load_sym(handle, b"bs_param_names\0")?,
                    bs_param_unc_names: load_sym(handle, b"bs_param_unc_names\0")?,
                    bs_log_density: load_sym(handle, b"bs_log_density\0")?,
                    bs_log_density_gradient: load_sym(handle, b"bs_log_density_gradient\0")?,
                    bs_log_density_hessian: load_sym(handle, b"bs_log_density_hessian\0")?,
                    bs_log_density_hvp,
                    bs_param_constrain: load_sym(handle, b"bs_param_constrain\0")?,
                    bs_param_unconstrain: load_sym(handle, b"bs_param_unconstrain\0")?,
                    bs_param_unconstrain_json: load_sym(handle, b"bs_param_unconstrain_json\0")?,
                    bs_param_initialize: load_sym(handle, b"bs_param_initialize\0").ok(),
                    bs_rng_construct: load_sym(handle, b"bs_rng_construct\0")?,
                    bs_rng_destruct: load_sym(handle, b"bs_rng_destruct\0")?,
                    bs_set_print_callback,
                };
                // Forward any print callback that was configured before this .so was loaded.
                let cb = PRINT_CALLBACK.load(Ordering::Relaxed);
                if cb != 0 {
                    if let Some(f) = lib.bs_set_print_callback {
                        let mut err: *mut c_char = ptr::null_mut();
                        let _ = f(cb as *const c_void, &mut err as *mut *mut c_char);
                        if !err.is_null() {
                            (lib.bs_free_error_msg)(err);
                        }
                    }
                }
                Ok(lib)
            }
        })();

        if init.is_err() {
            unsafe {
                libc::dlclose(handle);
            }
        }
        init
    }
}

// ---------------------------------------------------------------------------
// Global Registries (Library Cache, Active Models/RNGs, Error Ownership)
// ---------------------------------------------------------------------------

struct LibRegistry {
    configured_path: Option<String>,
    default_lib: Option<Arc<RealLib>>,
    libs_by_path: Option<HashMap<String, Arc<RealLib>>>,
}

impl LibRegistry {
    const fn new() -> Self {
        Self {
            configured_path: None,
            default_lib: None,
            libs_by_path: None,
        }
    }
}

static LIB_REGISTRY: Mutex<LibRegistry> = Mutex::new(LibRegistry::new());
static ACTIVE_MODELS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static ACTIVE_RNGS: Mutex<Option<HashMap<usize, Arc<RealLib>>>> = Mutex::new(None);
static PROXY_ERRORS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static REAL_ERRORS: Mutex<Option<HashMap<usize, Arc<RealLib>>>> = Mutex::new(None);

fn get_or_load_lib(path: &str) -> Result<Arc<RealLib>, String> {
    if path.is_empty() {
        return Err("apin_meter: real_so_path must not be empty".to_string());
    }
    {
        let reg = LIB_REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(lib) = reg.libs_by_path.as_ref().and_then(|m| m.get(path)) {
            return Ok(Arc::clone(lib));
        }
    }
    // Load outside the lock so dlopen doesn't block other lookups.
    let loaded = Arc::new(RealLib::load(path)?);
    let mut reg = LIB_REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    let entry = Arc::clone(
        reg.libs_by_path
            .get_or_insert_with(HashMap::new)
            .entry(path.to_string())
            .or_insert_with(|| Arc::clone(&loaded)),
    );
    if reg.default_lib.is_none() {
        reg.default_lib = Some(Arc::clone(&entry));
    }
    Ok(entry)
}

fn resolve_default_lib() -> Result<Arc<RealLib>, String> {
    let configured = {
        let reg = LIB_REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref p) = reg.configured_path {
            Some(p.clone())
        } else if let Some(ref lib) = reg.default_lib {
            return Ok(Arc::clone(lib));
        } else {
            None
        }
    };
    if let Some(path) = configured {
        return get_or_load_lib(&path);
    }
    match std::env::var("APIN_METER_REAL_SO") {
        Ok(p) if !p.is_empty() => get_or_load_lib(&p),
        _ => Err(
            "apin_meter: no real BridgeStan .so configured (set APIN_METER_REAL_SO, call apin_meter_configure, or pass __apin_real_so envelope)"
                .to_string(),
        ),
    }
}

struct MeteredModel {
    real_model: *mut c_void,
    lib: Arc<RealLib>,
    dim: usize,
    stan_threads: bool,
}

unsafe impl Send for MeteredModel {}
unsafe impl Sync for MeteredModel {}

/// Allocate a C-string via `libc::malloc` and track it in `PROXY_ERRORS` so
/// `bs_free_error_msg` frees it with `libc::free` instead of calling the real `.so`.
unsafe fn set_proxy_error(err_out: *mut *mut c_char, msg: &str) {
    if err_out.is_null() {
        return;
    }
    let clean: Vec<u8> = msg.bytes().map(|b| if b == 0 { b'?' } else { b }).collect();
    let ptr = libc::malloc(clean.len() + 1) as *mut u8;
    if ptr.is_null() {
        *err_out = ptr::null_mut();
        return;
    }
    if !clean.is_empty() {
        ptr::copy_nonoverlapping(clean.as_ptr(), ptr, clean.len());
    }
    *ptr.add(clean.len()) = 0;
    let c_ptr = ptr as *mut c_char;
    {
        let mut set = PROXY_ERRORS.lock().unwrap_or_else(|e| e.into_inner());
        set.get_or_insert_with(HashSet::new).insert(c_ptr as usize);
    }
    *err_out = c_ptr;
}

unsafe fn record_real_error(err_out: *mut *mut c_char, real_err: *mut c_char, lib: &Arc<RealLib>) {
    if !real_err.is_null() {
        let mut map = REAL_ERRORS.lock().unwrap_or_else(|e| e.into_inner());
        map.get_or_insert_with(HashMap::new)
            .insert(real_err as usize, Arc::clone(lib));
    }
    if !err_out.is_null() {
        *err_out = real_err;
    } else if !real_err.is_null() {
        (lib.bs_free_error_msg)(real_err);
        let mut map = REAL_ERRORS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = map.as_mut() {
            m.remove(&(real_err as usize));
        }
    }
}

fn info_has_stan_threads_true(info: &str) -> bool {
    info.split(|c: char| c.is_whitespace() || c == ',' || c == ';')
        .any(|tok| tok == "STAN_THREADS=true")
}

#[derive(Debug, Clone, Copy, Default)]
struct MeterSnapshot {
    counts: ApinMeterCounts,
    hessian_grad_equiv: u64,
    grad_equiv_evals: u64,
    total_evals: u64,
}

/// Must only be called while holding `ControlQuiesceGuard` (all shards quiescent).
fn snapshot_and_sync_quiesced(_quiesced: &ControlQuiesceGuard<'_>) -> MeterSnapshot {
    let mut ld = 0u64;
    let mut ldg = 0u64;
    let mut ldh = 0u64;
    let mut ldh_eq = 0u64;
    let mut hvp = 0u64;
    let mut p_con = 0u64;
    let mut p_unc = 0u64;
    let mut nan_rej = 0u64;
    for shard in &COUNTER_SHARDS {
        ld = ld.saturating_add(shard.log_density.load(Ordering::Acquire));
        ldg = ldg.saturating_add(shard.log_density_gradient.load(Ordering::Acquire));
        ldh = ldh.saturating_add(shard.log_density_hessian.load(Ordering::Acquire));
        ldh_eq =
            ldh_eq.saturating_add(shard.log_density_hessian_grad_equiv.load(Ordering::Acquire));
        hvp = hvp.saturating_add(shard.log_density_hvp.load(Ordering::Acquire));
        p_con = p_con.saturating_add(shard.param_constrain.load(Ordering::Acquire));
        p_unc = p_unc.saturating_add(shard.param_unconstrain.load(Ordering::Acquire));
        nan_rej = nan_rej.saturating_add(shard.nan_inf_rejects.load(Ordering::Acquire));
    }
    let bud_rej = BS_METER_BUDGET_REJECTS.load(Ordering::Acquire);
    let grad_equiv = ldg
        .saturating_add(hvp.saturating_mul(HVP_GRAD_EQUIV_COST))
        .saturating_add(ldh_eq);
    let shard_total = ld.saturating_add(grad_equiv);
    let total_evals = TOTAL_EVALS.load(Ordering::Acquire).max(shard_total);

    BS_METER_CALLS_LOG_DENSITY.store(ld, Ordering::Release);
    BS_METER_CALLS_LOG_DENSITY_GRADIENT.store(ldg, Ordering::Release);
    BS_METER_CALLS_LOG_DENSITY_HESSIAN.store(ldh, Ordering::Release);
    BS_METER_CALLS_LOG_DENSITY_HESSIAN_GRAD_EQUIV.store(ldh_eq, Ordering::Release);
    BS_METER_CALLS_LOG_DENSITY_HVP.store(hvp, Ordering::Release);
    BS_METER_CALLS_PARAM_CONSTRAIN.store(p_con, Ordering::Release);
    BS_METER_CALLS_PARAM_UNCONSTRAIN.store(p_unc, Ordering::Release);
    BS_METER_NAN_INF_REJECTS.store(nan_rej, Ordering::Release);
    BS_METER_GRAD_EQUIV_EVALS.store(grad_equiv, Ordering::Release);
    TOTAL_EVALS.store(total_evals, Ordering::Release);

    MeterSnapshot {
        counts: ApinMeterCounts {
            log_density: ld,
            log_density_gradient: ldg,
            log_density_hessian: ldh,
            log_density_hvp: hvp,
            param_constrain: p_con,
            param_unconstrain: p_unc,
            nan_inf_rejects: nan_rej,
            budget_rejects: bud_rej,
        },
        hessian_grad_equiv: ldh_eq,
        grad_equiv_evals: grad_equiv,
        total_evals,
    }
}

fn snapshot_and_sync_counts() -> MeterSnapshot {
    let guard = ControlQuiesceGuard::enter();
    snapshot_and_sync_quiesced(&guard)
}

fn set_budget_synchronized(max_evals: u64, mark_api: bool) {
    let guard = ControlQuiesceGuard::enter();
    if !mark_api && BUDGET_SET_BY_API.load(Ordering::Acquire) {
        return;
    }
    let snap = snapshot_and_sync_quiesced(&guard);
    TOTAL_EVALS.store(snap.total_evals, Ordering::Release);
    MAX_EVALS.store(max_evals, Ordering::Release);
    if mark_api {
        BUDGET_SET_BY_API.store(true, Ordering::Release);
    }
}

/// Atomically reserve `cost` against `MAX_EVALS` (if active) and record the shard counter inside
/// a single quiescent-state-protected shard section. Uses checked addition so `u64::MAX` can
/// never saturate and admit extra evaluations.
#[inline]
fn reserve_and_record_eval<F>(cost: u64, record: F, error_msg: *mut *mut c_char) -> bool
where
    F: FnOnce(&ShardCounters),
{
    let guard = ShardGuard::enter();
    let budget = MAX_EVALS.load(Ordering::Acquire);
    if budget > 0 {
        let mut cur = TOTAL_EVALS.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(cost) else {
                BS_METER_BUDGET_REJECTS.fetch_add(1, Ordering::Relaxed);
                drop(guard);
                unsafe {
                    set_proxy_error(error_msg, "apin_meter: evaluation budget exceeded");
                }
                return false;
            };
            if next > budget {
                BS_METER_BUDGET_REJECTS.fetch_add(1, Ordering::Relaxed);
                drop(guard);
                unsafe {
                    set_proxy_error(error_msg, "apin_meter: evaluation budget exceeded");
                }
                return false;
            }
            match TOTAL_EVALS.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }
    record(guard.0);
    true
}

#[inline]
fn record_shard_counter<F>(record: F)
where
    F: FnOnce(&ShardCounters),
{
    let guard = ShardGuard::enter();
    record(guard.0);
}

fn counts_json_string() -> String {
    let snap = snapshot_and_sync_counts();
    serde_json::json!({
        "log_density_calls": snap.counts.log_density,
        "log_density_grad_calls": snap.counts.log_density_gradient,
        "hvp_calls": snap.counts.log_density_hvp,
        "hessian_calls": snap.counts.log_density_hessian,
        "hessian_grad_equiv": snap.hessian_grad_equiv,
        "grad_equiv_evals": snap.grad_equiv_evals,
        "total_evals": snap.total_evals,
        "param_constrain_calls": snap.counts.param_constrain,
        "param_unconstrain_calls": snap.counts.param_unconstrain,
        "nan_inf_rejects": snap.counts.nan_inf_rejects,
        "budget_rejects": snap.counts.budget_rejects,
    })
    .to_string()
}

fn write_counts_file_atomic(path: &Path) -> std::io::Result<()> {
    use std::io::Write;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let seq = FLUSH_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "apin_meter_counts.json".to_string());
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{pid}.{seq}"));
    let payload = format!("{}\n", counts_json_string());
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp_path)?;
        f.write_all(payload.as_bytes())?;
        f.flush()?;
        drop(f);
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

fn flush_counts_to_env_file() {
    if let Some(path) = std::env::var_os("APIN_METER_COUNTS_FILE") {
        if !path.is_empty() {
            let _ = write_counts_file_atomic(Path::new(&path));
        }
    }
}

extern "C" fn flush_counts_on_exit() {
    flush_counts_to_env_file();
}

fn ensure_counts_atexit_registered() {
    let has_env = std::env::var_os("APIN_METER_COUNTS_FILE")
        .map(|v| !v.is_empty())
        .unwrap_or(false);
    if !has_env {
        return;
    }
    if !COUNTS_EXIT_REGISTERED.swap(true, Ordering::SeqCst) {
        unsafe {
            libc::atexit(flush_counts_on_exit);
        }
    }
}

fn maybe_init_budget_from_env() -> Result<(), String> {
    if BUDGET_SET_BY_API.load(Ordering::Acquire) {
        return Ok(());
    }
    if let Ok(raw) = std::env::var("APIN_METER_MAX_EVALS") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let parsed: u64 = trimmed
                .parse()
                .map_err(|e| format!("apin_meter: invalid APIN_METER_MAX_EVALS '{raw}': {e}"))?;
            set_budget_synchronized(parsed, false);
        }
    }
    Ok(())
}

enum UnwrappedData {
    PassThrough(*const c_char),
    Enveloped {
        real_so: String,
        real_data: Option<CString>,
    },
}

fn parse_envelope_value(
    val: &serde_json::Value,
) -> Result<Option<(String, Option<CString>)>, String> {
    let Some(obj) = val.as_object() else {
        return Ok(None);
    };
    let Some(real_so_val) = obj.get("__apin_real_so") else {
        return Ok(None);
    };
    let real_so = real_so_val
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "apin_meter: __apin_real_so must be a non-empty string".to_string())?
        .to_string();

    let real_data =
        match obj.get("__apin_real_data") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(s)) => {
                if s.is_empty() {
                    None
                } else {
                    Some(CString::new(s.as_str()).map_err(|_| {
                        "apin_meter: __apin_real_data contains interior NUL".to_string()
                    })?)
                }
            }
            Some(other) => {
                let serialized = other.to_string();
                Some(CString::new(serialized).map_err(|_| {
                    "apin_meter: __apin_real_data contains interior NUL".to_string()
                })?)
            }
        };
    Ok(Some((real_so, real_data)))
}

unsafe fn unwrap_construct_data(data: *const c_char) -> Result<UnwrappedData, String> {
    if data.is_null() {
        return Ok(UnwrappedData::PassThrough(ptr::null()));
    }
    let s = CStr::from_ptr(data)
        .to_str()
        .map_err(|e| format!("apin_meter: data is not valid UTF-8: {e}"))?;

    if let Ok(val) = serde_json::from_str::<serde_json::Value>(s) {
        if let Some((real_so, real_data)) = parse_envelope_value(&val)? {
            return Ok(UnwrappedData::Enveloped { real_so, real_data });
        }
        return Ok(UnwrappedData::PassThrough(data));
    }

    // Also support an envelope stored in a JSON file path.
    if !s.trim_start().starts_with('{') && Path::new(s).is_file() {
        if let Ok(contents) = std::fs::read_to_string(s) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&contents) {
                if let Some((real_so, real_data)) = parse_envelope_value(&val)? {
                    return Ok(UnwrappedData::Enveloped { real_so, real_data });
                }
            }
        }
    }

    Ok(UnwrappedData::PassThrough(data))
}

unsafe fn slice_is_finite(ptr: *const c_double, len: usize) -> bool {
    if ptr.is_null() {
        return true;
    }
    std::slice::from_raw_parts(ptr, len)
        .iter()
        .all(|v| v.is_finite())
}

// ---------------------------------------------------------------------------
// Explicit C Control API
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn apin_meter_abi_version() -> u32 {
    APIN_METER_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn apin_meter_sync_counts() {
    let _ = snapshot_and_sync_counts();
}

#[no_mangle]
pub unsafe extern "C" fn apin_meter_configure(
    real_so_path: *const c_char,
    max_evals: u64,
) -> c_int {
    if real_so_path.is_null() {
        return -1;
    }
    let Ok(path) = CStr::from_ptr(real_so_path).to_str() else {
        return -1;
    };
    let Ok(lib) = get_or_load_lib(path) else {
        return -1;
    };
    {
        let mut reg = LIB_REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        reg.configured_path = Some(path.to_string());
        reg.default_lib = Some(lib);
    }
    set_budget_synchronized(max_evals, true);
    ensure_counts_atexit_registered();
    0
}

#[no_mangle]
pub unsafe extern "C" fn apin_meter_write_counts_file(path: *const c_char) -> c_int {
    if path.is_null() {
        return -1;
    }
    let Ok(s) = CStr::from_ptr(path).to_str() else {
        return -1;
    };
    if s.is_empty() {
        return -1;
    }
    match write_counts_file_atomic(Path::new(s)) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

#[no_mangle]
pub extern "C" fn apin_meter_reset_counts() {
    let _guard = ControlQuiesceGuard::enter();
    for shard in &COUNTER_SHARDS {
        shard.reset();
    }
    BS_METER_CALLS_LOG_DENSITY.store(0, Ordering::Release);
    BS_METER_CALLS_LOG_DENSITY_GRADIENT.store(0, Ordering::Release);
    BS_METER_CALLS_LOG_DENSITY_HESSIAN.store(0, Ordering::Release);
    BS_METER_CALLS_LOG_DENSITY_HESSIAN_GRAD_EQUIV.store(0, Ordering::Release);
    BS_METER_CALLS_LOG_DENSITY_HVP.store(0, Ordering::Release);
    BS_METER_CALLS_PARAM_CONSTRAIN.store(0, Ordering::Release);
    BS_METER_CALLS_PARAM_UNCONSTRAIN.store(0, Ordering::Release);
    BS_METER_NAN_INF_REJECTS.store(0, Ordering::Release);
    BS_METER_BUDGET_REJECTS.store(0, Ordering::Release);
    BS_METER_GRAD_EQUIV_EVALS.store(0, Ordering::Release);
    TOTAL_EVALS.store(0, Ordering::Release);
}

#[no_mangle]
pub extern "C" fn apin_meter_get_total_evals() -> u64 {
    snapshot_and_sync_counts().total_evals
}

#[no_mangle]
pub extern "C" fn apin_meter_get_hessian_grad_equiv() -> u64 {
    snapshot_and_sync_counts().hessian_grad_equiv
}

#[no_mangle]
pub extern "C" fn apin_meter_get_grad_equiv_evals() -> u64 {
    snapshot_and_sync_counts().grad_equiv_evals
}

#[no_mangle]
pub extern "C" fn apin_meter_set_budget(max_evals: u64) {
    set_budget_synchronized(max_evals, true);
}

#[no_mangle]
pub unsafe extern "C" fn apin_meter_get_counts(out: *mut ApinMeterCounts) {
    if out.is_null() {
        return;
    }
    *out = snapshot_and_sync_counts().counts;
}

fn forward_print_callback_to_lib(lib: &RealLib, callback: usize) {
    if let Some(f) = lib.bs_set_print_callback {
        let mut err: *mut c_char = ptr::null_mut();
        let _ = unsafe { f(callback as *const c_void, &mut err as *mut *mut c_char) };
        if !err.is_null() {
            unsafe { (lib.bs_free_error_msg)(err) };
        }
    }
}

fn forward_print_callback_to_loaded(callback: usize) {
    let libs: Vec<Arc<RealLib>> = {
        let reg = LIB_REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<Arc<RealLib>> = Vec::new();
        if let Some(default) = reg.default_lib.as_ref() {
            out.push(Arc::clone(default));
        }
        if let Some(map) = reg.libs_by_path.as_ref() {
            for lib in map.values() {
                if !out.iter().any(|p| Arc::ptr_eq(p, lib)) {
                    out.push(Arc::clone(lib));
                }
            }
        }
        out
    };
    for lib in libs {
        forward_print_callback_to_lib(&lib, callback);
    }
}

// ---------------------------------------------------------------------------
// BridgeStan 2.9 C-ABI Proxy Functions
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn bs_set_print_callback(
    callback: *const c_void,
    error_msg: *mut *mut c_char,
) -> c_int {
    if !error_msg.is_null() {
        *error_msg = ptr::null_mut();
    }
    let cb = callback as usize;
    PRINT_CALLBACK.store(cb, Ordering::SeqCst);
    forward_print_callback_to_loaded(cb);
    0
}

#[no_mangle]
pub unsafe extern "C" fn bs_model_construct(
    data: *const c_char,
    seed: c_uint,
    error_msg: *mut *mut c_char,
) -> *mut c_void {
    if !error_msg.is_null() {
        *error_msg = ptr::null_mut();
    }
    if let Err(e) = maybe_init_budget_from_env() {
        set_proxy_error(error_msg, &e);
        return ptr::null_mut();
    }
    ensure_counts_atexit_registered();

    let unwrapped = match unwrap_construct_data(data) {
        Ok(u) => u,
        Err(e) => {
            set_proxy_error(error_msg, &e);
            return ptr::null_mut();
        }
    };

    let (lib, forwarded_cstr, raw_data_ptr): (Arc<RealLib>, Option<CString>, *const c_char) =
        match unwrapped {
            UnwrappedData::Enveloped { real_so, real_data } => {
                let lib = match get_or_load_lib(&real_so) {
                    Ok(l) => l,
                    Err(e) => {
                        set_proxy_error(error_msg, &e);
                        return ptr::null_mut();
                    }
                };
                let ptr = real_data.as_ref().map_or(ptr::null(), |c| c.as_ptr());
                (lib, real_data, ptr)
            }
            UnwrappedData::PassThrough(ptr) => {
                let lib = match resolve_default_lib() {
                    Ok(l) => l,
                    Err(e) => {
                        set_proxy_error(error_msg, &e);
                        return ptr::null_mut();
                    }
                };
                (lib, None, ptr)
            }
        };

    let _keep_alive = &forwarded_cstr;
    let _guard = lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut real_err: *mut c_char = ptr::null_mut();
    let real_model = (lib.bs_model_construct)(raw_data_ptr, seed, &mut real_err);
    if real_model.is_null() {
        if !real_err.is_null() {
            record_real_error(error_msg, real_err, &lib);
        } else {
            set_proxy_error(
                error_msg,
                "apin_meter: real bs_model_construct returned null",
            );
        }
        return ptr::null_mut();
    }

    let dim = (lib.bs_param_unc_num)(real_model);
    if dim <= 0 {
        (lib.bs_model_destruct)(real_model);
        set_proxy_error(
            error_msg,
            &format!("apin_meter: invalid bs_param_unc_num={dim}"),
        );
        return ptr::null_mut();
    }

    let info_ptr = (lib.bs_model_info)(real_model);
    let stan_threads = if info_ptr.is_null() {
        false
    } else {
        info_has_stan_threads_true(&CStr::from_ptr(info_ptr).to_string_lossy())
    };
    drop(_guard);

    let boxed = Box::new(MeteredModel {
        real_model,
        lib,
        dim: dim as usize,
        stan_threads,
    });
    let raw = Box::into_raw(boxed) as *mut c_void;
    {
        let mut models = ACTIVE_MODELS.lock().unwrap_or_else(|e| e.into_inner());
        models.get_or_insert_with(HashSet::new).insert(raw as usize);
    }
    raw
}

#[no_mangle]
pub unsafe extern "C" fn bs_model_destruct(model: *mut c_void) {
    if model.is_null() {
        return;
    }
    let known = {
        let mut models = ACTIVE_MODELS.lock().unwrap_or_else(|e| e.into_inner());
        models
            .as_mut()
            .map(|set| set.remove(&(model as usize)))
            .unwrap_or(false)
    };
    if !known {
        return;
    }
    let boxed = Box::from_raw(model as *mut MeteredModel);
    if !boxed.real_model.is_null() {
        let _guard = boxed
            .lib
            .serial_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        (boxed.lib.bs_model_destruct)(boxed.real_model);
    }
    flush_counts_to_env_file();
}

#[no_mangle]
pub unsafe extern "C" fn bs_free_error_msg(error_msg: *mut c_char) {
    if error_msg.is_null() {
        return;
    }
    let addr = error_msg as usize;
    let is_proxy = {
        let mut set = PROXY_ERRORS.lock().unwrap_or_else(|e| e.into_inner());
        set.as_mut().map(|s| s.remove(&addr)).unwrap_or(false)
    };
    if is_proxy {
        libc::free(error_msg as *mut c_void);
        return;
    }
    let real_lib = {
        let mut map = REAL_ERRORS.lock().unwrap_or_else(|e| e.into_inner());
        map.as_mut().and_then(|m| m.remove(&addr))
    };
    if let Some(lib) = real_lib {
        (lib.bs_free_error_msg)(error_msg);
        return;
    }
    if let Ok(lib) = resolve_default_lib() {
        (lib.bs_free_error_msg)(error_msg);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bs_name(model: *const c_void) -> *const c_char {
    if model.is_null() {
        return ptr::null();
    }
    let m = &*(model as *const MeteredModel);
    let _guard =
        (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
    (m.lib.bs_name)(m.real_model)
}

#[no_mangle]
pub unsafe extern "C" fn bs_model_info(model: *const c_void) -> *const c_char {
    if model.is_null() {
        return ptr::null();
    }
    let m = &*(model as *const MeteredModel);
    let _guard =
        (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
    (m.lib.bs_model_info)(m.real_model)
}

#[no_mangle]
pub unsafe extern "C" fn bs_param_unc_num(model: *const c_void) -> c_int {
    if model.is_null() {
        return -1;
    }
    let m = &*(model as *const MeteredModel);
    let _guard =
        (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
    (m.lib.bs_param_unc_num)(m.real_model)
}

#[no_mangle]
pub unsafe extern "C" fn bs_param_num(
    model: *const c_void,
    include_tp: bool,
    include_gq: bool,
) -> c_int {
    if model.is_null() {
        return -1;
    }
    let m = &*(model as *const MeteredModel);
    let _guard =
        (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
    (m.lib.bs_param_num)(m.real_model, include_tp, include_gq)
}

#[no_mangle]
pub unsafe extern "C" fn bs_param_names(
    model: *const c_void,
    include_tp: bool,
    include_gq: bool,
) -> *const c_char {
    if model.is_null() {
        return ptr::null();
    }
    let m = &*(model as *const MeteredModel);
    let _guard =
        (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
    (m.lib.bs_param_names)(m.real_model, include_tp, include_gq)
}

#[no_mangle]
pub unsafe extern "C" fn bs_param_unc_names(model: *const c_void) -> *const c_char {
    if model.is_null() {
        return ptr::null();
    }
    let m = &*(model as *const MeteredModel);
    let _guard =
        (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
    (m.lib.bs_param_unc_names)(m.real_model)
}

#[no_mangle]
pub unsafe extern "C" fn bs_log_density(
    model: *const c_void,
    propto: bool,
    jacobian: bool,
    theta: *const c_double,
    lp: *mut c_double,
    error_msg: *mut *mut c_char,
) -> c_int {
    if !error_msg.is_null() {
        *error_msg = ptr::null_mut();
    }
    if model.is_null() {
        set_proxy_error(error_msg, "apin_meter: null model pointer");
        return 1;
    }
    if !reserve_and_record_eval(
        1,
        |s| {
            s.log_density.fetch_add(1, Ordering::Relaxed);
        },
        error_msg,
    ) {
        return 1;
    }

    let m = &*(model as *const MeteredModel);
    let mut real_err: *mut c_char = ptr::null_mut();
    let rc = {
        let _guard =
            (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
        (m.lib.bs_log_density)(m.real_model, propto, jacobian, theta, lp, &mut real_err)
    };
    record_real_error(error_msg, real_err, &m.lib);

    let lp_finite = lp.is_null() || (*lp).is_finite();
    if rc != 0 || !lp_finite {
        record_shard_counter(|s| {
            s.nan_inf_rejects.fetch_add(1, Ordering::Relaxed);
        });
    }
    rc
}

#[no_mangle]
pub unsafe extern "C" fn bs_log_density_gradient(
    model: *const c_void,
    propto: bool,
    jacobian: bool,
    theta: *const c_double,
    lp: *mut c_double,
    grad: *mut c_double,
    error_msg: *mut *mut c_char,
) -> c_int {
    if !error_msg.is_null() {
        *error_msg = ptr::null_mut();
    }
    if model.is_null() {
        set_proxy_error(error_msg, "apin_meter: null model pointer");
        return 1;
    }
    if !reserve_and_record_eval(
        1,
        |s| {
            s.log_density_gradient.fetch_add(1, Ordering::Relaxed);
        },
        error_msg,
    ) {
        return 1;
    }

    let m = &*(model as *const MeteredModel);
    let mut real_err: *mut c_char = ptr::null_mut();
    let rc = {
        let _guard =
            (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
        (m.lib.bs_log_density_gradient)(
            m.real_model,
            propto,
            jacobian,
            theta,
            lp,
            grad,
            &mut real_err,
        )
    };
    record_real_error(error_msg, real_err, &m.lib);

    let lp_finite = lp.is_null() || (*lp).is_finite();
    let grad_finite = slice_is_finite(grad, m.dim);
    if rc != 0 || !lp_finite || !grad_finite {
        record_shard_counter(|s| {
            s.nan_inf_rejects.fetch_add(1, Ordering::Relaxed);
        });
    }
    rc
}

#[no_mangle]
pub unsafe extern "C" fn bs_log_density_hessian(
    model: *const c_void,
    propto: bool,
    jacobian: bool,
    theta: *const c_double,
    lp: *mut c_double,
    grad: *mut c_double,
    hess: *mut c_double,
    error_msg: *mut *mut c_char,
) -> c_int {
    if !error_msg.is_null() {
        *error_msg = ptr::null_mut();
    }
    if model.is_null() {
        set_proxy_error(error_msg, "apin_meter: null model pointer");
        return 1;
    }
    let m = &*(model as *const MeteredModel);
    let hess_cost = hessian_grad_equiv_cost(m.dim);
    if !reserve_and_record_eval(
        hess_cost,
        |s| {
            s.log_density_hessian.fetch_add(1, Ordering::Relaxed);
            s.log_density_hessian_grad_equiv
                .fetch_add(hess_cost, Ordering::Relaxed);
        },
        error_msg,
    ) {
        return 1;
    }

    let mut real_err: *mut c_char = ptr::null_mut();
    let rc = {
        let _guard =
            (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
        (m.lib.bs_log_density_hessian)(
            m.real_model,
            propto,
            jacobian,
            theta,
            lp,
            grad,
            hess,
            &mut real_err,
        )
    };
    record_real_error(error_msg, real_err, &m.lib);

    let lp_finite = lp.is_null() || (*lp).is_finite();
    let grad_finite = slice_is_finite(grad, m.dim);
    let hess_finite = slice_is_finite(hess, m.dim * m.dim);
    if rc != 0 || !lp_finite || !grad_finite || !hess_finite {
        record_shard_counter(|s| {
            s.nan_inf_rejects.fetch_add(1, Ordering::Relaxed);
        });
    }
    rc
}

#[no_mangle]
pub unsafe extern "C" fn bs_log_density_hessian_vector_product(
    model: *const c_void,
    propto: bool,
    jacobian: bool,
    theta: *const c_double,
    v: *const c_double,
    lp: *mut c_double,
    hvp: *mut c_double,
    error_msg: *mut *mut c_char,
) -> c_int {
    if !error_msg.is_null() {
        *error_msg = ptr::null_mut();
    }
    if model.is_null() {
        set_proxy_error(error_msg, "apin_meter: null model pointer");
        return 1;
    }
    if !reserve_and_record_eval(
        HVP_GRAD_EQUIV_COST,
        |s| {
            s.log_density_hvp.fetch_add(1, Ordering::Relaxed);
        },
        error_msg,
    ) {
        return 1;
    }

    let m = &*(model as *const MeteredModel);
    let mut real_err: *mut c_char = ptr::null_mut();
    let rc = {
        let _guard =
            (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
        (m.lib.bs_log_density_hvp)(
            m.real_model,
            propto,
            jacobian,
            theta,
            v,
            lp,
            hvp,
            &mut real_err,
        )
    };
    record_real_error(error_msg, real_err, &m.lib);

    let lp_finite = lp.is_null() || (*lp).is_finite();
    let hvp_finite = slice_is_finite(hvp, m.dim);
    if rc != 0 || !lp_finite || !hvp_finite {
        record_shard_counter(|s| {
            s.nan_inf_rejects.fetch_add(1, Ordering::Relaxed);
        });
    }
    rc
}

#[no_mangle]
pub unsafe extern "C" fn bs_log_density_hvp(
    model: *const c_void,
    propto: bool,
    jacobian: bool,
    theta: *const c_double,
    v: *const c_double,
    lp: *mut c_double,
    hvp: *mut c_double,
    error_msg: *mut *mut c_char,
) -> c_int {
    bs_log_density_hessian_vector_product(model, propto, jacobian, theta, v, lp, hvp, error_msg)
}

#[no_mangle]
pub unsafe extern "C" fn bs_log_density_hessian_R(
    model: *const *const c_void,
    propto: *const c_int,
    jacobian: *const c_int,
    theta_unc: *const c_double,
    val: *mut c_double,
    grad: *mut c_double,
    hess: *mut c_double,
    return_code: *mut c_int,
    err_msg: *mut *mut c_char,
    err_ptr: *mut *mut c_void,
) {
    let mut local_err: *mut c_char = ptr::null_mut();
    let err_out = if err_msg.is_null() {
        &mut local_err
    } else {
        err_msg
    };
    *err_out = ptr::null_mut();

    let rc = if model.is_null() || propto.is_null() || jacobian.is_null() {
        set_proxy_error(
            err_out,
            "apin_meter: null argument passed to bs_log_density_hessian_R",
        );
        1
    } else {
        bs_log_density_hessian(
            *model,
            *propto != 0,
            *jacobian != 0,
            theta_unc,
            val,
            grad,
            hess,
            err_out,
        )
    };

    if !return_code.is_null() {
        *return_code = rc;
    }
    if !err_ptr.is_null() {
        *err_ptr = *err_out as *mut c_void;
    } else if err_msg.is_null() && !local_err.is_null() {
        bs_free_error_msg(local_err);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bs_log_density_hessian_vector_product_R(
    model: *const *const c_void,
    propto: *const c_int,
    jacobian: *const c_int,
    theta_unc: *const c_double,
    vector: *const c_double,
    val: *mut c_double,
    hvp: *mut c_double,
    return_code: *mut c_int,
    err_msg: *mut *mut c_char,
    err_ptr: *mut *mut c_void,
) {
    let mut local_err: *mut c_char = ptr::null_mut();
    let err_out = if err_msg.is_null() {
        &mut local_err
    } else {
        err_msg
    };
    *err_out = ptr::null_mut();

    let rc = if model.is_null() || propto.is_null() || jacobian.is_null() {
        set_proxy_error(
            err_out,
            "apin_meter: null argument passed to bs_log_density_hessian_vector_product_R",
        );
        1
    } else {
        bs_log_density_hessian_vector_product(
            *model,
            *propto != 0,
            *jacobian != 0,
            theta_unc,
            vector,
            val,
            hvp,
            err_out,
        )
    };

    if !return_code.is_null() {
        *return_code = rc;
    }
    if !err_ptr.is_null() {
        *err_ptr = *err_out as *mut c_void;
    } else if err_msg.is_null() && !local_err.is_null() {
        bs_free_error_msg(local_err);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bs_param_constrain(
    model: *const c_void,
    include_tp: bool,
    include_gq: bool,
    theta_unc: *const c_double,
    theta: *mut c_double,
    rng: *mut c_void,
    error_msg: *mut *mut c_char,
) -> c_int {
    if !error_msg.is_null() {
        *error_msg = ptr::null_mut();
    }
    if model.is_null() {
        set_proxy_error(error_msg, "apin_meter: null model pointer");
        return 1;
    }
    record_shard_counter(|s| {
        s.param_constrain.fetch_add(1, Ordering::Relaxed);
    });

    let m = &*(model as *const MeteredModel);
    let mut real_err: *mut c_char = ptr::null_mut();
    let rc = {
        let _guard =
            (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
        let first_rc = (m.lib.bs_param_constrain)(
            m.real_model,
            include_tp,
            include_gq,
            theta_unc,
            theta,
            rng,
            &mut real_err,
        );
        if first_rc != 0 && (include_tp || include_gq) && !theta.is_null() {
            // If transformed parameters or generated quantities throw on a divergent/stuck chain
            // (e.g. `lognormal_rng(log(z[n, k]), sigma[k])` when RK45 ODE `z` hits NaN), preserve
            // the finite constrained base parameters and NaN-fill the failed tp/gq slots (matching
            // CmdStan CSV output) instead of crashing `nuts-rs` / wiping base columns in `walnutpie`.
            let n_base = (m.lib.bs_param_num)(m.real_model, false, false).max(0) as usize;
            let n_total =
                (m.lib.bs_param_num)(m.real_model, include_tp, include_gq).max(0) as usize;
            let mut base_err: *mut c_char = ptr::null_mut();
            let base_rc = (m.lib.bs_param_constrain)(
                m.real_model,
                false,
                false,
                theta_unc,
                theta,
                rng,
                &mut base_err,
            );
            if !base_err.is_null() {
                (m.lib.bs_free_error_msg)(base_err);
            }
            if base_rc == 0 && slice_is_finite(theta, n_base) {
                if !real_err.is_null() {
                    (m.lib.bs_free_error_msg)(real_err);
                    real_err = ptr::null_mut();
                }
                for j in n_base..n_total {
                    *theta.add(j) = f64::NAN;
                }
                0
            } else {
                first_rc
            }
        } else {
            first_rc
        }
    };
    record_real_error(error_msg, real_err, &m.lib);
    rc
}

#[no_mangle]
pub unsafe extern "C" fn bs_param_unconstrain(
    model: *const c_void,
    theta: *const c_double,
    theta_unc: *mut c_double,
    error_msg: *mut *mut c_char,
) -> c_int {
    if !error_msg.is_null() {
        *error_msg = ptr::null_mut();
    }
    if model.is_null() {
        set_proxy_error(error_msg, "apin_meter: null model pointer");
        return 1;
    }
    record_shard_counter(|s| {
        s.param_unconstrain.fetch_add(1, Ordering::Relaxed);
    });

    let m = &*(model as *const MeteredModel);
    let mut real_err: *mut c_char = ptr::null_mut();
    let rc = {
        let _guard =
            (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
        (m.lib.bs_param_unconstrain)(m.real_model, theta, theta_unc, &mut real_err)
    };
    record_real_error(error_msg, real_err, &m.lib);
    rc
}

#[no_mangle]
pub unsafe extern "C" fn bs_param_unconstrain_json(
    model: *const c_void,
    json: *const c_char,
    theta_unc: *mut c_double,
    error_msg: *mut *mut c_char,
) -> c_int {
    if !error_msg.is_null() {
        *error_msg = ptr::null_mut();
    }
    if model.is_null() {
        set_proxy_error(error_msg, "apin_meter: null model pointer");
        return 1;
    }
    record_shard_counter(|s| {
        s.param_unconstrain.fetch_add(1, Ordering::Relaxed);
    });

    let m = &*(model as *const MeteredModel);
    let mut real_err: *mut c_char = ptr::null_mut();
    let rc = {
        let _guard =
            (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
        (m.lib.bs_param_unconstrain_json)(m.real_model, json, theta_unc, &mut real_err)
    };
    record_real_error(error_msg, real_err, &m.lib);
    rc
}

#[no_mangle]
pub unsafe extern "C" fn bs_param_initialize(
    model: *const c_void,
    init_json: *const c_char,
    rng: *mut c_void,
    init_radius: c_double,
    slen_chain: c_int,
    include_tp: bool,
    theta_unc: *mut c_double,
    error_msg: *mut *mut c_char,
) -> c_int {
    if !error_msg.is_null() {
        *error_msg = ptr::null_mut();
    }
    if model.is_null() {
        set_proxy_error(error_msg, "apin_meter: null model pointer");
        return 1;
    }
    if rng.is_null() {
        set_proxy_error(error_msg, "apin_meter: null rng pointer");
        return 1;
    }

    let m = &*(model as *const MeteredModel);
    let mut real_err: *mut c_char = ptr::null_mut();
    let rc = {
        let _guard =
            (!m.stan_threads).then(|| m.lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner()));
        let Some(f) = m.lib.bs_param_initialize else {
            set_proxy_error(
                error_msg,
                "apin_meter: real lib does not export bs_param_initialize",
            );
            return 1;
        };
        let is_random_init = init_json.is_null() || {
            let s = CStr::from_ptr(init_json).to_str().unwrap_or("").trim();
            s.is_empty() || s == "{}"
        };
        let max_attempts = if is_random_init {
            slen_chain.clamp(1, 100)
        } else {
            1
        };
        let mut rc_try = 1;
        for attempt in 0..max_attempts {
            if !real_err.is_null() {
                (m.lib.bs_free_error_msg)(real_err);
                real_err = ptr::null_mut();
            }
            rc_try = f(
                m.real_model,
                init_json,
                rng,
                init_radius,
                slen_chain,
                include_tp,
                theta_unc,
                &mut real_err,
            );
            if rc_try == 0 || attempt + 1 == max_attempts {
                break;
            }
        }
        rc_try
    };
    record_real_error(error_msg, real_err, &m.lib);
    rc
}

#[no_mangle]
pub unsafe extern "C" fn bs_rng_construct(
    seed: c_uint,
    error_msg: *mut *mut c_char,
) -> *mut c_void {
    if !error_msg.is_null() {
        *error_msg = ptr::null_mut();
    }
    let lib = match resolve_default_lib() {
        Ok(l) => l,
        Err(e) => {
            set_proxy_error(error_msg, &e);
            return ptr::null_mut();
        }
    };
    let _guard = lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut real_err: *mut c_char = ptr::null_mut();
    let rng = (lib.bs_rng_construct)(seed, &mut real_err);
    if rng.is_null() {
        if !real_err.is_null() {
            record_real_error(error_msg, real_err, &lib);
        } else {
            set_proxy_error(error_msg, "apin_meter: real bs_rng_construct returned null");
        }
        return ptr::null_mut();
    }
    drop(_guard);

    let mut rngs = ACTIVE_RNGS.lock().unwrap_or_else(|e| e.into_inner());
    rngs.get_or_insert_with(HashMap::new)
        .insert(rng as usize, lib);
    rng
}

#[no_mangle]
pub unsafe extern "C" fn bs_rng_destruct(rng: *mut c_void) {
    if rng.is_null() {
        return;
    }
    let lib = {
        let mut rngs = ACTIVE_RNGS.lock().unwrap_or_else(|e| e.into_inner());
        rngs.as_mut().and_then(|m| m.remove(&(rng as usize)))
    };
    if let Some(lib) = lib {
        let _guard = lib.serial_lock.lock().unwrap_or_else(|e| e.into_inner());
        (lib.bs_rng_destruct)(rng);
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit & cdylib dlopen Integration Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;
    use std::thread;

    const MOCK_STAN_C: &str = r#"
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include <unistd.h>

int bs_major_version = 2;
int bs_minor_version = 9;
int bs_patch_version = 0;

typedef struct {
    unsigned int seed;
    int threaded;
    char data_copy[256];
} mock_model;

typedef struct {
    unsigned int seed;
} mock_rng;

static atomic_int g_in_flight = 0;
static atomic_int g_race_detected = 0;
static atomic_int g_last_propto = -1;
static atomic_int g_last_jacobian = -1;

int mock_race_detected(void) {
    return atomic_load(&g_race_detected);
}

int mock_last_propto(void) {
    return atomic_load(&g_last_propto);
}

int mock_last_jacobian(void) {
    return atomic_load(&g_last_jacobian);
}

void mock_reset_race(void) {
    atomic_store(&g_in_flight, 0);
    atomic_store(&g_race_detected, 0);
}

void* bs_model_construct(const char* data, unsigned int seed, char** err) {
    if (data && strcmp(data, "FAIL_CONSTRUCT") == 0) {
        if (err) {
            *err = strdup("mock construct failed");
        }
        return NULL;
    }
    mock_model* m = (mock_model*)calloc(1, sizeof(mock_model));
    m->seed = seed;
    m->threaded = (data && strstr(data, "THREADED") != NULL) ? 1 : 0;
    if (data) {
        strncpy(m->data_copy, data, sizeof(m->data_copy) - 1);
    }
    return m;
}

void bs_model_destruct(void* m) {
    free(m);
}

void bs_free_error_msg(char* err) {
    free(err);
}

const char* bs_name(const void* m) {
    const mock_model* mm = (const mock_model*)m;
    return mm->data_copy[0] ? mm->data_copy : "mock_gaussian";
}

const char* bs_model_info(const void* m) {
    const mock_model* mm = (const mock_model*)m;
    if (mm->threaded) {
        return "stan_version_major=2\nSTAN_THREADS=true\n";
    }
    return "stan_version_major=2\nSTAN_THREADS=false\n";
}

int bs_param_unc_num(const void* m) {
    (void)m;
    return 2;
}

int bs_param_num(const void* m, bool include_tp, bool include_gq) {
    (void)m;
    return 2 + (include_tp ? 1 : 0) + (include_gq ? 1 : 0);
}

const char* bs_param_names(const void* m, bool include_tp, bool include_gq) {
    (void)m; (void)include_tp; (void)include_gq;
    return "x,y";
}

const char* bs_param_unc_names(const void* m) {
    (void)m;
    return "x,y";
}

int bs_log_density(const void* m, bool propto, bool jacobian, const double* theta, double* lp, char** err) {
    (void)m; (void)propto; (void)jacobian;
    if (theta[0] > 900.0) {
        if (err) *err = strdup("domain reject");
        return 1;
    }
    *lp = -0.5 * (theta[0] * theta[0] + theta[1] * theta[1]);
    return 0;
}

int bs_log_density_gradient(const void* m, bool propto, bool jacobian, const double* theta, double* lp, double* grad, char** err) {
    (void)propto; (void)jacobian; (void)err;
    const mock_model* mm = (const mock_model*)m;
    if (!mm->threaded) {
        int prev = atomic_fetch_add(&g_in_flight, 1);
        if (prev > 0) {
            atomic_store(&g_race_detected, 1);
        }
        usleep(500);
        atomic_fetch_sub(&g_in_flight, 1);
    }
    *lp = -0.5 * (theta[0] * theta[0] + theta[1] * theta[1]);
    grad[0] = -theta[0];
    grad[1] = -theta[1];
    return 0;
}

int bs_log_density_hessian(const void* m, bool propto, bool jacobian, const double* theta, double* lp, double* grad, double* hess, char** err) {
    (void)m; (void)err;
    atomic_store(&g_last_propto, propto ? 1 : 0);
    atomic_store(&g_last_jacobian, jacobian ? 1 : 0);
    *lp = -0.5 * (theta[0] * theta[0] + theta[1] * theta[1]);
    grad[0] = -theta[0];
    grad[1] = -theta[1];
    hess[0] = -1.0; hess[1] = 0.0;
    hess[2] = 0.0;  hess[3] = -1.0;
    return 0;
}

int bs_log_density_hessian_vector_product(const void* m, bool propto, bool jacobian, const double* theta, const double* v, double* lp, double* hvp, char** err) {
    (void)m; (void)err;
    atomic_store(&g_last_propto, propto ? 1 : 0);
    atomic_store(&g_last_jacobian, jacobian ? 1 : 0);
    *lp = -0.5 * (theta[0] * theta[0] + theta[1] * theta[1]);
    hvp[0] = -v[0];
    hvp[1] = -v[1];
    return 0;
}

int bs_param_constrain(const void* m, bool include_tp, bool include_gq, const double* theta_unc, double* theta, void* rng, char** err) {
    (void)m; (void)include_tp; (void)include_gq; (void)rng; (void)err;
    theta[0] = theta_unc[0];
    theta[1] = theta_unc[1];
    return 0;
}

int bs_param_unconstrain(const void* m, const double* theta, double* theta_unc, char** err) {
    (void)m; (void)err;
    theta_unc[0] = theta[0];
    theta_unc[1] = theta[1];
    return 0;
}

int bs_param_unconstrain_json(const void* m, const char* json, double* theta_unc, char** err) {
    (void)m; (void)json; (void)err;
    theta_unc[0] = 1.0;
    theta_unc[1] = 2.0;
    return 0;
}

void* bs_rng_construct(unsigned int seed, char** err) {
    (void)err;
    mock_rng* r = (mock_rng*)malloc(sizeof(mock_rng));
    r->seed = seed;
    return r;
}

void bs_rng_destruct(void* rng) {
    free(rng);
}
"#;

    static TEST_SERIALIZE: Mutex<()> = Mutex::new(());

    fn compile_mock_so(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("apin_meter_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let c_path = dir.join(format!("{name}.c"));
        let so_path = dir.join(format!("lib{name}.so"));
        if !so_path.exists() {
            std::fs::write(&c_path, MOCK_STAN_C).unwrap();
            let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
            let status = Command::new(&cc)
                .args([
                    "-O2",
                    "-shared",
                    "-fPIC",
                    "-o",
                    so_path.to_str().unwrap(),
                    c_path.to_str().unwrap(),
                    "-lm",
                ])
                .status()
                .expect("failed to invoke C compiler for mock BridgeStan .so");
            assert!(status.success(), "cc failed compiling mock BridgeStan .so");
        }
        so_path
    }

    fn find_target_profile_dir(exe: &Path) -> PathBuf {
        let mut cur = exe.parent();
        while let Some(p) = cur {
            let name = p.file_name().and_then(|s| s.to_str());
            if (name == Some("debug") || name == Some("release"))
                && p.parent()
                    .and_then(|s| s.file_name())
                    .and_then(|s| s.to_str())
                    == Some("target")
            {
                return p.to_path_buf();
            }
            cur = p.parent();
        }
        exe.parent().unwrap().parent().unwrap().to_path_buf()
    }

    fn find_file_recursive(root: &Path, prefix: &str, suffix: &str) -> Option<PathBuf> {
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let entries = match std::fs::read_dir(&dir) {
                Ok(e) => e,
                Err(_) => continue,
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                    if fname.starts_with(prefix) && fname.ends_with(suffix) {
                        return Some(p);
                    }
                }
            }
        }
        None
    }

    fn locate_or_build_cdylib() -> PathBuf {
        let exe = std::env::current_exe().unwrap();
        let deps_dir = exe.parent().unwrap();
        let profile_dir = find_target_profile_dir(&exe);

        // Prefer an already-built cdylib anywhere under the target profile dir.
        if let Some(prebuilt) = find_file_recursive(&profile_dir, "libapin_meter", ".so") {
            // Avoid returning a stale tempdir copy from previous runs.
            if !prebuilt.starts_with(std::env::temp_dir()) {
                return prebuilt;
            }
        }
        let legacy = deps_dir.parent().unwrap().join("libapin_meter.so");
        if legacy.exists() {
            return legacy;
        }

        // Build cdylib into a test tempdir using rlibs already compiled under the profile dir.
        let out_dir =
            std::env::temp_dir().join(format!("apin_meter_cdylib_{}", std::process::id()));
        std::fs::create_dir_all(&out_dir).unwrap();
        let out_so = out_dir.join("libapin_meter.so");
        if out_so.exists() {
            return out_so;
        }

        let libc_rlib = find_file_recursive(&profile_dir, "liblibc-", ".rlib").expect("libc rlib");
        let serde_json_rlib =
            find_file_recursive(&profile_dir, "libserde_json-", ".rlib").expect("serde_json rlib");

        // Collect all rlib parent dirs for -L dependency= (transitive deps live in separate dirs).
        let mut dep_dirs: Vec<PathBuf> = Vec::new();
        let mut stack = vec![profile_dir.clone()];
        while let Some(dir) = stack.pop() {
            let entries = match std::fs::read_dir(&dir) {
                Ok(e) => e,
                Err(_) => continue,
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                    if fname.starts_with("lib") && fname.ends_with(".rlib") {
                        if let Some(parent) = p.parent() {
                            if !dep_dirs.iter().any(|d| d == parent) {
                                dep_dirs.push(parent.to_path_buf());
                            }
                        }
                    }
                }
            }
        }
        if !dep_dirs.iter().any(|d| d == deps_dir) {
            dep_dirs.push(deps_dir.to_path_buf());
        }

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let lib_rs = manifest_dir.join("src").join("lib.rs");
        let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
        let mut cmd = Command::new(&rustc);
        cmd.args([
            "--edition",
            "2021",
            "--crate-name",
            "apin_meter",
            "--crate-type",
            "cdylib",
        ]);
        for d in &dep_dirs {
            cmd.arg("-L").arg(format!("dependency={}", d.display()));
        }
        cmd.args([
            "--extern",
            &format!("libc={}", libc_rlib.display()),
            "--extern",
            &format!("serde_json={}", serde_json_rlib.display()),
            "-o",
            out_so.to_str().unwrap(),
            lib_rs.to_str().unwrap(),
        ]);
        let status = cmd.status().expect("failed to invoke rustc for cdylib");
        assert!(status.success(), "rustc cdylib build failed");
        out_so
    }

    #[test]
    fn direct_api_counters_budget_nan_and_non_threaded_mutex() {
        let _test_guard = TEST_SERIALIZE.lock().unwrap();
        let mock_so = compile_mock_so("mock_stan_direct");
        let so_c = CString::new(mock_so.to_str().unwrap()).unwrap();

        apin_meter_reset_counts();
        unsafe {
            assert_eq!(apin_meter_configure(so_c.as_ptr(), 5), 0);
        }

        // Construct non-threaded model
        let mut err: *mut c_char = ptr::null_mut();
        let data_c = CString::new("NON_THREADED_MODEL").unwrap();
        let model = unsafe { bs_model_construct(data_c.as_ptr(), 42, &mut err) };
        assert!(!model.is_null());
        assert!(err.is_null());
        assert_eq!(unsafe { bs_param_unc_num(model) }, 2);
        assert_eq!(unsafe { bs_param_num(model, true, true) }, 4);

        // Multi-threaded access on non-STAN_THREADS model must serialize via Mutex!
        // Use 4 calls (within budget=5) across 4 concurrent threads.
        apin_meter_set_budget(8);
        let model_addr = model as usize;
        let handles: Vec<_> = (0..6)
            .map(|i| {
                thread::spawn(move || {
                    let m = model_addr as *const c_void;
                    let theta = [i as f64 * 0.1, 0.2];
                    let mut lp = 0.0;
                    let mut grad = [0.0; 2];
                    let mut e: *mut c_char = ptr::null_mut();
                    let rc = unsafe {
                        bs_log_density_gradient(
                            m,
                            true,
                            true,
                            theta.as_ptr(),
                            &mut lp,
                            grad.as_mut_ptr(),
                            &mut e,
                        )
                    };
                    assert_eq!(rc, 0);
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }

        // Check mock race detector via dlsym
        let h_mock = unsafe { libc::dlopen(so_c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        let race_fn: unsafe extern "C" fn() -> c_int =
            unsafe { load_sym(h_mock, b"mock_race_detected\0").unwrap() };
        assert_eq!(
            unsafe { race_fn() },
            0,
            "concurrent access entered non-STAN_THREADS model!"
        );
        unsafe { libc::dlclose(h_mock) };

        // 7th call: NaN theta produces NaN lp -> nan_inf_rejects += 1
        let nan_theta = [f64::NAN, 0.0];
        let mut lp = 0.0;
        let rc =
            unsafe { bs_log_density(model, true, true, nan_theta.as_ptr(), &mut lp, &mut err) };
        assert_eq!(rc, 0);
        assert!(lp.is_nan());

        // 8th call: domain error (rc != 0) -> real error freed cleanly via bs_free_error_msg + nan_inf_rejects += 1
        let bad_theta = [1000.0, 0.0];
        let rc_err =
            unsafe { bs_log_density(model, true, true, bad_theta.as_ptr(), &mut lp, &mut err) };
        assert_eq!(rc_err, 1);
        assert!(!err.is_null());
        unsafe { bs_free_error_msg(err) };

        // 9th call: exceeds budget=8 -> returns 1 with proxy error message freed via bs_free_error_msg
        let ok_theta = [0.5, -0.5];
        let mut hvp = [0.0; 2];
        let v = [1.0, 2.0];
        let mut err2: *mut c_char = ptr::null_mut();
        let rc_budget = unsafe {
            bs_log_density_hvp(
                model,
                true,
                true,
                ok_theta.as_ptr(),
                v.as_ptr(),
                &mut lp,
                hvp.as_mut_ptr(),
                &mut err2,
            )
        };
        assert_eq!(rc_budget, 1);
        assert!(!err2.is_null());
        let msg = unsafe { CStr::from_ptr(err2).to_string_lossy().into_owned() };
        assert!(msg.contains("evaluation budget exceeded"), "got {msg}");
        unsafe { bs_free_error_msg(err2) };

        let mut counts = ApinMeterCounts::default();
        unsafe { apin_meter_get_counts(&mut counts) };
        assert_eq!(counts.log_density_gradient, 6);
        assert_eq!(counts.log_density, 2);
        assert_eq!(counts.log_density_hvp, 0);
        assert_eq!(counts.nan_inf_rejects, 2);
        assert_eq!(counts.budget_rejects, 1);

        unsafe { bs_model_destruct(model) };
    }

    #[test]
    fn cdylib_dlopen_21_symbols_and_envelope_unwrap() {
        let _test_guard = TEST_SERIALIZE.lock().unwrap();
        let mock_so = compile_mock_so("mock_stan_cdylib");
        let meter_so = locate_or_build_cdylib();
        let meter_c = CString::new(meter_so.to_str().unwrap()).unwrap();

        let h = unsafe { libc::dlopen(meter_c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        assert!(!h.is_null(), "dlopen(libapin_meter.so) failed");

        unsafe {
            // Verify all 21+ BridgeStan 2.9 symbols resolve cleanly via dlsym
            let maj: *const c_int = load_sym(h, b"bs_major_version\0").unwrap();
            let min: *const c_int = load_sym(h, b"bs_minor_version\0").unwrap();
            let pat: *const c_int = load_sym(h, b"bs_patch_version\0").unwrap();
            assert_eq!((*maj, *min, *pat), (2, 9, 0));

            let f_construct: BsModelConstructFn = load_sym(h, b"bs_model_construct\0").unwrap();
            let f_destruct: BsModelDestructFn = load_sym(h, b"bs_model_destruct\0").unwrap();
            let f_free_err: BsFreeErrorMsgFn = load_sym(h, b"bs_free_error_msg\0").unwrap();
            let f_name: BsNameFn = load_sym(h, b"bs_name\0").unwrap();
            let f_info: BsModelInfoFn = load_sym(h, b"bs_model_info\0").unwrap();
            let f_unc_num: BsParamUncNumFn = load_sym(h, b"bs_param_unc_num\0").unwrap();
            let f_num: BsParamNumFn = load_sym(h, b"bs_param_num\0").unwrap();
            let f_names: BsParamNamesFn = load_sym(h, b"bs_param_names\0").unwrap();
            let f_unc_names: BsParamUncNamesFn = load_sym(h, b"bs_param_unc_names\0").unwrap();
            let f_ld: BsLogDensityFn = load_sym(h, b"bs_log_density\0").unwrap();
            let f_ldg: BsLogDensityGradientFn = load_sym(h, b"bs_log_density_gradient\0").unwrap();
            let f_ldh: BsLogDensityHessianFn = load_sym(h, b"bs_log_density_hessian\0").unwrap();
            let f_ld_hvp_long: BsLogDensityHvpFn =
                load_sym(h, b"bs_log_density_hessian_vector_product\0").unwrap();
            let f_ld_hvp_short: BsLogDensityHvpFn = load_sym(h, b"bs_log_density_hvp\0").unwrap();
            let f_constrain: BsParamConstrainFn = load_sym(h, b"bs_param_constrain\0").unwrap();
            let f_unconstrain: BsParamUnconstrainFn =
                load_sym(h, b"bs_param_unconstrain\0").unwrap();
            let f_unconstrain_json: BsParamUnconstrainJsonFn =
                load_sym(h, b"bs_param_unconstrain_json\0").unwrap();
            let f_rng_c: BsRngConstructFn = load_sym(h, b"bs_rng_construct\0").unwrap();
            let f_rng_d: BsRngDestructFn = load_sym(h, b"bs_rng_destruct\0").unwrap();

            let f_reset: unsafe extern "C" fn() =
                load_sym(h, b"apin_meter_reset_counts\0").unwrap();
            let f_set_budget: unsafe extern "C" fn(u64) =
                load_sym(h, b"apin_meter_set_budget\0").unwrap();
            let f_get_counts: unsafe extern "C" fn(*mut ApinMeterCounts) =
                load_sym(h, b"apin_meter_get_counts\0").unwrap();
            let f_get_total_evals: unsafe extern "C" fn() -> u64 =
                load_sym(h, b"apin_meter_get_total_evals\0").unwrap();
            let f_get_hess_equiv: unsafe extern "C" fn() -> u64 =
                load_sym(h, b"apin_meter_get_hessian_grad_equiv\0").unwrap();
            let f_get_grad_equiv: unsafe extern "C" fn() -> u64 =
                load_sym(h, b"apin_meter_get_grad_equiv_evals\0").unwrap();
            let sym_hvp_cost: *const u64 = load_sym(h, b"BS_METER_HVP_GRAD_EQUIV_COST\0").unwrap();
            let sym_ld_grad: *const AtomicU64 =
                load_sym(h, b"BS_METER_CALLS_LOG_DENSITY_GRADIENT\0").unwrap();

            assert_eq!(*sym_hvp_cost, 2);

            f_reset();
            // Gradient-equivalent budget:
            //   1 * ld (1) + 1 * ldg (1) + 1 * ldh(d=2) (2*2=4) + 1 * hvp (2) = 8.
            f_set_budget(8);

            // Use envelope JSON in `data` without calling apin_meter_configure!
            let env_json = serde_json::json!({
                "__apin_real_so": mock_so.to_str().unwrap(),
                "__apin_real_data": "THREADED_ENVELOPE"
            })
            .to_string();
            let env_c = CString::new(env_json).unwrap();
            let mut err: *mut c_char = ptr::null_mut();
            let m = f_construct(env_c.as_ptr(), 7, &mut err);
            assert!(!m.is_null());
            assert!(err.is_null());

            // Verify unwrapped real_data reached mock bs_model_construct
            assert_eq!(
                CStr::from_ptr(f_name(m)).to_str().unwrap(),
                "THREADED_ENVELOPE"
            );
            assert!(CStr::from_ptr(f_info(m))
                .to_str()
                .unwrap()
                .contains("STAN_THREADS=true"));
            assert_eq!(f_unc_num(m), 2);
            assert_eq!(f_num(m, false, false), 2);
            assert_eq!(
                CStr::from_ptr(f_names(m, true, true)).to_str().unwrap(),
                "x,y"
            );
            assert_eq!(CStr::from_ptr(f_unc_names(m)).to_str().unwrap(), "x,y");

            // Exercise all 4 eval endpoints (4 total = exact budget) + constrain/unconstrain/rng
            let theta = [1.0, -2.0];
            let v = [0.5, -0.5];
            let mut lp = 0.0;
            let mut grad = [0.0; 2];
            let mut hess = [0.0; 4];
            let mut hvp = [0.0; 2];

            assert_eq!(f_ld(m, true, true, theta.as_ptr(), &mut lp, &mut err), 0);
            assert_eq!(
                f_ldg(
                    m,
                    true,
                    true,
                    theta.as_ptr(),
                    &mut lp,
                    grad.as_mut_ptr(),
                    &mut err
                ),
                0
            );
            assert_eq!(
                f_ldh(
                    m,
                    true,
                    true,
                    theta.as_ptr(),
                    &mut lp,
                    grad.as_mut_ptr(),
                    hess.as_mut_ptr(),
                    &mut err
                ),
                0
            );
            assert_eq!(
                f_ld_hvp_long(
                    m,
                    true,
                    true,
                    theta.as_ptr(),
                    v.as_ptr(),
                    &mut lp,
                    hvp.as_mut_ptr(),
                    &mut err
                ),
                0
            );

            // 5th eval via bs_log_density_hvp alias hits budget cutoff
            let mut budget_err: *mut c_char = ptr::null_mut();
            assert_eq!(
                f_ld_hvp_short(
                    m,
                    true,
                    true,
                    theta.as_ptr(),
                    v.as_ptr(),
                    &mut lp,
                    hvp.as_mut_ptr(),
                    &mut budget_err
                ),
                1
            );
            assert!(!budget_err.is_null());
            f_free_err(budget_err);

            // Constrain / unconstrain / rng do NOT consume eval budget
            let rng = f_rng_c(99, &mut err);
            assert!(!rng.is_null());
            let mut out_c = [0.0; 2];
            let mut out_u = [0.0; 2];
            assert_eq!(
                f_constrain(
                    m,
                    false,
                    false,
                    theta.as_ptr(),
                    out_c.as_mut_ptr(),
                    rng,
                    &mut err
                ),
                0
            );
            assert_eq!(
                f_unconstrain(m, out_c.as_ptr(), out_u.as_mut_ptr(), &mut err),
                0
            );
            let j_c = CString::new("{}").unwrap();
            assert_eq!(
                f_unconstrain_json(m, j_c.as_ptr(), out_u.as_mut_ptr(), &mut err),
                0
            );
            f_rng_d(rng);

            let mut counts = ApinMeterCounts::default();
            f_get_counts(&mut counts);
            assert_eq!(counts.log_density, 1);
            assert_eq!(counts.log_density_gradient, 1);
            assert_eq!(counts.log_density_hessian, 1);
            assert_eq!(counts.log_density_hvp, 1);
            assert_eq!(counts.param_constrain, 1);
            assert_eq!(counts.param_unconstrain, 2);
            assert_eq!(counts.budget_rejects, 1);
            assert_eq!(f_get_hess_equiv(), 4);
            assert_eq!(f_get_grad_equiv(), 7);
            assert_eq!(f_get_total_evals(), 8);
            assert_eq!((*sym_ld_grad).load(Ordering::SeqCst), 1);

            f_destruct(m);
            libc::dlclose(h);
        }
    }

    #[test]
    fn hvp_and_hessian_r_shims_parity_cost_and_budget_boundaries() {
        let _test_guard = TEST_SERIALIZE.lock().unwrap();
        let mock_so = compile_mock_so("mock_stan_r_shims");
        let mock_c = CString::new(mock_so.to_str().unwrap()).unwrap();
        let meter_so = locate_or_build_cdylib();
        let meter_c = CString::new(meter_so.to_str().unwrap()).unwrap();

        type BsLogDensityHessianRFn = unsafe extern "C" fn(
            *const *const c_void,
            *const c_int,
            *const c_int,
            *const c_double,
            *mut c_double,
            *mut c_double,
            *mut c_double,
            *mut c_int,
            *mut *mut c_char,
            *mut *mut c_void,
        );
        type BsLogDensityHvpRFn = unsafe extern "C" fn(
            *const *const c_void,
            *const c_int,
            *const c_int,
            *const c_double,
            *const c_double,
            *mut c_double,
            *mut c_double,
            *mut c_int,
            *mut *mut c_char,
            *mut *mut c_void,
        );

        let h = unsafe { libc::dlopen(meter_c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        assert!(!h.is_null(), "dlopen(libapin_meter.so) failed");
        let h_mock = unsafe { libc::dlopen(mock_c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        assert!(!h_mock.is_null(), "dlopen(mock_stan_r_shims) failed");

        unsafe {
            let f_cfg: unsafe extern "C" fn(*const c_char, u64) -> c_int =
                load_sym(h, b"apin_meter_configure\0").unwrap();
            let f_reset: unsafe extern "C" fn() =
                load_sym(h, b"apin_meter_reset_counts\0").unwrap();
            let f_set_budget: unsafe extern "C" fn(u64) =
                load_sym(h, b"apin_meter_set_budget\0").unwrap();
            let f_get_counts: unsafe extern "C" fn(*mut ApinMeterCounts) =
                load_sym(h, b"apin_meter_get_counts\0").unwrap();
            let f_get_total_evals: unsafe extern "C" fn() -> u64 =
                load_sym(h, b"apin_meter_get_total_evals\0").unwrap();
            let f_get_hess_equiv: unsafe extern "C" fn() -> u64 =
                load_sym(h, b"apin_meter_get_hessian_grad_equiv\0").unwrap();
            let f_get_grad_equiv: unsafe extern "C" fn() -> u64 =
                load_sym(h, b"apin_meter_get_grad_equiv_evals\0").unwrap();
            let f_construct: BsModelConstructFn = load_sym(h, b"bs_model_construct\0").unwrap();
            let f_destruct: BsModelDestructFn = load_sym(h, b"bs_model_destruct\0").unwrap();
            let f_free_err: BsFreeErrorMsgFn = load_sym(h, b"bs_free_error_msg\0").unwrap();
            let f_ld: BsLogDensityFn = load_sym(h, b"bs_log_density\0").unwrap();
            let f_hess_r: BsLogDensityHessianRFn =
                load_sym(h, b"bs_log_density_hessian_R\0").unwrap();
            let f_hvp_r: BsLogDensityHvpRFn =
                load_sym(h, b"bs_log_density_hessian_vector_product_R\0").unwrap();
            let f_last_propto: unsafe extern "C" fn() -> c_int =
                load_sym(h_mock, b"mock_last_propto\0").unwrap();
            let f_last_jacobian: unsafe extern "C" fn() -> c_int =
                load_sym(h_mock, b"mock_last_jacobian\0").unwrap();

            assert_eq!(f_cfg(mock_c.as_ptr(), 0), 0);
            f_reset();

            let mut err: *mut c_char = ptr::null_mut();
            let m = f_construct(ptr::null(), 11, &mut err);
            assert!(!m.is_null());
            assert!(err.is_null());
            let m_ptr: *const c_void = m;

            let theta = [1.5, -2.5];
            let v = [3.0, -4.0];
            let expected_lp = -0.5 * (1.5 * 1.5 + 2.5 * 2.5);
            let mut lp = 0.0;
            let mut grad = [0.0; 2];
            let mut hess = [0.0; 4];
            let mut hvp = [0.0; 2];
            let mut rc: c_int = -99;
            let mut err_ptr: *mut c_void = ptr::null_mut();

            // 1. Hessian_R with budget=3 must be rejected (cost on d=2 is 2*2=4).
            f_set_budget(3);
            let propto_false: c_int = 0;
            let jac_true: c_int = 1;
            f_hess_r(
                &m_ptr,
                &propto_false,
                &jac_true,
                theta.as_ptr(),
                &mut lp,
                grad.as_mut_ptr(),
                hess.as_mut_ptr(),
                &mut rc,
                &mut err,
                &mut err_ptr,
            );
            assert_eq!(rc, 1);
            assert!(!err.is_null());
            assert_eq!(err_ptr, err as *mut c_void);
            f_free_err(err);
            err = ptr::null_mut();
            assert_eq!(f_get_total_evals(), 0);
            assert_eq!(f_get_hess_equiv(), 0);

            // 2. Budget=7 allows Hessian_R (cost 4) + HVP_R (cost 2) = 6, leaving 1 slot.
            f_set_budget(7);
            f_hess_r(
                &m_ptr,
                &propto_false,
                &jac_true,
                theta.as_ptr(),
                &mut lp,
                grad.as_mut_ptr(),
                hess.as_mut_ptr(),
                &mut rc,
                &mut err,
                &mut err_ptr,
            );
            assert_eq!(rc, 0);
            assert!(err.is_null() && err_ptr.is_null());
            assert_eq!(f_last_propto(), 0);
            assert_eq!(f_last_jacobian(), 1);
            assert!((lp - expected_lp).abs() < 1e-12);
            assert_eq!(grad, [-1.5, 2.5]);
            assert_eq!(hess, [-1.0, 0.0, 0.0, -1.0]);

            let propto_true: c_int = 2;
            let jac_false: c_int = 0;
            f_hvp_r(
                &m_ptr,
                &propto_true,
                &jac_false,
                theta.as_ptr(),
                v.as_ptr(),
                &mut lp,
                hvp.as_mut_ptr(),
                &mut rc,
                &mut err,
                &mut err_ptr,
            );
            assert_eq!(rc, 0);
            assert!(err.is_null() && err_ptr.is_null());
            assert_eq!(f_last_propto(), 1);
            assert_eq!(f_last_jacobian(), 0);
            assert!((lp - expected_lp).abs() < 1e-12);
            assert_eq!(hvp, [-3.0, 4.0]);

            // 3. Second HVP_R (cost 2) cannot fit in remaining 1 slot; must reject without charging.
            f_hvp_r(
                &m_ptr,
                &propto_true,
                &jac_false,
                theta.as_ptr(),
                v.as_ptr(),
                &mut lp,
                hvp.as_mut_ptr(),
                &mut rc,
                &mut err,
                &mut err_ptr,
            );
            assert_eq!(rc, 1);
            assert!(!err.is_null());
            assert_eq!(err_ptr, err as *mut c_void);
            f_free_err(err);
            err = ptr::null_mut();

            // 4. Scalar log_density (cost 1) still fits in the remaining 1 slot.
            assert_eq!(f_ld(m, true, true, theta.as_ptr(), &mut lp, &mut err), 0);
            assert!(err.is_null());

            // 5. Non-finite HVP output increments nan_inf_rejects.
            f_set_budget(0);
            let nan_v = [f64::NAN, 1.0];
            f_hvp_r(
                &m_ptr,
                &propto_true,
                &jac_false,
                theta.as_ptr(),
                nan_v.as_ptr(),
                &mut lp,
                hvp.as_mut_ptr(),
                &mut rc,
                &mut err,
                &mut err_ptr,
            );
            assert_eq!(rc, 0);
            assert!(hvp[0].is_nan());

            // 6. Null-arg guard on _R shim returns error and sets err_ptr without UB.
            f_hess_r(
                ptr::null(),
                &propto_false,
                &jac_true,
                theta.as_ptr(),
                &mut lp,
                grad.as_mut_ptr(),
                hess.as_mut_ptr(),
                &mut rc,
                &mut err,
                &mut err_ptr,
            );
            assert_eq!(rc, 1);
            assert!(!err.is_null());
            assert_eq!(err_ptr, err as *mut c_void);
            f_free_err(err);

            let mut counts = ApinMeterCounts::default();
            f_get_counts(&mut counts);
            assert_eq!(counts.log_density, 1);
            assert_eq!(counts.log_density_hessian, 1);
            assert_eq!(counts.log_density_hvp, 2);
            assert_eq!(counts.nan_inf_rejects, 1);
            assert_eq!(counts.budget_rejects, 2);
            assert_eq!(f_get_hess_equiv(), 4);
            assert_eq!(f_get_grad_equiv(), 4 + 2 * 2);
            assert_eq!(f_get_total_evals(), 1 + 4 + 2 * 2);

            f_reset();
            assert_eq!(f_get_hess_equiv(), 0);
            assert_eq!(f_get_grad_equiv(), 0);
            assert_eq!(f_get_total_evals(), 0);

            f_destruct(m);
            libc::dlclose(h_mock);
            libc::dlclose(h);
        }
    }

    #[test]
    fn bs_set_print_callback_symbol_resolves_and_is_optional_on_real_lib() {
        let _g = TEST_SERIALIZE.lock().unwrap_or_else(|e| e.into_inner());
        let mock = compile_mock_so("mock_print_cb");
        let meter = locate_or_build_cdylib();
        let meter_c = CString::new(meter.to_str().unwrap()).unwrap();
        let mock_c = CString::new(mock.to_str().unwrap()).unwrap();
        unsafe {
            let h = libc::dlopen(meter_c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            assert!(!h.is_null(), "dlopen meter failed");
            let _ = libc::dlerror();

            let sym: *mut c_void = libc::dlsym(h, c"bs_set_print_callback".as_ptr());
            assert!(
                !sym.is_null(),
                "bs_set_print_callback symbol missing from meter"
            );

            type SetPrintCb = unsafe extern "C" fn(*const c_void, *mut *mut c_char) -> c_int;
            type Configure = unsafe extern "C" fn(*const c_char, u64) -> c_int;
            type FreeErr = unsafe extern "C" fn(*mut c_char);
            let f_set: SetPrintCb = std::mem::transmute(sym);
            let f_cfg: Configure =
                std::mem::transmute(libc::dlsym(h, c"apin_meter_configure".as_ptr()));
            let f_free_err: FreeErr =
                std::mem::transmute(libc::dlsym(h, c"bs_free_error_msg".as_ptr()));

            // Can be called before any real lib is loaded.
            let mut err: *mut c_char = ptr::null_mut();
            let rc = f_set(ptr::null(), &mut err as *mut *mut c_char);
            assert_eq!(rc, 0);
            if !err.is_null() {
                f_free_err(err);
            }

            // Mock lib does NOT export bs_set_print_callback; configure/load must still succeed.
            let rc_cfg = f_cfg(mock_c.as_ptr(), 10);
            assert_eq!(
                rc_cfg, 0,
                "configure should succeed even when real lib lacks bs_set_print_callback"
            );

            // Calling again after load should also succeed (forward is optional/no-op).
            let mut err2: *mut c_char = ptr::null_mut();
            let rc2 = f_set(ptr::null(), &mut err2 as *mut *mut c_char);
            assert_eq!(rc2, 0);
            if !err2.is_null() {
                f_free_err(err2);
            }

            libc::dlclose(h);
        }
    }

    #[test]
    fn apin_meter_counts_file_atomic_ledger_and_destruct_flush() {
        let _test_guard = TEST_SERIALIZE.lock().unwrap_or_else(|e| e.into_inner());
        let mock_so = compile_mock_so("mock_stan_counts_file");
        let so_c = CString::new(mock_so.to_str().unwrap()).unwrap();
        let dir = std::env::temp_dir().join(format!("apin_meter_ledger_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ledger_path = dir.join("meter_counts.json");
        let _ = std::fs::remove_file(&ledger_path);

        let prev_env = std::env::var_os("APIN_METER_COUNTS_FILE");
        std::env::set_var("APIN_METER_COUNTS_FILE", &ledger_path);

        apin_meter_reset_counts();
        unsafe {
            assert_eq!(apin_meter_configure(so_c.as_ptr(), 8), 0);
            let mut err: *mut c_char = ptr::null_mut();
            let model = bs_model_construct(ptr::null(), 123, &mut err);
            assert!(!model.is_null());

            let theta = [0.25, -0.75];
            let v = [1.0, -1.0];
            let mut lp = 0.0;
            let mut grad = [0.0; 2];
            let mut hvp = [0.0; 2];
            let mut hess = [0.0; 4];

            assert_eq!(
                bs_log_density(model, true, true, theta.as_ptr(), &mut lp, &mut err),
                0
            );
            assert_eq!(
                bs_log_density_gradient(
                    model,
                    true,
                    true,
                    theta.as_ptr(),
                    &mut lp,
                    grad.as_mut_ptr(),
                    &mut err
                ),
                0
            );
            assert_eq!(
                bs_log_density_hessian_vector_product(
                    model,
                    true,
                    true,
                    theta.as_ptr(),
                    v.as_ptr(),
                    &mut lp,
                    hvp.as_mut_ptr(),
                    &mut err
                ),
                0
            );
            assert_eq!(
                bs_log_density_hessian(
                    model,
                    true,
                    true,
                    theta.as_ptr(),
                    &mut lp,
                    grad.as_mut_ptr(),
                    hess.as_mut_ptr(),
                    &mut err
                ),
                0
            );
            // Total so far: ld(1) + grad(1) + hvp(2) + hess(2*2=4) = 8 == budget.
            let mut berr: *mut c_char = ptr::null_mut();
            assert_eq!(
                bs_log_density(model, true, true, theta.as_ptr(), &mut lp, &mut berr),
                1
            );
            if !berr.is_null() {
                bs_free_error_msg(berr);
            }

            // Destruct triggers atomic flush to APIN_METER_COUNTS_FILE.
            bs_model_destruct(model);
        }

        match prev_env {
            Some(v) => std::env::set_var("APIN_METER_COUNTS_FILE", v),
            None => std::env::remove_var("APIN_METER_COUNTS_FILE"),
        }

        let raw =
            std::fs::read_to_string(&ledger_path).expect("counts file should exist after destruct");
        let parsed: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON ledger");
        assert_eq!(parsed["log_density_calls"], 1);
        assert_eq!(parsed["log_density_grad_calls"], 1);
        assert_eq!(parsed["hvp_calls"], 1);
        assert_eq!(parsed["hessian_calls"], 1);
        assert_eq!(parsed["hessian_grad_equiv"], 4);
        assert_eq!(parsed["grad_equiv_evals"], 7);
        assert_eq!(parsed["total_evals"], 8);
        assert_eq!(parsed["budget_rejects"], 1);

        // Explicit helper writes cleanly too.
        let explicit_path = dir.join("nested").join("explicit_counts.json");
        let explicit_c = CString::new(explicit_path.to_str().unwrap()).unwrap();
        assert_eq!(
            unsafe { apin_meter_write_counts_file(explicit_c.as_ptr()) },
            0
        );
        let parsed2: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&explicit_path).unwrap()).unwrap();
        assert_eq!(parsed2, parsed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_line_padding_alignment_and_disjoint_addresses() {
        assert_eq!(std::mem::align_of::<CachePaddedAtomicU64>(), 64);
        assert_eq!(std::mem::size_of::<CachePaddedAtomicU64>(), 64);
        assert_eq!(std::mem::align_of::<ShardCounters>(), 128);
        assert_eq!(std::mem::size_of::<ShardCounters>(), 128);

        let addrs = [
            &BS_METER_CALLS_LOG_DENSITY as *const _ as usize,
            &BS_METER_CALLS_LOG_DENSITY_GRADIENT as *const _ as usize,
            &BS_METER_CALLS_LOG_DENSITY_HESSIAN as *const _ as usize,
            &BS_METER_CALLS_LOG_DENSITY_HESSIAN_GRAD_EQUIV as *const _ as usize,
            &BS_METER_CALLS_LOG_DENSITY_HVP as *const _ as usize,
            &BS_METER_CALLS_PARAM_CONSTRAIN as *const _ as usize,
            &BS_METER_CALLS_PARAM_UNCONSTRAIN as *const _ as usize,
            &BS_METER_NAN_INF_REJECTS as *const _ as usize,
            &BS_METER_BUDGET_REJECTS as *const _ as usize,
            &BS_METER_GRAD_EQUIV_EVALS as *const _ as usize,
            &TOTAL_EVALS as *const _ as usize,
            &MAX_EVALS as *const _ as usize,
            &CONTROL_PAUSED as *const _ as usize,
        ];
        for (i, &a) in addrs.iter().enumerate() {
            assert_eq!(
                a % 64,
                0,
                "counter[{i}] address 0x{a:x} is not 64-byte aligned"
            );
            for (j, &b) in addrs.iter().enumerate().skip(i + 1) {
                assert!(
                    a.abs_diff(b) >= 64,
                    "counters {i} and {j} share a 64-byte cache line (diff={})",
                    a.abs_diff(b)
                );
            }
        }
        // Adjacent shards must sit on strictly distinct 128-byte aligned cache lines.
        for i in 0..(METER_COUNTER_SHARDS - 1) {
            let a = &COUNTER_SHARDS[i] as *const _ as usize;
            let b = &COUNTER_SHARDS[i + 1] as *const _ as usize;
            assert_eq!(a % 128, 0);
            assert_eq!(b - a, 128);
        }
    }

    #[test]
    fn four_core_concurrent_metering_and_budget_exactness() {
        let _test_guard = TEST_SERIALIZE.lock().unwrap_or_else(|e| e.into_inner());
        let mock_so = compile_mock_so("mock_stan_4core_padded");
        let so_c = CString::new(mock_so.to_str().unwrap()).unwrap();
        let data_c = CString::new("THREADED_4CORE").unwrap();

        unsafe {
            assert_eq!(apin_meter_configure(so_c.as_ptr(), 0), 0);
            apin_meter_reset_counts();
            let mut err: *mut c_char = ptr::null_mut();
            let model = bs_model_construct(data_c.as_ptr(), 77, &mut err);
            assert!(!model.is_null());
            assert!(err.is_null());

            // 1. Unbounded passive mode: 4 concurrent threads x 10_000 gradient evals = 40_000 exact.
            let model_addr = model as usize;
            let n_threads = 4usize;
            let iters = 10_000usize;
            let handles: Vec<_> = (0..n_threads)
                .map(|tid| {
                    thread::spawn(move || {
                        let m = model_addr as *const c_void;
                        let theta = [0.1 * (tid as f64 + 1.0), -0.2];
                        let mut lp = 0.0;
                        let mut grad = [0.0; 2];
                        let mut local_err: *mut c_char = ptr::null_mut();
                        for _ in 0..iters {
                            let rc = bs_log_density_gradient(
                                m,
                                true,
                                true,
                                theta.as_ptr(),
                                &mut lp,
                                grad.as_mut_ptr(),
                                &mut local_err,
                            );
                            assert_eq!(rc, 0);
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }

            let mut counts = ApinMeterCounts::default();
            apin_meter_get_counts(&mut counts);
            assert_eq!(counts.log_density_gradient, (n_threads * iters) as u64);
            assert_eq!(
                apin_meter_get_grad_equiv_evals(),
                (n_threads * iters) as u64
            );
            assert_eq!(apin_meter_get_total_evals(), (n_threads * iters) as u64);
            assert_eq!(counts.budget_rejects, 0);
            assert_eq!(
                BS_METER_CALLS_LOG_DENSITY_GRADIENT.load(Ordering::SeqCst),
                (n_threads * iters) as u64
            );

            // 2. Budgeted mode: 4 concurrent threads x 2_000 attempts against hard budget = 3_000.
            apin_meter_reset_counts();
            apin_meter_set_budget(3_000);
            let b_iters = 2_000usize;
            let handles_b: Vec<_> = (0..n_threads)
                .map(|tid| {
                    thread::spawn(move || {
                        let m = model_addr as *const c_void;
                        let theta = [0.1 * (tid as f64 + 1.0), 0.3];
                        let mut lp = 0.0;
                        let mut grad = [0.0; 2];
                        for _ in 0..b_iters {
                            let mut local_err: *mut c_char = ptr::null_mut();
                            let _ = bs_log_density_gradient(
                                m,
                                true,
                                true,
                                theta.as_ptr(),
                                &mut lp,
                                grad.as_mut_ptr(),
                                &mut local_err,
                            );
                            if !local_err.is_null() {
                                bs_free_error_msg(local_err);
                            }
                        }
                    })
                })
                .collect();
            for h in handles_b {
                h.join().unwrap();
            }

            let mut counts_b = ApinMeterCounts::default();
            apin_meter_get_counts(&mut counts_b);
            assert_eq!(counts_b.log_density_gradient, 3_000);
            assert_eq!(apin_meter_get_total_evals(), 3_000);
            assert_eq!(
                counts_b.budget_rejects,
                (n_threads * b_iters - 3_000) as u64
            );

            bs_model_destruct(model);
        }
    }

    #[test]
    fn concurrent_budget_transitions_preserve_all_reservations_and_passive_increments() {
        let _test_guard = TEST_SERIALIZE.lock().unwrap_or_else(|e| e.into_inner());
        let mock_so = compile_mock_so("mock_stan_budget_transitions");
        let so_c = CString::new(mock_so.to_str().unwrap()).unwrap();
        let data_c = CString::new("THREADED_TRANSITIONS").unwrap();

        unsafe {
            assert_eq!(apin_meter_configure(so_c.as_ptr(), 0), 0);
            apin_meter_reset_counts();
            let mut err: *mut c_char = ptr::null_mut();
            let model = bs_model_construct(data_c.as_ptr(), 91, &mut err);
            assert!(!model.is_null());

            let model_addr = model as usize;
            let n_workers = 4usize;
            let iters_per_worker = 4_000usize;
            let total_attempts = (n_workers * iters_per_worker) as u64;
            let start_barrier = Arc::new(std::sync::Barrier::new(n_workers + 1));
            let worker_ok = Arc::new(AtomicU64::new(0));
            let worker_rej = Arc::new(AtomicU64::new(0));

            let mut handles = Vec::new();
            for tid in 0..n_workers {
                let b = Arc::clone(&start_barrier);
                let ok = Arc::clone(&worker_ok);
                let rej = Arc::clone(&worker_rej);
                handles.push(thread::spawn(move || {
                    let m = model_addr as *const c_void;
                    let theta = [0.2 * (tid as f64 + 1.0), -0.4];
                    let mut lp = 0.0;
                    let mut grad = [0.0; 2];
                    b.wait();
                    for _ in 0..iters_per_worker {
                        let mut local_err: *mut c_char = ptr::null_mut();
                        let rc = bs_log_density_gradient(
                            m,
                            true,
                            true,
                            theta.as_ptr(),
                            &mut lp,
                            grad.as_mut_ptr(),
                            &mut local_err,
                        );
                        if !local_err.is_null() {
                            bs_free_error_msg(local_err);
                        }
                        if rc == 0 {
                            ok.fetch_add(1, Ordering::Relaxed);
                        } else {
                            rej.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }));
            }

            // Control thread transitions budget repeatedly while workers hammer the meter,
            // ending on a strict ceiling `final_cap` that must never be exceeded.
            let final_cap = 10_000u64;
            let b_ctrl = Arc::clone(&start_barrier);
            let ctrl = thread::spawn(move || {
                b_ctrl.wait();
                for step in 0..40u64 {
                    match step % 4 {
                        0 => apin_meter_set_budget(0),
                        1 => apin_meter_set_budget(6_000),
                        2 => apin_meter_set_budget(8_000),
                        _ => apin_meter_set_budget(final_cap),
                    }
                    let _ = apin_meter_get_total_evals();
                    thread::yield_now();
                }
                apin_meter_set_budget(final_cap);
            });

            for h in handles {
                h.join().unwrap();
            }
            ctrl.join().unwrap();

            let mut counts = ApinMeterCounts::default();
            apin_meter_get_counts(&mut counts);
            let ok_calls = worker_ok.load(Ordering::SeqCst);
            let rej_calls = worker_rej.load(Ordering::SeqCst);
            assert_eq!(ok_calls + rej_calls, total_attempts);
            // Zero lost passive increments or erased reservations:
            assert_eq!(counts.log_density_gradient, ok_calls);
            assert_eq!(apin_meter_get_total_evals(), ok_calls);
            assert_eq!(counts.budget_rejects, rej_calls);
            assert_eq!(TOTAL_EVALS.load(Ordering::SeqCst), ok_calls);

            bs_model_destruct(model);
        }
    }

    #[test]
    fn abi_v2_sync_counts_and_getters_contract() {
        let _test_guard = TEST_SERIALIZE.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(apin_meter_abi_version(), APIN_METER_ABI_VERSION);
        assert_eq!(APIN_METER_ABI_VERSION, 2);

        let mock_so = compile_mock_so("mock_stan_abi_v2");
        let so_c = CString::new(mock_so.to_str().unwrap()).unwrap();
        let data_c = CString::new("THREADED_ABI2").unwrap();
        unsafe {
            assert_eq!(apin_meter_configure(so_c.as_ptr(), 0), 0);
            apin_meter_reset_counts();
            let mut err: *mut c_char = ptr::null_mut();
            let model = bs_model_construct(data_c.as_ptr(), 5, &mut err);
            assert!(!model.is_null());

            let theta = [0.5, -0.5];
            let mut lp = 0.0;
            let mut grad = [0.0; 2];
            assert_eq!(
                bs_log_density_gradient(
                    model,
                    true,
                    true,
                    theta.as_ptr(),
                    &mut lp,
                    grad.as_mut_ptr(),
                    &mut err
                ),
                0
            );
            // Explicit sync updates exported BS_METER_* statics for direct dlsym readers.
            apin_meter_sync_counts();
            assert_eq!(
                BS_METER_CALLS_LOG_DENSITY_GRADIENT.load(Ordering::SeqCst),
                1
            );
            assert_eq!(BS_METER_GRAD_EQUIV_EVALS.load(Ordering::SeqCst), 1);
            assert_eq!(apin_meter_get_total_evals(), 1);

            bs_model_destruct(model);
        }
    }

    #[test]
    fn budget_reservation_rejects_u64_max_overflow_and_snapshots_do_not_publish_stale_totals() {
        let _test_guard = TEST_SERIALIZE.lock().unwrap_or_else(|e| e.into_inner());
        let mock_so = compile_mock_so("mock_stan_u64_overflow");
        let so_c = CString::new(mock_so.to_str().unwrap()).unwrap();
        let data_c = CString::new("THREADED_OVERFLOW").unwrap();

        unsafe {
            assert_eq!(apin_meter_configure(so_c.as_ptr(), u64::MAX), 0);
            apin_meter_reset_counts();
            let mut err: *mut c_char = ptr::null_mut();
            let model = bs_model_construct(data_c.as_ptr(), 11, &mut err);
            assert!(!model.is_null());

            // Seed TOTAL_EVALS at u64::MAX - 1 with budget = u64::MAX.
            // A cost-2 HVP call overflows u64 and MUST be rejected (never saturate to u64::MAX).
            {
                let _q = ControlQuiesceGuard::enter();
                TOTAL_EVALS.store(u64::MAX - 1, Ordering::Release);
                MAX_EVALS.store(u64::MAX, Ordering::Release);
            }
            let theta = [0.25, -0.25];
            let v = [1.0, 0.0];
            let mut lp = 0.0;
            let mut hvp = [0.0; 2];
            let mut ovf_err: *mut c_char = ptr::null_mut();
            let rc = bs_log_density_hessian_vector_product(
                model,
                true,
                true,
                theta.as_ptr(),
                v.as_ptr(),
                &mut lp,
                hvp.as_mut_ptr(),
                &mut ovf_err,
            );
            assert_eq!(rc, 1, "u64::MAX overflow must reject instead of saturating");
            assert!(!ovf_err.is_null());
            bs_free_error_msg(ovf_err);

            let mut counts = ApinMeterCounts::default();
            apin_meter_get_counts(&mut counts);
            assert_eq!(counts.log_density_hvp, 0);
            assert_eq!(counts.budget_rejects, 1);

            // Reset clears overflow state and concurrent snapshots + resets never leave stale totals.
            apin_meter_reset_counts();
            apin_meter_set_budget(0);
            let mut grad = [0.0; 2];
            for _ in 0..50 {
                assert_eq!(
                    bs_log_density_gradient(
                        model,
                        true,
                        true,
                        theta.as_ptr(),
                        &mut lp,
                        grad.as_mut_ptr(),
                        &mut err
                    ),
                    0
                );
            }
            assert_eq!(apin_meter_get_total_evals(), 50);
            apin_meter_reset_counts();
            assert_eq!(apin_meter_get_total_evals(), 0);
            assert_eq!(
                BS_METER_CALLS_LOG_DENSITY_GRADIENT.load(Ordering::SeqCst),
                0
            );

            bs_model_destruct(model);
        }
    }
}
