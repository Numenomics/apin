//! Micro-benchmark comparing 4-core contention on unpadded adjacent `SeqCst` atomics
//! (legacy `apin-meter` layout) versus cache-line-padded (`#[repr(C, align(64))]`)
//! thread-sharded counters.
//!
//! Run with:
//! `CARGO_INCREMENTAL=0 cargo run --release -p apin-meter --example bench_4core_contention`

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

#[repr(C)]
struct LegacyUnpadded {
    max_evals: AtomicU64,
    total_evals: AtomicU64,
    grad_calls: AtomicU64,
    grad_equiv: AtomicU64,
}

#[repr(C, align(128))]
struct PaddedShard {
    busy: AtomicU64,
    grad_calls: AtomicU64,
    _pad: [u64; 14],
}

#[repr(C, align(64))]
struct PaddedFlag {
    val: AtomicU64,
    _pad: [u64; 7],
}

const _: () = {
    assert!(std::mem::size_of::<PaddedShard>() == 128);
    assert!(std::mem::align_of::<PaddedShard>() == 128);
    assert!(std::mem::size_of::<PaddedFlag>() == 64);
    assert!(std::mem::align_of::<PaddedFlag>() == 64);
};

fn bench_legacy_unpadded_seqcst(threads: usize, iters_per_thread: u64) -> (f64, u64) {
    let state = Arc::new(LegacyUnpadded {
        max_evals: AtomicU64::new(0),
        total_evals: AtomicU64::new(0),
        grad_calls: AtomicU64::new(0),
        grad_equiv: AtomicU64::new(0),
    });
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    let t0 = Instant::now();
    for _ in 0..threads {
        let s = Arc::clone(&state);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            for _ in 0..iters_per_thread {
                if s.max_evals.load(Ordering::SeqCst) == 0 {
                    s.total_evals.fetch_add(1, Ordering::SeqCst);
                }
                s.grad_calls.fetch_add(1, Ordering::SeqCst);
                s.grad_equiv.fetch_add(1, Ordering::SeqCst);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let elapsed_ns = t0.elapsed().as_nanos() as f64;
    let total = state.grad_calls.load(Ordering::SeqCst);
    (elapsed_ns / (total as f64), total)
}

fn bench_padded_sharded(threads: usize, iters_per_thread: u64) -> (f64, u64) {
    let budget = Arc::new(PaddedFlag {
        val: AtomicU64::new(0),
        _pad: [0; 7],
    });
    let paused = Arc::new(PaddedFlag {
        val: AtomicU64::new(0),
        _pad: [0; 7],
    });
    let shards: Arc<Vec<PaddedShard>> = Arc::new(
        (0..threads)
            .map(|_| PaddedShard {
                busy: AtomicU64::new(0),
                grad_calls: AtomicU64::new(0),
                _pad: [0; 14],
            })
            .collect(),
    );
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    let t0 = Instant::now();
    for tid in 0..threads {
        let b = Arc::clone(&barrier);
        let bud = Arc::clone(&budget);
        let p = Arc::clone(&paused);
        let sh = Arc::clone(&shards);
        handles.push(thread::spawn(move || {
            b.wait();
            let slot = &sh[tid];
            for _ in 0..iters_per_thread {
                // Exact production ShardGuard Dekker-ordered hot path:
                slot.busy.fetch_add(1, Ordering::SeqCst);
                if p.val.load(Ordering::SeqCst) == 0 && bud.val.load(Ordering::Acquire) == 0 {
                    slot.grad_calls.fetch_add(1, Ordering::Relaxed);
                }
                slot.busy.fetch_sub(1, Ordering::Release);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let elapsed_ns = t0.elapsed().as_nanos() as f64;
    let total: u64 = shards
        .iter()
        .map(|s| s.grad_calls.load(Ordering::Acquire))
        .sum();
    (elapsed_ns / (total as f64), total)
}

fn main() {
    let threads = std::env::args()
        .nth(1)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4);
    let iters = std::env::args()
        .nth(2)
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(2_000_000);

    let (legacy_ns, legacy_tot) = bench_legacy_unpadded_seqcst(threads, iters);
    let (padded_ns, padded_tot) = bench_padded_sharded(threads, iters);
    let speedup = legacy_ns / padded_ns.max(1e-9);
    println!(
        "threads={threads} iters_per_thread={iters} total_ops={padded_tot} (check={legacy_tot})"
    );
    println!("  legacy_unpadded_seqcst : {legacy_ns:7.2} ns/op");
    println!("  padded_sharded_relaxed : {padded_ns:7.2} ns/op");
    println!("  speedup                : {speedup:7.2}x");
}
