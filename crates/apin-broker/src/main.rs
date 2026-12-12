//! CLI for `apin-broker`:
//! - `apin-broker run ...` : launch a confined Python or native worker over AF_UNIX IPC
//! - `apin-broker bench ...` : microbenchmark BridgeStan cpu-1 vs cpu-N batching + parity check
//! - `apin-broker --eval-worker ...` : internal pinned BridgeStan process-pool worker

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use apin_broker::protocol::{bytes_from_f64_slice, f64_slice_from_bytes};
use apin_broker::server::{run_worker_process, RunConfig};
use apin_broker::target::{
    build_synthetic, run_eval_worker_main, AffineWrappedTarget, BridgeStanTarget, OracleTarget,
    SYNTHETIC_NAMES,
};

fn usage() -> ! {
    eprintln!(
        "Usage:\n\
         apin-broker run TARGET [--max-draws N] [--max-evals N] [--max-seconds F] [--seed N]\n\
             [--n-chains C] [--protocol-v2] [--worker-cpu ID] [--broker-cpu ID]\n\
             [--require-confinement 0|1] [--cwd DIR] [--out-dir DIR] -- <worker-cmd> [args...]\n\
         apin-broker eval TARGET --points FILE   (FILE: little-endian f64 rows; prints {{lp, grad}} JSON)\n\
           TARGET = (--so PATH [--data PATH] | --synthetic NAME [--target-json PATH])\n\
                    [--affine-json PATH] [--workers N]\n\
           NAME   = gaussian:DIM | {names}\n\
         apin-broker bench --so PATH [--data PATH] [--workers N] [--batch-size B] [--iters K] [--check-parity]\n\
         apin-broker --eval-worker --fd N --so PATH [--data PATH]",
        names = SYNTHETIC_NAMES.join(" | ")
    );
    std::process::exit(2);
}

fn next_arg(args: &[String], idx: &mut usize, flag: &str) -> String {
    *idx += 1;
    if *idx >= args.len() {
        eprintln!("missing value for {flag}");
        usage();
    }
    args[*idx].clone()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        usage();
    }

    if args[1] == "--eval-worker" {
        let mut fd: Option<i32> = None;
        let mut so: Option<PathBuf> = None;
        let mut data: Option<PathBuf> = None;
        let mut i = 2;
        while i < args.len() {
            match args[i].as_str() {
                "--fd" => fd = Some(next_arg(&args, &mut i, "--fd").parse().expect("invalid --fd")),
                "--so" => so = Some(PathBuf::from(next_arg(&args, &mut i, "--so"))),
                "--data" => data = Some(PathBuf::from(next_arg(&args, &mut i, "--data"))),
                other => {
                    eprintln!("unknown eval-worker flag: {other}");
                    std::process::exit(2);
                }
            }
            i += 1;
        }
        if let Err(e) = run_eval_worker_main(fd.expect("--fd required"), so.as_deref().expect("--so required"), data.as_deref()) {
            eprintln!("eval-worker error: {e}");
            std::process::exit(1);
        }
        return;
    }

    match args[1].as_str() {
        "run" => cmd_run(&args[2..]),
        "eval" => cmd_eval(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        _ => usage(),
    }
}

/// Oracle target selection shared by `run` and `eval`. The affine and target JSON files are read
/// here, in the trusted parent, before any worker is spawned; the worker never sees them.
#[derive(Default)]
struct TargetArgs {
    so: Option<PathBuf>,
    data: Option<PathBuf>,
    synthetic: Option<String>,
    target_json: Option<PathBuf>,
    affine_json: Option<PathBuf>,
    workers: usize,
}

impl TargetArgs {
    /// Consume `args[*i]` (and its value) if it is a target flag.
    fn parse_flag(&mut self, args: &[String], i: &mut usize) -> bool {
        match args[*i].as_str() {
            "--so" => self.so = Some(PathBuf::from(next_arg(args, i, "--so"))),
            "--data" => self.data = Some(PathBuf::from(next_arg(args, i, "--data"))),
            "--synthetic" => self.synthetic = Some(next_arg(args, i, "--synthetic")),
            "--target-json" => self.target_json = Some(PathBuf::from(next_arg(args, i, "--target-json"))),
            "--affine-json" => self.affine_json = Some(PathBuf::from(next_arg(args, i, "--affine-json"))),
            "--workers" => self.workers = next_arg(args, i, "--workers").parse().expect("invalid --workers"),
            _ => return false,
        }
        true
    }

    fn load(&self, seed: u64) -> Result<Box<dyn OracleTarget>, String> {
        let workers = self.workers.max(1);
        let base: Box<dyn OracleTarget> = match (&self.so, &self.synthetic) {
            (Some(so), None) => Box::new(
                BridgeStanTarget::load(so, self.data.as_deref(), workers, (seed & 0xFFFF_FFFF) as u32)
                    .map_err(|e| format!("BridgeStan load failed: {e}"))?,
            ),
            (None, Some(spec)) => build_synthetic(spec, workers, self.target_json.as_deref())?,
            _ => return Err("pass exactly one of --so or --synthetic".to_string()),
        };
        match &self.affine_json {
            Some(path) => Ok(Box::new(AffineWrappedTarget::from_json(base, path)?)),
            None => Ok(base),
        }
    }
}

fn load_target_or_exit(t: &TargetArgs, seed: u64) -> Box<dyn OracleTarget> {
    t.load(seed).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    })
}

fn cmd_run(args: &[String]) {
    let mut tgt = TargetArgs { workers: 1, ..Default::default() };
    let mut max_draws: usize = 2000;
    let mut max_evals: u64 = 100_000;
    let mut max_seconds: f64 = 30.0;
    let mut seed: u64 = 42;
    let mut require_confinement = true;
    let mut n_chains: u32 = 1;
    let mut use_v2_cmd = false;
    let mut worker_cpu: Option<usize> = None;
    let mut broker_cpu: Option<usize> = None;
    let mut cwd: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut worker_cmd: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        if args[i] == "--" {
            worker_cmd = args[i + 1..].to_vec();
            break;
        }
        if tgt.parse_flag(args, &mut i) {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--max-draws" => max_draws = next_arg(args, &mut i, "--max-draws").parse().expect("invalid --max-draws"),
            "--max-evals" => max_evals = next_arg(args, &mut i, "--max-evals").parse().expect("invalid --max-evals"),
            "--max-seconds" => max_seconds = next_arg(args, &mut i, "--max-seconds").parse().expect("invalid --max-seconds"),
            "--seed" => seed = next_arg(args, &mut i, "--seed").parse().expect("invalid --seed"),
            "--n-chains" => {
                n_chains = next_arg(args, &mut i, "--n-chains").parse().expect("invalid --n-chains");
                if n_chains == 0 {
                    eprintln!("--n-chains must be >= 1");
                    std::process::exit(2);
                }
            }
            "--protocol-v2" => use_v2_cmd = true,
            "--worker-cpu" => {
                worker_cpu = Some(next_arg(args, &mut i, "--worker-cpu").parse().expect("invalid --worker-cpu"));
            }
            "--broker-cpu" => {
                broker_cpu = Some(next_arg(args, &mut i, "--broker-cpu").parse().expect("invalid --broker-cpu"));
            }
            "--require-confinement" => {
                let v = next_arg(args, &mut i, "--require-confinement");
                require_confinement = v != "0" && v.to_lowercase() != "false";
            }
            "--cwd" => cwd = Some(PathBuf::from(next_arg(args, &mut i, "--cwd"))),
            "--out-dir" => out_dir = Some(PathBuf::from(next_arg(args, &mut i, "--out-dir"))),
            other => {
                eprintln!("unknown flag: {other}");
                usage();
            }
        }
        i += 1;
    }

    if worker_cmd.is_empty() {
        eprintln!("missing worker command after `--`");
        usage();
    }
    let target = load_target_or_exit(&tgt, seed);

    let cfg = RunConfig {
        max_draws,
        max_evaluations: max_evals,
        max_seconds,
        seed,
        require_confinement,
        n_chains,
        use_v2_cmd,
        worker_cpu,
        broker_cpu,
    };

    let res = match run_worker_process(
        target.as_ref(),
        &worker_cmd[0],
        &worker_cmd[1..],
        cwd.as_deref(),
        &cfg,
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("broker error: {e}");
            std::process::exit(1);
        }
    };

    if let Some(dir) = out_dir {
        fs::create_dir_all(&dir).expect("create --out-dir");
        if let Some(ref draws) = res.draws {
            fs::write(dir.join("draws.bin"), bytes_from_f64_slice(draws)).expect("write draws.bin");
        }
        if let Some(ref lw) = res.log_weights {
            fs::write(dir.join("log_weights.bin"), bytes_from_f64_slice(lw)).expect("write log_weights.bin");
        }
        let summary_json = serde_json::to_string_pretty(&res.summary).unwrap();
        fs::write(dir.join("result.json"), &summary_json).expect("write result.json");
        println!("{summary_json}");
    } else {
        println!("{}", serde_json::to_string_pretty(&res.summary).unwrap());
    }
}

/// Evaluate log density + gradient at the rows of a raw f64 file (parity checks against Python).
fn cmd_eval(args: &[String]) {
    let mut tgt = TargetArgs { workers: 1, ..Default::default() };
    let mut points: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        if !tgt.parse_flag(args, &mut i) {
            match args[i].as_str() {
                "--points" => points = Some(PathBuf::from(next_arg(args, &mut i, "--points"))),
                other => {
                    eprintln!("unknown eval flag: {other}");
                    usage();
                }
            }
        }
        i += 1;
    }
    let target = load_target_or_exit(&tgt, 42);
    let raw = fs::read(points.expect("--points required")).expect("read --points");
    let d = target.dim();
    if raw.len() % (8 * d) != 0 {
        eprintln!("--points holds {} bytes, not a multiple of {d} f64 rows", raw.len());
        std::process::exit(2);
    }
    let thetas = f64_slice_from_bytes(&raw);
    let n_rows = thetas.len() / d;
    let (lp, grad) = target.log_density_gradient_batch(&thetas, n_rows).unwrap_or_else(|e| {
        eprintln!("eval error: {e}");
        std::process::exit(1);
    });
    println!("{}", serde_json::json!({ "dim": d, "lp": lp, "grad": grad }));
}

fn cmd_bench(args: &[String]) {
    let mut so: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut workers: usize = 8;
    let mut batch_size: usize = 256;
    let mut iters: usize = 50;
    let mut check_parity = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--so" => so = Some(PathBuf::from(next_arg(args, &mut i, "--so"))),
            "--data" => data = Some(PathBuf::from(next_arg(args, &mut i, "--data"))),
            "--workers" => workers = next_arg(args, &mut i, "--workers").parse().expect("invalid --workers"),
            "--batch-size" => batch_size = next_arg(args, &mut i, "--batch-size").parse().expect("invalid --batch-size"),
            "--iters" => iters = next_arg(args, &mut i, "--iters").parse().expect("invalid --iters"),
            "--check-parity" => check_parity = true,
            other => {
                eprintln!("unknown bench flag: {other}");
                usage();
            }
        }
        i += 1;
    }

    let so_path = so.expect("--so required");
    let target_serial = BridgeStanTarget::load(&so_path, data.as_deref(), 1, 42).expect("load serial BridgeStan");
    let target_par = BridgeStanTarget::load(&so_path, data.as_deref(), workers, 42).expect("load parallel BridgeStan");
    let d = target_serial.dim();

    let thetas: Vec<f64> = (0..batch_size * d)
        .map(|k| ((k as f64) * 0.173).sin() * 0.5)
        .collect();

    // Warmup + bit-exact parity check
    let (lp_s, g_s) = target_serial.log_density_gradient_batch(&thetas, batch_size).expect("serial eval");
    let (lp_p, g_p) = target_par.log_density_gradient_batch(&thetas, batch_size).expect("parallel eval");

    let mut max_lp_diff = 0.0f64;
    for (a, b) in lp_s.iter().zip(lp_p.iter()) {
        max_lp_diff = max_lp_diff.max((a - b).abs());
    }
    let mut max_g_diff = 0.0f64;
    for (a, b) in g_s.iter().zip(g_p.iter()) {
        max_g_diff = max_g_diff.max((a - b).abs());
    }
    let bit_exact = lp_s == lp_p && g_s == g_p;
    if check_parity && !bit_exact {
        eprintln!(
            "PARITY FAILURE: serial vs cpu-{workers} mismatch (max_lp_diff={max_lp_diff:e}, max_g_diff={max_g_diff:e})"
        );
        std::process::exit(1);
    }

    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = target_serial.log_density_gradient_batch(&thetas, batch_size).unwrap();
    }
    let serial_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = target_par.log_density_gradient_batch(&thetas, batch_size).unwrap();
    }
    let par_s = t1.elapsed().as_secs_f64();

    let total_evals = (iters * batch_size) as f64;
    let out = serde_json::json!({
        "so": Path::new(&so_path).display().to_string(),
        "dim": d,
        "workers": workers,
        "batch_size": batch_size,
        "iters": iters,
        "stan_threads": target_par.stan_threads(),
        "parallel_mode": target_par.parallel_mode(),
        "bit_exact": bit_exact,
        "max_lp_diff": max_lp_diff,
        "max_grad_diff": max_g_diff,
        "serial_us_per_eval": (serial_s / total_evals) * 1e6,
        "parallel_us_per_eval": (par_s / total_evals) * 1e6,
        "speedup": serial_s / par_s.max(1e-12),
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
