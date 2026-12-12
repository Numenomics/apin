//! Offline replay only. Read the pilot matrix, emit proposal moments and
//! per-row proposal coordinates, scores and log uniforms. No target access.
use cascade_next::{ShellFit, shell_plan};
use std::io::{self, Read, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let arm = match args.next().as_deref() {
        Some("affine") => ShellFit::Affine,
        Some("shell") => ShellFit::Conditional,
        Some("cloud") => ShellFit::Cloud,
        _ => return Err("unknown fit".into()),
    };
    let seed = args.next().ok_or("seed")?.parse()?;
    let dim: usize = args.next().ok_or("dimension")?.parse()?;
    if !(1..=128).contains(&dim) {
        return Err("invalid dimension".into());
    }
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input)?;
    if !input.len().is_multiple_of(8 * dim) {
        return Err("partial row".into());
    }
    let pilot: Vec<Vec<f64>> = input
        .chunks_exact(8 * dim)
        .map(|row| {
            row.chunks_exact(8)
                .map(|v| f64::from_le_bytes(v.try_into().expect("chunk")))
                .collect()
        })
        .collect();
    let plan = shell_plan(&pilot, seed, arm).map_err(|_| "invalid pilot")?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for x in [plan.slope, plan.curvature]
        .iter()
        .chain(&plan.mean)
        .chain(&plan.covariance)
    {
        out.write_all(&x.to_le_bytes())?;
    }
    for (i, row) in plan.proposals.iter().enumerate() {
        for x in row.iter().chain([&plan.scores[i], &plan.log_uniforms[i]]) {
            out.write_all(&x.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}
