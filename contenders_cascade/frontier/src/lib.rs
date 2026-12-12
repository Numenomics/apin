//! Single-core Cascade worker for local APIN Frontier trials on Unix.
use std::io;
use std::os::fd::FromRawFd;
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use apin_broker::protocol::*;
use numenomics_vnext::target::Target;
use numenomics_vnext::types::ModelInput;
use numenomics_vnext::{HardwareProfile, UserContract, infer};

struct Oracle {
    scalar_gradients: bool,
    dim: usize,
    socket: Mutex<UnixStream>,
}

impl Oracle {
    fn query(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        // Invalid proposals have zero density. A broker failure, including budget
        // exhaustion, must fail the run rather than change the sampled density.
        if !x.iter().all(|v| v.is_finite()) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let (op, expected) = if grad.is_empty() {
            (TAG_OP_DENSITY, TAG_VAL_DENSITY)
        } else {
            (TAG_OP_GRAD, TAG_VAL_GRAD)
        };
        let values = self.exchange(op, expected, x, 1 + grad.len());
        grad.copy_from_slice(&values[1..]);
        values[0]
    }

    fn exchange(&self, op: u8, expected: u8, x: &[f64], size: usize) -> Vec<f64> {
        let mut socket = self.socket.lock().unwrap();
        send_frame(&mut socket, op, &bytes_from_f64_slice(x), None).expect("send query");
        let (tag, payload) = recv_frame(&mut socket, None).expect("read reply");
        if tag != expected || payload.len() != 8 * size {
            let reason = if tag == TAG_ERR_BUDGET {
                "oracle budget exhausted"
            } else {
                "invalid oracle response"
            };
            // Target has no fallible return. Abort this single-use worker immediately.
            let _ = send_frame(&mut socket, TAG_RESP_ERR, reason.as_bytes(), None);
            std::process::exit(1);
        }
        f64_slice_from_bytes(&payload)
    }
}

impl Target for Oracle {
    fn dim(&self) -> usize {
        self.dim
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        self.query(x, &mut [])
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.query(x, grad)
    }
}

fn encode(draws: &[Vec<f64>], dim: usize, limit: usize) -> Result<Vec<u8>, &'static str> {
    let n = draws.len().min(limit);
    if n == 0
        || draws
            .iter()
            .any(|r| r.len() != dim || !r.iter().all(|x| x.is_finite()))
    {
        return Err("invalid Cascade draws");
    }
    let mut payload = Vec::with_capacity(12 + n * dim * 8);
    for value in [n as u32, dim as u32, 0] {
        payload.extend(value.to_le_bytes());
    }
    // Evenly spaced rows across the entire output, including both endpoints.
    for i in 0..n {
        let row = i * (draws.len() - 1) / (n - 1).max(1);
        payload.extend(bytes_from_f64_slice(&draws[row]));
    }
    Ok(payload)
}

impl cascade_next::Density for Oracle {
    fn evaluate(&self, x: &[f64], grad: Option<&mut [f64]>) -> f64 {
        self.query(x, grad.unwrap_or(&mut []))
    }

    fn gradients(&self, rows: &[Vec<f64>]) -> Vec<(f64, Vec<f64>)> {
        if rows.is_empty() || self.scalar_gradients {
            return rows
                .iter()
                .map(|x| {
                    let mut grad = vec![0.; self.dim];
                    (self.query(x, &mut grad), grad)
                })
                .collect();
        }
        let n = rows.len();
        let reply = self.exchange(
            TAG_OP_GRAD_BATCH,
            TAG_VAL_GRAD_BATCH,
            &rows.concat(),
            n * (1 + self.dim),
        );
        let (values, gradients) = reply.split_at(n);
        values
            .iter()
            .copied()
            .zip(gradients.chunks_exact(self.dim).map(<[f64]>::to_vec))
            .collect()
    }

    fn log_densities(&self, rows: &[Vec<f64>]) -> Vec<f64> {
        if rows.is_empty() || std::env::var_os("CASCADE_SCALAR").is_some() {
            return rows.iter().map(|x| self.query(x, &mut [])).collect();
        }
        let x = rows.concat();
        self.exchange(TAG_OP_DENSITY_BATCH, TAG_VAL_DENSITY_BATCH, &x, rows.len())
    }
}

pub enum Arm {
    V03,
    Refresh,
    Transport,
    Grid,
    Mixture,
    Guarded,
    Ensemble,
    Uncoupled,
    Ranked,
    LocalTails,
    Search(cascade_next::Search),
    Scatter(cascade_next::Scatter),
    Hmc(cascade_next::Adaptation),
    Shell(cascade_next::ShellFit),
    Slices(cascade_next::SliceSearch),
    Next(cascade_next::Coordinates),
}

pub fn run(arm: Arm) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let fd = args.next().ok_or("missing socket")?.parse()?;
    let dim = args.next().ok_or("missing dimension")?.parse()?;
    if fd < 3 || dim == 0 {
        return Err("invalid broker arguments".into());
    }
    // SAFETY: apin-broker passes a dedicated inherited Unix socket to this process.
    // This is the only owner of the file descriptor.
    let mut socket = unsafe { UnixStream::from_raw_fd(fd) };
    if std::env::var("APIN_PRECONFINED").as_deref() != Ok("1") {
        send_frame(
            &mut socket,
            TAG_WORKER_CONFINED,
            br#"{"active":false,"native":true}"#,
            None,
        )?;
    }
    send_frame(
        &mut socket,
        TAG_HANDSHAKE_READY,
        br#"{"requires":["grad"]}"#,
        None,
    )?;
    let (tag, cmd) = recv_frame(&mut socket, None)?;
    if tag != TAG_CMD_APPROXIMATE || cmd.len() != 32 {
        return Err(io::Error::other("expected approximation command").into());
    }
    let field = |i| u64::from_le_bytes(cmd[i..i + 8].try_into().unwrap());
    let limit = usize::try_from(field(0))?;
    let contract = UserContract {
        budget_evals: usize::try_from(field(8))?,
        seed: field(24),
        ..UserContract::default()
    };
    let target = Arc::new(Oracle {
        scalar_gradients: args.next().as_deref() == Some("--scalar-gradients"),
        dim,
        socket: Mutex::new(socket),
    });
    let result = match arm {
        Arm::Shell(method) => cascade_next::sample_shell(
            target.as_ref(),
            dim,
            limit,
            contract.budget_evals,
            contract.seed,
            method,
        )
        .map_err(|_| "shell trajectory failed")
        .and_then(|draws| encode(&draws, dim, limit)),
        Arm::Slices(method) => cascade_next::sample_slices(
            target.as_ref(),
            dim,
            limit,
            contract.budget_evals,
            contract.seed,
            method,
        )
        .map_err(|_| "slice trajectory failed")
        .and_then(|chain| encode(&chain.draws, dim, limit)),
        Arm::Hmc(method) => cascade_next::sample_hmc(
            target.as_ref(),
            dim,
            limit,
            contract.budget_evals,
            contract.seed,
            method,
        )
        .map_err(|_| "HMC trajectory failed")
        .and_then(|chain| encode(&chain.draws, dim, limit)),
        Arm::Scatter(method) => cascade_next::sample_scatter(
            target.as_ref(),
            dim,
            limit,
            contract.budget_evals,
            contract.seed,
            method,
        )
        .map_err(|_| "transport trajectory failed")
        .and_then(|chain| encode(&chain.draws, dim, limit)),
        Arm::Search(direction) => cascade_next::sample_search(
            target.as_ref(),
            dim,
            limit,
            contract.budget_evals,
            contract.seed,
            direction,
        )
        .map_err(|_| "transport trajectory failed")
        .and_then(|chain| encode(&chain.draws, dim, limit)),
        Arm::LocalTails
        | Arm::Ranked
        | Arm::Uncoupled
        | Arm::Ensemble
        | Arm::Guarded
        | Arm::Mixture
        | Arm::Grid
        | Arm::Transport => {
            use cascade_next::{sample_grid, sample_guarded, sample_mixture, sample_transport};
            let sampler: fn(
                &Oracle,
                usize,
                usize,
                usize,
                u64,
            )
                -> Result<cascade_next::TransportRun, cascade_next::Failure> = match arm {
                Arm::LocalTails => cascade_next::sample_local_tails,
                Arm::Ranked => cascade_next::sample_ranked,
                Arm::Uncoupled => cascade_next::sample_uncoupled,
                Arm::Ensemble => cascade_next::sample_ensemble,
                Arm::Guarded => sample_guarded,
                Arm::Mixture => sample_mixture,
                Arm::Grid => sample_grid,
                _ => sample_transport,
            };
            sampler(
                target.as_ref(),
                dim,
                limit,
                contract.budget_evals,
                contract.seed,
            )
            .map_err(|_| "transport trajectory failed")
            .and_then(|chain| encode(&chain.draws, dim, limit))
        }
        Arm::Refresh => match cascade_next::sample_refresh(
            target.as_ref(),
            dim,
            limit,
            contract.budget_evals,
            contract.seed,
        ) {
            Ok(chain) => encode(&chain.draws, dim, limit),
            Err(_) => Err("refresh trajectory failed"),
        },
        Arm::Next(mode) => match cascade_next::sample(
            target.as_ref(),
            dim,
            limit,
            contract.budget_evals,
            contract.seed,
            mode,
        ) {
            Ok(chain) => encode(&chain.draws, dim, limit),
            Err(_) => Err("vNext trajectory failed"),
        },
        Arm::V03 => {
            let model = ModelInput::Opaque(target.clone());
            let hw = HardwareProfile::multicore(1e-5, 1, 16, 1 << 16);
            let outcome = infer(&model, &hw, &contract);
            match outcome {
                Ok(out) if out.is_completed() => encode(&out.result().draws, dim, limit),
                Ok(_) => Err("incomplete Cascade inference"),
                Err(_) => Err("Cascade inference error"),
            }
        }
    };
    let mut socket = target.socket.lock().unwrap();
    match result {
        Ok(payload) => {
            send_frame(&mut socket, TAG_RESP_APPROX_BIN, &payload, None)?;
            let _ = recv_frame(&mut socket, None);
        }
        Err(msg) => send_frame(&mut socket, TAG_RESP_ERR, msg.as_bytes(), None)?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn result_round_trip() {
        let draws = vec![vec![1., 2.], vec![3., 4.], vec![5., 6.]];
        let (n, rows, weights) =
            decode_approx_result(&encode(&draws, 2, 2).unwrap(), 2, 2).unwrap();
        assert_eq!((n, rows, weights), (2, vec![1., 2., 5., 6.], None));
        assert!(encode(&[], 2, 1).is_err());
        assert!(encode(&[vec![f64::NAN]], 1, 1).is_err());
    }

    #[test]
    fn batch_protocol_separates_values_from_gradients() {
        let (socket, mut peer) = UnixStream::pair().unwrap();
        let oracle = Oracle {
            scalar_gradients: false,
            dim: 2,
            socket: Mutex::new(socket),
        };
        let server = std::thread::spawn(move || {
            let (tag, payload) = recv_frame(&mut peer, None).unwrap();
            assert_eq!(tag, TAG_OP_GRAD_BATCH);
            assert_eq!(f64_slice_from_bytes(&payload), [1., 2., 3., 4.]);
            let vals = bytes_from_f64_slice(&[-2.5, -12.5, -1., -2., -3., -4.]);
            send_frame(&mut peer, TAG_VAL_GRAD_BATCH, &vals, None).unwrap();
        });
        let result = cascade_next::Density::gradients(&oracle, &[vec![1., 2.], vec![3., 4.]]);
        assert_eq!(
            result,
            vec![(-2.5, vec![-1., -2.]), (-12.5, vec![-3., -4.])]
        );
        server.join().unwrap();
    }

    #[test]
    fn requests_density_and_gradient_in_broker_coordinates() {
        let (socket, mut peer) = UnixStream::pair().unwrap();
        let oracle = Oracle {
            scalar_gradients: false,
            dim: 2,
            socket: Mutex::new(socket),
        };
        let server = std::thread::spawn(move || {
            for (op, reply, vals) in [
                (TAG_OP_DENSITY, TAG_VAL_DENSITY, vec![-2.5]),
                (TAG_OP_GRAD, TAG_VAL_GRAD, vec![-2.5, -1., -2.]),
            ] {
                let (tag, payload) = recv_frame(&mut peer, None).unwrap();
                assert_eq!(tag, op);
                assert_eq!(f64_slice_from_bytes(&payload), [1., 2.]);
                send_frame(&mut peer, reply, &bytes_from_f64_slice(&vals), None).unwrap();
            }
        });
        let mut g = [0.; 2];
        assert_eq!(oracle.log_density(&[1., 2.]), -2.5);
        assert_eq!(oracle.log_density_grad(&[1., 2.], &mut g), -2.5);
        assert_eq!(g, [-1., -2.]);
        server.join().unwrap();
    }
}
