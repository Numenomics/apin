//! `apin-broker` library: framed AF_UNIX oracle protocol, BridgeStan C ABI + parallel batching,
//! and multi-language worker server.

pub mod frontier;
pub mod protocol;
pub mod server;
pub mod target;

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixStream;
    use std::thread;

    use crate::protocol::*;
    use crate::server::{serve_connection, RunConfig};
    use crate::target::{OracleTarget, SyntheticBimodal2DTarget, SyntheticGaussianTarget};

    #[test]
    fn synthetic_gaussian_serial_vs_parallel_bit_exact() {
        let serial = SyntheticGaussianTarget::new(10, 1);
        let parallel = SyntheticGaussianTarget::new(10, 4);
        let n_rows = 256;
        let thetas: Vec<f64> = (0..n_rows * 10).map(|i| ((i as f64) * 0.13).sin()).collect();

        let (lp_s, g_s) = serial.log_density_gradient_batch(&thetas, n_rows).unwrap();
        let (lp_p, g_p) = parallel.log_density_gradient_batch(&thetas, n_rows).unwrap();
        assert_eq!(lp_s, lp_p);
        assert_eq!(g_s, g_p);
    }

    #[test]
    fn synthetic_bimodal_serial_vs_parallel_bit_exact() {
        let serial = SyntheticBimodal2DTarget::new(1);
        let parallel = SyntheticBimodal2DTarget::new(4);
        let n_rows = 128;
        let thetas: Vec<f64> = (0..n_rows * 2).map(|i| ((i as f64) * 0.37).cos() * 4.5).collect();

        let (lp_s, g_s) = serial.log_density_gradient_batch(&thetas, n_rows).unwrap();
        let (lp_p, g_p) = parallel.log_density_gradient_batch(&thetas, n_rows).unwrap();
        assert_eq!(lp_s, lp_p);
        assert_eq!(g_s, g_p);
    }

    #[test]
    fn protocol_enforces_capabilities_and_sticky_budget() {
        let (mut parent, mut child) = UnixStream::pair().unwrap();
        let target = SyntheticGaussianTarget::new(3, 2);
        let cfg = RunConfig {
            max_draws: 16,
            max_evaluations: 3,
            max_seconds: 5.0,
            seed: 42,
            require_confinement: false,
        };

        let handle = thread::spawn(move || {
            // Declare density-only (empty requires)
            send_frame(&mut child, TAG_HANDSHAKE_READY, br#"{"requires":[]}"#, None).unwrap();
            let (tag, payload) = recv_frame(&mut child, None).unwrap();
            assert_eq!(tag, TAG_CMD_APPROXIMATE);
            assert_eq!(payload.len(), 32);

            // Attempt grad -> must fail with TAG_ERR_CAP
            let pt = bytes_from_f64_slice(&[0.1, 0.2, 0.3]);
            send_frame(&mut child, TAG_OP_GRAD, &pt, None).unwrap();
            let (t1, _) = recv_frame(&mut child, None).unwrap();
            assert_eq!(t1, TAG_ERR_CAP);

            // Attempt hess -> must fail with TAG_ERR_CAP
            send_frame(&mut child, TAG_OP_HESS, &pt, None).unwrap();
            let (t2, _) = recv_frame(&mut child, None).unwrap();
            assert_eq!(t2, TAG_ERR_CAP);

            // 2 density evals succeed
            for _ in 0..2 {
                send_frame(&mut child, TAG_OP_DENSITY, &pt, None).unwrap();
                let (td, pd) = recv_frame(&mut child, None).unwrap();
                assert_eq!(td, TAG_VAL_DENSITY);
                assert_eq!(pd.len(), 8);
            }

            // Batch of 2 density evals exceeds max_evaluations=3 -> TAG_ERR_BUDGET (sticky!)
            let batch = bytes_from_f64_slice(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
            send_frame(&mut child, TAG_OP_DENSITY_BATCH, &batch, None).unwrap();
            let (tb, _) = recv_frame(&mut child, None).unwrap();
            assert_eq!(tb, TAG_ERR_BUDGET);

            // Even if worker still sends draws after budget exceeded, parent must reject (sticky!)
            let mut resp = Vec::new();
            resp.extend_from_slice(&2u32.to_le_bytes());
            resp.extend_from_slice(&3u32.to_le_bytes());
            resp.extend_from_slice(&0u32.to_le_bytes());
            resp.extend_from_slice(&bytes_from_f64_slice(&[0.0; 6]));
            send_frame(&mut child, TAG_RESP_APPROX_BIN, &resp, None).unwrap();
        });

        let res = serve_connection(&mut parent, &target, &cfg);
        handle.join().unwrap();
        assert_ne!(res.summary.status, "ok");
        assert!(res.summary.budget_exceeded);
        assert_eq!(res.summary.n_density, 2);
    }

    #[test]
    fn protocol_rejects_oracle_before_handshake() {
        let (mut parent, mut child) = UnixStream::pair().unwrap();
        let target = SyntheticGaussianTarget::new(2, 1);
        let cfg = RunConfig {
            max_draws: 10,
            max_evaluations: 100,
            max_seconds: 5.0,
            seed: 1,
            require_confinement: false,
        };

        let handle = thread::spawn(move || {
            let pt = bytes_from_f64_slice(&[0.0, 0.0]);
            let _ = send_frame(&mut child, TAG_OP_DENSITY, &pt, None);
        });

        let res = serve_connection(&mut parent, &target, &cfg);
        handle.join().unwrap();
        assert_eq!(res.summary.status, "invalid");
        assert!(res.summary.error.unwrap().contains("handshake"));
    }

    #[test]
    fn protocol_end_to_end_batched_grad_and_draws() {
        let (mut parent, mut child) = UnixStream::pair().unwrap();
        let target = SyntheticBimodal2DTarget::new(4);
        let cfg = RunConfig {
            max_draws: 64,
            max_evaluations: 1000,
            max_seconds: 5.0,
            seed: 7,
            require_confinement: true,
        };

        let handle = thread::spawn(move || {
            send_frame(&mut child, TAG_WORKER_CONFINED, br#"{"active":true,"pid_namespace":true}"#, None).unwrap();
            send_frame(&mut child, TAG_HANDSHAKE_READY, br#"{"requires":["grad"]}"#, None).unwrap();
            let (tag, _) = recv_frame(&mut child, None).unwrap();
            assert_eq!(tag, TAG_CMD_APPROXIMATE);

            let batch = bytes_from_f64_slice(&[-4.0, -4.0, 4.0, 4.0, 0.0, 0.0]);
            send_frame(&mut child, TAG_OP_GRAD_BATCH, &batch, None).unwrap();
            let (rt, rp) = recv_frame(&mut child, None).unwrap();
            assert_eq!(rt, TAG_VAL_GRAD_BATCH);
            // 3 lps + 3*2 grads = 9 f64s = 72 bytes
            assert_eq!(rp.len(), 72);
            let vals = f64_slice_from_bytes(&rp);
            // At symmetric modes (-4,-4) and (4,4), log_density is identical!
            assert!((vals[0] - vals[1]).abs() < 1e-12);

            let mut resp = Vec::new();
            resp.extend_from_slice(&4u32.to_le_bytes());
            resp.extend_from_slice(&2u32.to_le_bytes());
            resp.extend_from_slice(&0u32.to_le_bytes());
            resp.extend_from_slice(&bytes_from_f64_slice(&[-4.0, -4.0, 4.0, 4.0, -3.9, -4.1, 4.1, 3.9]));
            send_frame(&mut child, TAG_RESP_APPROX_BIN, &resp, None).unwrap();
        });

        let res = serve_connection(&mut parent, &target, &cfg);
        handle.join().unwrap();
        assert_eq!(res.summary.status, "ok");
        assert_eq!(res.summary.n_draws, 4);
        assert_eq!(res.summary.n_grad, 3);
        assert_eq!(res.summary.batch_calls, 1);
        assert_eq!(res.draws.unwrap().len(), 8);
    }
}
