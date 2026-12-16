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
    fn uncapped_protocol_still_meters_batches_and_wall_time() {
        let (mut parent, mut child) = UnixStream::pair().unwrap();
        let target = SyntheticGaussianTarget::new(2, 1);
        let cfg = RunConfig {
            max_evaluations: 0,
            max_seconds: 0.0,
            require_confinement: false,
            ..Default::default()
        };
        let handle = thread::spawn(move || {
            send_frame(&mut child, TAG_HANDSHAKE_READY, br#"{"requires":[]}"#, None).unwrap();
            let (tag, payload) = recv_frame(&mut child, None).unwrap();
            assert_eq!(tag, TAG_CMD_APPROXIMATE);
            assert_eq!(&payload[8..24], &[0; 16]);
            let points = bytes_from_f64_slice(&[0.0; 8]);
            for _ in 0..10 {
                send_frame(&mut child, TAG_OP_DENSITY_BATCH, &points, None).unwrap();
                assert_eq!(recv_frame(&mut child, None).unwrap().0, TAG_VAL_DENSITY_BATCH);
            }
            let mut resp = Vec::new();
            for n in [4u32, 2, 0] {
                resp.extend_from_slice(&n.to_le_bytes());
            }
            resp.extend_from_slice(&points);
            send_frame(&mut child, TAG_RESP_APPROX_BIN, &resp, None).unwrap();
        });
        let result = serve_connection(&mut parent, &target, &cfg).summary;
        handle.join().unwrap();
        assert_eq!(result.status, "ok");
        assert!(!result.budget_exceeded);
        assert_eq!((result.n_density, result.batch_calls), (40, 10));
        assert!(result.wall_seconds > 0.0);
    }

    #[test]
    fn positive_deadline_still_limits_handshake() {
        let (mut parent, _child) = UnixStream::pair().unwrap();
        let target = SyntheticGaussianTarget::new(2, 1);
        let cfg = RunConfig { max_seconds: 0.01, max_evaluations: 0, ..Default::default() };
        assert_eq!(serve_connection(&mut parent, &target, &cfg).summary.status, "timeout");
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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

    #[test]
    fn protocol_v2_cmd_and_multichain_roundtrip() {
        let encoded = encode_approx_cmd_v2(500, 10_000, 12.5, 99, 4, 3);
        assert_eq!(encoded.len(), 40);
        let decoded = decode_approx_cmd_v2(&encoded).unwrap();
        assert_eq!(
            decoded,
            ApproxCmdV2 {
                max_draws: 500,
                max_evaluations: 10_000,
                max_seconds: 12.5,
                seed: 99,
                n_chains: 4,
                flags: 3,
            }
        );
        assert!(decode_approx_cmd_v2(&encoded[..39]).is_err());

        // 3 chains x 4 draws x 2 dims = 24 floats
        let draws: Vec<f64> = (0..24).map(|i| i as f64 * 0.25).collect();
        let lw: Vec<f64> = (0..12).map(|i| -(i as f64) * 0.1).collect();
        let diag = r#"{"rhat_max":1.003,"ess_min":420.0}"#;
        let payload = encode_approx_v2_result(3, 4, 2, &draws, Some(&lw), Some(diag)).unwrap();
        let res = decode_approx_v2_result(&payload, 2, 16).unwrap();
        assert!(!res.abstained);
        assert_eq!(res.n_chains, 3);
        assert_eq!(res.draws_per_chain, 4);
        assert_eq!(res.dim, 2);
        assert_eq!(res.draws, draws);
        assert_eq!(res.log_weights.as_deref(), Some(lw.as_slice()));
        assert_eq!(res.diagnostics_json.as_deref(), Some(diag));
        assert_eq!(res.abstain_reason, None);
    }

    #[test]
    fn protocol_v2_abstain_roundtrip_and_validation() {
        let diag = r#"{"divergences":64,"rhat_max":1.42}"#;
        let payload = encode_approx_v2_abstain("funnel geometry failed R-hat", Some(diag)).unwrap();
        let res = decode_approx_v2_result(&payload, 5, 1000).unwrap();
        assert!(res.abstained);
        assert_eq!(res.n_chains, 0);
        assert_eq!(res.draws_per_chain, 0);
        assert_eq!(res.abstain_reason.as_deref(), Some("funnel geometry failed R-hat"));
        assert_eq!(res.diagnostics_json.as_deref(), Some(diag));
        assert!(res.draws.is_empty());
        assert_eq!(res.log_weights, None);

        let payload_no_diag = encode_approx_v2_abstain("budget too small", None).unwrap();
        let res2 = decode_approx_v2_result(&payload_no_diag, 2, 100).unwrap();
        assert!(res2.abstained);
        assert_eq!(res2.abstain_reason.as_deref(), Some("budget too small"));
        assert_eq!(res2.diagnostics_json, None);

        // Reject abstain with non-zero n_chains
        let mut bad = payload_no_diag.clone();
        bad[0..4].copy_from_slice(&1u32.to_le_bytes());
        assert!(decode_approx_v2_result(&bad, 2, 100).is_err());

        // Reject abstain with HAS_LOG_WEIGHTS
        let mut bad_flags = payload_no_diag;
        let flags = APPROX_V2_FLAG_ABSTAIN | APPROX_V2_FLAG_HAS_LOG_WEIGHTS;
        bad_flags[12..16].copy_from_slice(&flags.to_le_bytes());
        assert!(decode_approx_v2_result(&bad_flags, 2, 100).is_err());
    }

    #[test]
    fn serve_connection_v2_multichain_abstain_and_v1_upgrade() {
        // 1) v2 command -> v2 multi-chain response
        {
            let (mut parent, mut child) = UnixStream::pair().unwrap();
            let target = SyntheticGaussianTarget::new(2, 1);
            let cfg = RunConfig {
                max_draws: 20,
                max_evaluations: 100,
                max_seconds: 5.0,
                seed: 123,
                require_confinement: false,
                n_chains: 4,
                use_v2_cmd: true,
                ..Default::default()
            };
            let handle = thread::spawn(move || {
                send_frame(&mut child, TAG_HANDSHAKE_READY, br#"{"requires":["grad"]}"#, None).unwrap();
                let (tag, payload) = recv_frame(&mut child, None).unwrap();
                assert_eq!(tag, TAG_CMD_APPROXIMATE_V2);
                let cmd = decode_approx_cmd_v2(&payload).unwrap();
                assert_eq!(cmd.n_chains, 4);
                assert_eq!(cmd.max_draws, 20);
                assert_eq!(cmd.seed, 123);

                let draws: Vec<f64> = (0..4 * 3 * 2).map(|k| k as f64 * 0.1).collect();
                let resp = encode_approx_v2_result(
                    4,
                    3,
                    2,
                    &draws,
                    None,
                    Some(r#"{"rhat_max":1.001}"#),
                )
                .unwrap();
                send_frame(&mut child, TAG_RESP_APPROX_V2_BIN, &resp, None).unwrap();
            });
            let res = serve_connection(&mut parent, &target, &cfg);
            handle.join().unwrap();
            assert_eq!(res.summary.status, "ok");
            assert_eq!(res.n_chains, 4);
            assert_eq!(res.draws_per_chain, 3);
            assert_eq!(res.summary.n_draws, 12);
            assert!(!res.abstained);
            assert_eq!(res.diagnostics_json.as_deref(), Some(r#"{"rhat_max":1.001}"#));
            assert_eq!(res.draws.unwrap().len(), 24);
        }

        // 2) v2 command -> honest abstain response
        {
            let (mut parent, mut child) = UnixStream::pair().unwrap();
            let target = SyntheticGaussianTarget::new(2, 1);
            let cfg = RunConfig {
                max_draws: 20,
                max_evaluations: 100,
                max_seconds: 5.0,
                seed: 124,
                require_confinement: false,
                n_chains: 2,
                use_v2_cmd: true,
                ..Default::default()
            };
            let handle = thread::spawn(move || {
                send_frame(&mut child, TAG_HANDSHAKE_READY, br#"{"requires":[]}"#, None).unwrap();
                let (tag, _) = recv_frame(&mut child, None).unwrap();
                assert_eq!(tag, TAG_CMD_APPROXIMATE_V2);
                let resp = encode_approx_v2_abstain(
                    "multimodal barrier",
                    Some(r#"{"chains_stuck":1}"#),
                )
                .unwrap();
                send_frame(&mut child, TAG_RESP_APPROX_V2_BIN, &resp, None).unwrap();
            });
            let res = serve_connection(&mut parent, &target, &cfg);
            handle.join().unwrap();
            assert_eq!(res.summary.status, "ok");
            assert!(res.abstained);
            assert!(res.summary.abstained);
            assert_eq!(res.abstain_reason.as_deref(), Some("multimodal barrier"));
            assert_eq!(res.diagnostics_json.as_deref(), Some(r#"{"chains_stuck":1}"#));
            assert_eq!(res.n_chains, 0);
            assert_eq!(res.draws_per_chain, 0);
            assert_eq!(res.summary.n_draws, 0);
            assert!(res.draws.is_none());
        }

        // 3) v1 command -> v2 response accepted
        {
            let (mut parent, mut child) = UnixStream::pair().unwrap();
            let target = SyntheticGaussianTarget::new(2, 1);
            let cfg = RunConfig {
                max_draws: 16,
                max_evaluations: 100,
                max_seconds: 5.0,
                seed: 125,
                require_confinement: false,
                use_v2_cmd: false,
                ..Default::default()
            };
            let handle = thread::spawn(move || {
                send_frame(&mut child, TAG_HANDSHAKE_READY, br#"{"requires":[]}"#, None).unwrap();
                let (tag, _) = recv_frame(&mut child, None).unwrap();
                assert_eq!(tag, TAG_CMD_APPROXIMATE);
                let draws = vec![0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4];
                let resp = encode_approx_v2_result(2, 2, 2, &draws, None, None).unwrap();
                send_frame(&mut child, TAG_RESP_APPROX_V2_BIN, &resp, None).unwrap();
            });
            let res = serve_connection(&mut parent, &target, &cfg);
            handle.join().unwrap();
            assert_eq!(res.summary.status, "ok");
            assert_eq!(res.n_chains, 2);
            assert_eq!(res.draws_per_chain, 2);
            assert_eq!(res.summary.n_draws, 4);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cpu_pinning_and_worker_process_affinity_restore() {
        use crate::server::{pin_current_thread_to_cpu, run_worker_process};

        let mut allowed = Vec::new();
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            assert_eq!(
                libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set),
                0
            );
            for cpu in 0..(libc::CPU_SETSIZE as usize) {
                if libc::CPU_ISSET(cpu, &set) {
                    allowed.push(cpu);
                }
            }
        }
        assert!(!allowed.is_empty());
        let b_cpu = allowed[0];
        let w_cpu = *allowed.last().unwrap();

        // Verify pin_current_thread_to_cpu works and out-of-range fails cleanly.
        assert!(pin_current_thread_to_cpu(libc::CPU_SETSIZE as usize).is_err());

        let orig_set = unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set);
            set
        };

        let target = SyntheticGaussianTarget::new(2, 1);
        let cfg = RunConfig {
            max_draws: 8,
            max_evaluations: 10,
            max_seconds: 5.0,
            seed: 77,
            require_confinement: false,
            n_chains: 2,
            use_v2_cmd: true,
            worker_cpu: Some(w_cpu),
            broker_cpu: Some(b_cpu),
        };

        // Spawn a tiny python3 one-liner worker that checks its own sched_getaffinity and sends v2 result.
        let py_script = format!(
            concat!(
                "import os, socket, struct, json\n",
                "assert os.sched_getaffinity(0) == {{{w_cpu}}}, f'bad affinity {{os.sched_getaffinity(0)}}'\n",
                "s = socket.fromfd(int(os.environ.get('FD', '{fd}')), socket.AF_UNIX, socket.SOCK_STREAM)\n",
                "def send(tag, p):\n",
                "    s.sendall(struct.pack('<BI', tag, len(p)) + p)\n",
                "def recv():\n",
                "    hdr = b''\n",
                "    while len(hdr) < 5:\n",
                "        hdr += s.recv(5 - len(hdr))\n",
                "    tag, n = struct.unpack('<BI', hdr)\n",
                "    p = b''\n",
                "    while len(p) < n:\n",
                "        p += s.recv(n - len(p))\n",
                "    return tag, p\n",
                "send(2, b'{{\"requires\":[]}}')\n",
                "tag, cmd = recv()\n",
                "assert tag == 7\n",
                "draws = struct.pack('<8d', 0.1, 0.2, 0.3, 0.4, -0.1, -0.2, -0.3, -0.4)\n",
                "resp = struct.pack('<4I', 2, 2, 2, 0) + draws\n",
                "send(34, resp)\n",
                "recv()\n",
            ),
            w_cpu = w_cpu,
            fd = "{fd}",
        );

        let args = vec!["-c".to_string(), py_script];
        let res = run_worker_process(&target, "python3", &args, None, &cfg).unwrap();
        assert_eq!(res.summary.status, "ok", "worker failed: {:?}", res.summary.error);
        assert_eq!(res.n_chains, 2);
        assert_eq!(res.draws_per_chain, 2);

        // Verify caller thread affinity mask was restored after run_worker_process returned.
        let after_set = unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set);
            set
        };
        for cpu in 0..(libc::CPU_SETSIZE as usize) {
            unsafe {
                assert_eq!(
                    libc::CPU_ISSET(cpu, &orig_set),
                    libc::CPU_ISSET(cpu, &after_set),
                    "affinity mismatch at cpu {cpu}"
                );
            }
        }
    }
}
