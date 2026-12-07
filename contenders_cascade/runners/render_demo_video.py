"""Render a 1080p 60fps dark-mode scientific Twitter demo video for Numenomics Cascade.

Reads real saved benchmark JSON + trajectories (`demo_data.json`) and renders a
28-second H.264 (`yuv420p`) MP4 (`numenomics_cascade_demo.mp4`) with three scenes:
  - Scene 1 (0-12s): Unmodified `eight_schools_centered.stan` in (theta_1, log tau)
    over exact 1D-quadrature reference contours (Standard NUTS vs Numenomics Cascade).
  - Scene 2 (12-20s): Separated Multimodal Posterior (`4-Mode Mixture` / `low_dim_gauss_mix`).
  - Scene 3 (20-28s): Honest Benchmark Summary Card (`apin` arenas + Eight Schools table).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .eight_schools_exact_ref import (
    compute_theta1_log_tau_contour_grid,
    solve_eight_schools_exact,
)

# Dark-mode scientific palette
BG_COLOR = "#0B0F17"
PANEL_COLOR = "#111827"
BORDER_COLOR = "#1F2937"
TEXT_PRIMARY = "#F9FAFB"
TEXT_MUTED = "#9CA3AF"
CONTOUR_COLOR = "#38BDF8"
NUTS_COLOR = "#F59E0B"
DIVERGENCE_COLOR = "#EF4444"
CASCADE_COLOR = "#10B981"
ACCENT_BLUE = "#60A5FA"


def _smoothstep(x: float) -> float:
    t = max(0.0, min(1.0, x))
    return t * t * (3.0 - 2.0 * t)


def _find_ffmpeg(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg not found on PATH and imageio-ffmpeg is not installed"
        ) from exc


def _prepare_eight_schools_data(raw: dict[str, Any]) -> dict[str, Any]:
    es = dict(raw.get("eight_schools", {}))
    ref = solve_eight_schools_exact()
    es.setdefault("exact_prob_tau_lt_1", ref.prob_tau_lt_1)

    contours = es.get("contours")
    if not contours:
        th1, ltau, log_dens = compute_theta1_log_tau_contour_grid(ref)
        es["contours"] = {
            "theta1": th1,
            "log_tau": ltau,
            "log_density": log_dens,
        }
    else:
        es["contours"] = {
            "theta1": np.asarray(contours["theta1"], dtype=np.float64),
            "log_tau": np.asarray(contours["log_tau"], dtype=np.float64),
            "log_density": np.asarray(contours["log_density"], dtype=np.float64),
        }

    for key in ("nuts", "cascade"):
        raw_arm = es.get(key)
        if not isinstance(raw_arm, dict) or not raw_arm.get("theta1") or not raw_arm.get("log_tau"):
            es[key] = {
                "available": False,
                "theta1": np.empty(0, dtype=np.float64),
                "log_tau": np.empty(0, dtype=np.float64),
                "divergences": None,
                "log_weights": None,
            }
            continue
        arm = dict(raw_arm)
        arm["available"] = True
        arm["theta1"] = np.asarray(arm["theta1"], dtype=np.float64)
        arm["log_tau"] = np.asarray(arm["log_tau"], dtype=np.float64)
        raw_div = arm.get("divergences")
        arm["divergences"] = np.asarray(raw_div, dtype=bool) if raw_div is not None else None
        raw_lw = arm.get("log_weights")
        arm["log_weights"] = np.asarray(raw_lw, dtype=np.float64) if raw_lw is not None else None
        es[key] = arm
    return es


def _weighted_prob_lt_zero(y: np.ndarray, log_weights: np.ndarray | None) -> float:
    if log_weights is None:
        return float(np.mean(y < 0.0))
    fin = np.isfinite(log_weights)
    if not np.any(fin):
        return float(np.mean(y < 0.0))
    w = np.zeros(len(y), dtype=np.float64)
    w[fin] = np.exp(log_weights[fin] - float(np.max(log_weights[fin])))
    total = float(np.sum(w))
    if total <= 0.0 or not np.isfinite(total):
        return float(np.mean(y < 0.0))
    w /= total
    return float(np.sum(w * (y < 0.0)))


def _prepare_multimodal_data(raw: dict[str, Any]) -> dict[str, Any]:
    mm = dict(raw["multimodal"])
    mm["mode_centers"] = np.asarray(mm["mode_centers"], dtype=np.float64)
    mm["mode_weights"] = np.asarray(mm.get("mode_weights", []), dtype=np.float64)
    for key in ("nuts", "cascade"):
        arm = dict(mm[key])
        arm["xy"] = np.asarray(arm["xy"], dtype=np.float64)
        mm[key] = arm
    return mm


def _style_axis(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(PANEL_COLOR)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=12)
    ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=12)
    ax.tick_params(colors=TEXT_MUTED, labelsize=10)
    ax.grid(True, color=BORDER_COLOR, linewidth=0.7, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_color(BORDER_COLOR)
        spine.set_linewidth(1.1)


def _render_scene_1(
    fig: Any,
    es: dict[str, Any],
    local_t: float,
    duration: float,
) -> None:
    fig.clear()
    fig.patch.set_facecolor(BG_COLOR)

    progress = _smoothstep(min(1.0, local_t / (duration * 0.85)))
    exact_p = float(es["exact_prob_tau_lt_1"])
    th1_grid = es["contours"]["theta1"]
    ltau_grid = es["contours"]["log_tau"]
    log_dens = es["contours"]["log_density"]
    max_lp = float(np.max(log_dens))
    levels = np.linspace(max_lp - 9.0, max_lp - 0.3, 9)

    fig.suptitle(
        "Scene 1  |  Unmodified eight_schools_centered.stan (Black-Box C-ABI)",
        color=TEXT_PRIMARY,
        fontsize=20,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.912,
        f"Exact 1D-Quadrature Reference: P(tau < 1 | y) = {exact_p:.4f}",
        color=CONTOUR_COLOR,
        fontsize=13,
        ha="center",
    )

    axes = fig.subplots(1, 2, gridspec_kw={"wspace": 0.16, "top": 0.84, "bottom": 0.14, "left": 0.07, "right": 0.96})
    arms = [
        ("nuts", "Standard NUTS (No Transform)", NUTS_COLOR),
        ("cascade", "Numenomics Cascade (Black-Box T_nc)", CASCADE_COLOR),
    ]

    for ax, (key, title, color) in zip(axes, arms):
        arm = es[key]
        _style_axis(ax, title, r"$\theta_1$ (School 1 effect)", r"$\log \tau$")
        ax.contour(
            th1_grid,
            ltau_grid,
            log_dens,
            levels=levels,
            colors=CONTOUR_COLOR,
            linewidths=0.9,
            alpha=0.45,
        )
        ax.axhline(0.0, color=TEXT_MUTED, linestyle="--", linewidth=0.9, alpha=0.6)

        n_total = len(arm["theta1"])
        if not arm.get("available", True) or n_total == 0:
            ax.text(
                0.5,
                0.5,
                "Trajectory unavailable\n(arm exhausted budget or failed)",
                transform=ax.transAxes,
                color=TEXT_MUTED,
                fontsize=12.5,
                family="monospace",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.6", facecolor=BG_COLOR, edgecolor=BORDER_COLOR, alpha=0.92),
            )
            continue

        n_show = max(1, int(round(progress * n_total)))
        x = arm["theta1"][:n_show]
        y = arm["log_tau"][:n_show]
        div_arr = arm["divergences"]
        lw_arr = arm["log_weights"]

        if div_arr is not None:
            div = div_arr[:n_show]
            ok_mask = ~div
            if np.any(ok_mask):
                ax.scatter(x[ok_mask], y[ok_mask], s=14, color=color, alpha=0.65, edgecolors="none", zorder=3)
            if np.any(div):
                ax.scatter(
                    x[div],
                    y[div],
                    s=46,
                    color=DIVERGENCE_COLOR,
                    marker="x",
                    linewidths=1.8,
                    zorder=4,
                    label="Divergences",
                )
            div_label = f"{int(np.sum(div))}"
        else:
            ax.scatter(x, y, s=14, color=color, alpha=0.65, edgecolors="none", zorder=3)
            n_div_total = arm.get("n_divergent")
            div_label = f"{int(n_div_total)} (total)" if n_div_total is not None else "n/a"

        p_est = _weighted_prob_lt_zero(y, lw_arr[:n_show] if lw_arr is not None else None)
        p_err = abs(p_est - exact_p)

        hud_lines = [
            f"Draws: {n_show}/{n_total}",
            f"Divergences: {div_label}",
            f"P(tau < 1 | y): {p_est:.4f}  (err: {p_err:.4f})",
        ]
        if arm.get("route"):
            hud_lines.append(f"Route: {arm['route']}")
        if arm.get("max_rhat") is not None:
            hud_lines.append(f"R-hat(max): {float(arm['max_rhat']):.3f}")
        elif arm.get("k_hat") is not None:
            hud_lines.append(f"Pareto k-hat: {float(arm['k_hat']):.3f}")
        if key == "cascade":
            alpha_hat = arm.get("alpha_hat")
            c_k = arm.get("c_k")
            w_jmu = arm.get("w_j_mu")
            if alpha_hat is not None and c_k is not None and w_jmu is not None:
                hud_lines.append(
                    f"Recovered T_nc: alpha={alpha_hat:.2f}, c_k={c_k:.2f}, w_jmu={w_jmu:.2f}"
                )

        ax.text(
            0.03,
            0.04,
            "\n".join(hud_lines),
            transform=ax.transAxes,
            color=TEXT_PRIMARY,
            fontsize=10.5,
            family="monospace",
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.45", facecolor=BG_COLOR, edgecolor=BORDER_COLOR, alpha=0.9),
            zorder=5,
        )
        ax.set_xlim(float(th1_grid[0]), float(th1_grid[-1]))
        ax.set_ylim(float(ltau_grid[0]), float(ltau_grid[-1]))


def _render_scene_2(
    fig: Any,
    mm: dict[str, Any],
    local_t: float,
    duration: float,
) -> None:
    fig.clear()
    fig.patch.set_facecolor(BG_COLOR)
    progress = _smoothstep(min(1.0, local_t / (duration * 0.85)))

    centers = mm["mode_centers"]
    n_modes = int(mm.get("n_modes", len(centers)))
    title_str = mm.get("title", f"{n_modes}-Mode Mixture")
    fig.suptitle(
        f"Scene 2  |  Separated Multimodal Posterior: {title_str}",
        color=TEXT_PRIMARY,
        fontsize=20,
        fontweight="bold",
        y=0.955,
    )
    nuts_mf = mm["nuts"].get("modes_found")
    casc_mf = mm["cascade"].get("modes_found")
    nuts_mf_str = f"{nuts_mf}/{n_modes}" if nuts_mf is not None else "n/a"
    casc_mf_str = f"{casc_mf}/{n_modes}" if casc_mf is not None else "n/a"
    fig.text(
        0.5,
        0.912,
        f"Measured mode discovery ({n_modes} modes): NUTS = {nuts_mf_str}  |  Cascade = {casc_mf_str}",
        color=TEXT_MUTED,
        fontsize=13,
        ha="center",
    )

    all_xy = np.vstack([mm["nuts"]["xy"], mm["cascade"]["xy"], centers])
    pad_x = 0.12 * max(1.0, float(np.ptp(all_xy[:, 0])))
    pad_y = 0.12 * max(1.0, float(np.ptp(all_xy[:, 1])))
    xlim = (float(np.min(all_xy[:, 0]) - pad_x), float(np.max(all_xy[:, 0]) + pad_x))
    ylim = (float(np.min(all_xy[:, 1]) - pad_y), float(np.max(all_xy[:, 1]) + pad_y))

    axes = fig.subplots(1, 2, gridspec_kw={"wspace": 0.16, "top": 0.84, "bottom": 0.14, "left": 0.07, "right": 0.96})
    nuts_route = str(mm["nuts"].get("route") or "").strip()
    casc_route = str(mm["cascade"].get("route") or "").strip()
    arms = [
        ("nuts", f"Standard NUTS ({nuts_route})" if nuts_route else "Standard NUTS", NUTS_COLOR),
        ("cascade", f"Numenomics Cascade ({casc_route})" if casc_route else "Numenomics Cascade", CASCADE_COLOR),
    ]

    for ax, (key, title, color) in zip(axes, arms):
        arm = mm[key]
        _style_axis(ax, title, r"$z_1$", r"$z_2$")
        ax.scatter(
            centers[:, 0],
            centers[:, 1],
            s=140,
            facecolors="none",
            edgecolors=CONTOUR_COLOR,
            linewidths=1.6,
            zorder=4,
            label="True mode centers",
        )

        xy = arm["xy"]
        n_show = max(1, int(round(progress * len(xy))))
        ax.scatter(xy[:n_show, 0], xy[:n_show, 1], s=14, color=color, alpha=0.6, edgecolors="none", zorder=3)

        rhat = arm.get("rhat")
        k_hat = arm.get("k_hat")
        ess_val = arm.get("min_ess_bulk") if arm.get("min_ess_bulk") is not None else arm.get("ess_is")
        n_div = arm.get("n_divergent")
        modes_found = arm.get("modes_found")
        route = arm.get("route")
        hud = [f"Draws: {n_show}/{len(xy)}"]
        hud.append(f"Modes discovered: {modes_found}/{n_modes}" if modes_found is not None else "Modes discovered: n/a")
        hud.append(f"Route: {route}" if route else "Route: n/a")
        if rhat is not None:
            hud.append(f"R-hat(max): {float(rhat):.3f}")
        elif k_hat is not None:
            hud.append(f"Pareto k-hat: {float(k_hat):.3f}")
        else:
            hud.append("R-hat / k-hat: n/a")
        if ess_val is not None:
            hud.append(f"ESS: {float(ess_val):.1f}")
        if n_div is not None:
            hud.append(f"Divergences: {int(n_div)}")

        ax.text(
            0.03,
            0.04,
            "\n".join(hud),
            transform=ax.transAxes,
            color=TEXT_PRIMARY,
            fontsize=10.5,
            family="monospace",
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.45", facecolor=BG_COLOR, edgecolor=BORDER_COLOR, alpha=0.9),
            zorder=5,
        )
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)


def _render_scene_3(
    fig: Any,
    scorecard: dict[str, Any],
    local_t: float,
    duration: float,
) -> None:
    fig.clear()
    fig.patch.set_facecolor(BG_COLOR)
    alpha_fade = _smoothstep(min(1.0, local_t / max(0.5, duration * 0.25)))

    fig.suptitle(
        "Scene 3  |  Measured Benchmark Summary (apin & Centered Eight Schools)",
        color=TEXT_PRIMARY,
        fontsize=20,
        fontweight="bold",
        y=0.945,
        alpha=alpha_fade,
    )

    ax = fig.add_axes([0.06, 0.10, 0.88, 0.78])
    ax.set_facecolor(PANEL_COLOR)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(BORDER_COLOR)
        spine.set_linewidth(1.2)

    lines = ["APIN ARENA SCORES (Measured)", "-" * 78]
    for row in scorecard.get("apin_arenas", []):
        arena = str(row.get("arena", ""))
        c_score = row.get("cascade_score")
        b_name = str(row.get("baseline_name", "baseline"))
        b_score = row.get("baseline_score")
        notes = str(row.get("notes", ""))
        c_str = f"{float(c_score):.3f}" if c_score is not None else "n/a"
        b_str = f"{float(b_score):.3f}" if b_score is not None else "n/a"
        lines.append(f"  {arena:<18} Cascade: {c_str:<8} | {b_name}: {b_str:<8} {notes}")

    lines.extend(["", "CENTERED EIGHT SCHOOLS (Exact 1D-Quad Truth)", "-" * 78])
    for row in scorecard.get("eight_schools_table", []):
        method = str(row.get("method", ""))
        err = row.get("prob_tau_lt_1_err")
        divs_raw = row.get("divergences")
        divs = "n/a" if divs_raw is None else str(divs_raw)
        wall_s = row.get("wall_s")
        err_str = f"{float(err):.4f}" if err is not None else "n/a"
        wall_str = f"{float(wall_s):.2f}s" if wall_s is not None else "n/a"
        lines.append(f"  {method:<28} |err|: {err_str:<8}  div: {divs:<8}  wall: {wall_str}")

    for section_key, section_title in (
        ("apin_v3", "APIN V3 SCORECARD (Measured)"),
        ("gpu_t4", "GPU T4 BENCHMARK (Measured)"),
    ):
        sec = scorecard.get(section_key)
        if not sec:
            continue
        lines.extend(["", section_title, "-" * 78])
        if isinstance(sec, list):
            for row in sec:
                if isinstance(row, dict):
                    label = str(row.get("arena", row.get("name", row.get("target", ""))))
                    val = row.get("cascade_score", row.get("score", row.get("s_standard")))
                    val_str = f"{float(val):.3f}" if val is not None else "n/a"
                    extra = str(row.get("notes", row.get("detail", "")))
                    lines.append(f"  {label:<24} {val_str:<10} {extra}")
                else:
                    lines.append(f"  {row}")
        elif isinstance(sec, dict):
            for k, v in sec.items():
                v_str = f"{float(v):.3f}" if isinstance(v, (int, float)) else str(v)
                lines.append(f"  {str(k):<24} {v_str}")

    ax.text(
        0.04,
        0.92,
        "\n".join(lines),
        transform=ax.transAxes,
        color=TEXT_PRIMARY,
        fontsize=13,
        family="monospace",
        verticalalignment="top",
        alpha=alpha_fade,
    )

    attribution = scorecard.get(
        "attribution",
        "Numenomics Cascade (numenomics::cascade) — Exact C-ABI measurements, zero synthetic claims.",
    )
    fig.text(
        0.5,
        0.045,
        attribution,
        color=TEXT_MUTED,
        fontsize=11.5,
        ha="center",
        alpha=alpha_fade,
    )


def render_demo_video(
    demo_data_path: Path,
    output_path: Path,
    *,
    fps: int = 60,
    width: int = 1920,
    height: int = 1080,
    ffmpeg_bin: str | None = None,
) -> Path:
    """Render the 28s 1080p 60fps MP4 demo video from `demo_data.json`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = json.loads(demo_data_path.read_text(encoding="utf-8"))
    es = _prepare_eight_schools_data(raw)
    mm = _prepare_multimodal_data(raw)
    scorecard = dict(raw.get("scorecard", {}))

    ffmpeg_exe = _find_ffmpeg(ffmpeg_bin)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=BG_COLOR)

    total_seconds = 28.0
    total_frames = int(round(total_seconds * fps))

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgba",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "slow",
        "-crf",
        "17",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame_idx in range(total_frames):
            t = frame_idx / float(fps)
            if t < 12.0:
                _render_scene_1(fig, es, t, 12.0)
            elif t < 20.0:
                _render_scene_2(fig, mm, t - 12.0, 8.0)
            else:
                _render_scene_3(fig, scorecard, t - 20.0, 8.0)

            fig.canvas.draw()
            buf = bytes(fig.canvas.buffer_rgba())
            proc.stdin.write(buf)
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with status {ret}")
    finally:
        plt.close(fig)
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("demo_data.json"), help="Path to demo_data.json")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("numenomics_cascade_demo.mp4"),
        help="Output MP4 path",
    )
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--ffmpeg", type=str, default=None)
    args = parser.parse_args()

    out = render_demo_video(
        args.input,
        args.output,
        fps=args.fps,
        width=args.width,
        height=args.height,
        ffmpeg_bin=args.ffmpeg,
    )
    print(f"Rendered {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
