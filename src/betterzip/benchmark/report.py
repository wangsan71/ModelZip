"""Markdown & standalone interactive HTML dashboard report generator for BetterZip."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _fmt_bytes(n: int | float) -> str:
    n = float(n)
    if n < 1024:
        return f"{int(n)} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    if n < 1024**3:
        return f"{n / (1024 * 1024):.2f} MB"
    return f"{n / (1024**3):.2f} GB"


def _fig_to_b64_png(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _img_path_to_b64(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    return base64.b64encode(p.read_bytes()).decode("ascii")


def _plot_ratio_chart(entries: list[dict[str, Any]]) -> str | None:
    slice_rows = [e for e in entries if e.get("suite") == "neural_slice"]
    if not slice_rows:
        return None
    arenas = sorted({e["arena"] for e in slice_rows})
    codecs = [c for c in ("zstd", "lzma2", "s1", "s2", "s3", "s4") if any(e["codec"] == c for e in slice_rows)]
    if not arenas or not codecs:
        return None

    fig, ax = plt.subplots(figsize=(10.5, 4.6), facecolor="#0f172a")
    ax.set_facecolor("#111827")
    x = np.arange(len(arenas))
    width = 0.8 / max(1, len(codecs))
    palette = {
        "zstd": "#64748b",
        "lzma2": "#94a3b8",
        "s1": "#38bdf8",
        "s2": "#818cf8",
        "s3": "#34d399",
        "s4": "#f472b6",
    }

    for i, c in enumerate(codecs):
        vals = []
        for a in arenas:
            match = [e["ratio"] for e in slice_rows if e["arena"] == a and e["codec"] == c]
            vals.append(match[0] if match else 0.0)
        offset = (i - (len(codecs) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.9, label=c.upper(), color=palette.get(c, "#60a5fa"))
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.08,
                    f"{val:.1f}x",
                    ha="center",
                    va="bottom",
                    color="#e2e8f0",
                    fontsize=7.5,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", "\n") for a in arenas], color="#cbd5e1", fontsize=9)
    ax.set_ylabel("Compression Ratio (higher is better)", color="#cbd5e1")
    ax.set_title("4-Arena Lossless Compression Ratio (Apples-to-Apples Slice)", color="#f8fafc", fontsize=12, pad=10)
    ax.tick_params(colors="#94a3b8")
    ax.grid(axis="y", linestyle="--", alpha=0.2, color="#475569")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", ncol=len(codecs))
    return _fig_to_b64_png(fig)


def _plot_bpb_chart(entries: list[dict[str, Any]]) -> str | None:
    slice_rows = [e for e in entries if e.get("suite") == "neural_slice"]
    if not slice_rows:
        return None
    arenas = sorted({e["arena"] for e in slice_rows})
    codecs = [c for c in ("zstd", "lzma2", "s1", "s2", "s3", "s4") if any(e["codec"] == c for e in slice_rows)]
    if not arenas or not codecs:
        return None

    fig, ax = plt.subplots(figsize=(10.5, 4.4), facecolor="#0f172a")
    ax.set_facecolor("#111827")
    x = np.arange(len(arenas))
    width = 0.8 / max(1, len(codecs))
    palette = {
        "zstd": "#64748b",
        "lzma2": "#94a3b8",
        "s1": "#38bdf8",
        "s2": "#818cf8",
        "s3": "#34d399",
        "s4": "#f472b6",
    }

    for i, c in enumerate(codecs):
        vals = []
        for a in arenas:
            match = [e["bits_per_byte"] for e in slice_rows if e["arena"] == a and e["codec"] == c]
            vals.append(match[0] if match else 0.0)
        offset = (i - (len(codecs) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width * 0.9, label=c.upper(), color=palette.get(c, "#60a5fa"))

    ax.axhline(8.0, color="#ef4444", linestyle=":", linewidth=1.0, alpha=0.7, label="Raw (8.0 bpb)")
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", "\n") for a in arenas], color="#cbd5e1", fontsize=9)
    ax.set_ylabel("Bits per Byte (lower is better)", color="#cbd5e1")
    ax.set_title("Bits per Byte Across All 4 Arenas", color="#f8fafc", fontsize=12, pad=10)
    ax.tick_params(colors="#94a3b8")
    ax.grid(axis="y", linestyle="--", alpha=0.2, color="#475569")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", ncol=len(codecs) + 1)
    return _fig_to_b64_png(fig)


def _plot_cross_device_chart(entries: list[dict[str, Any]], probes: list[dict[str, Any]]) -> str | None:
    cd_rows = [e for e in entries if e.get("suite") == "cross_device"]
    if not cd_rows and not probes:
        return None
    fig, ax = plt.subplots(figsize=(8.0, 3.8), facecolor="#0f172a")
    ax.set_facecolor("#111827")

    labels = []
    vals = []
    colors = []
    dev_colors = {"cuda": "#22c55e", "npu": "#a855f7", "cpu": "#38bdf8"}
    for e in cd_rows:
        labels.append(f"S4 Decode ({e['device'].upper()})")
        vals.append(e["decompress_s"] * 1000.0)
        colors.append(dev_colors.get(e["device"].lower(), "#60a5fa"))
    for p in probes:
        if p.get("ok"):
            ms = p.get("ms_per_batch") or p.get("latency_ms") or 0.0
            labels.append(f"{p['model']} ({p['device'].upper()})")
            vals.append(float(ms))
            colors.append(dev_colors.get(p["device"].lower(), "#60a5fa"))

    if not labels:
        plt.close(fig)
        return None
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=colors)
    for bar, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.1f} ms", va="center", color="#e2e8f0", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color="#cbd5e1", fontsize=8.5)
    ax.set_xlabel("Latency (ms, lower is faster)", color="#cbd5e1")
    ax.set_title("Cross-Device Inference / Decode Latency (CUDA vs Intel NPU vs CPU)", color="#f8fafc", fontsize=11)
    ax.tick_params(colors="#94a3b8")
    ax.grid(axis="x", linestyle="--", alpha=0.2, color="#475569")
    return _fig_to_b64_png(fig)


def generate_reports(results_input: dict[str, Any] | str | Path, out_dir: str | Path = "reports") -> dict[str, Path]:
    """Generate Markdown (`benchmark_report.md`) and interactive HTML (`dashboard.html`)."""
    if isinstance(results_input, (str, Path)):
        payload = json.loads(Path(results_input).read_text(encoding="utf-8"))
    else:
        payload = results_input

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = payload.get("entries", [])
    probes: list[dict[str, Any]] = payload.get("cross_device_probes", [])
    hw = payload.get("hardware", {})
    cfg = payload.get("config", {})

    md_lines: list[str] = [
        "# BetterZip Benchmark Report",
        "",
        f"- **Generated at**: {payload.get('generated_at', 'N/A')}",
        f"- **CUDA GPU**: {hw.get('cuda_device', 'N/A')}",
        f"- **OpenVINO Devices**: {', '.join(hw.get('openvino_devices', []))}",
        f"- **Track A Base Model**: `{cfg.get('model_name', 'Qwen/Qwen2.5-Coder-0.5B')}`",
        "",
        "## 1. Dual-Track Main Scoreboard (Apples-to-Apples Slice)",
        "",
        "| Arena | Codec | Prep | Orig | Archive | Ratio | Bits/Byte | Weights | Bitstream | Base Model | Standalone Total | Comp Time | Dec Time | Peak VRAM | SHA-256 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for e in entries:
        if e.get("suite") != "neural_slice":
            continue
        md_lines.append(
            f"| {e['arena']} | `{e['codec']}` | `{e['preprocess']}` | {_fmt_bytes(e['orig_bytes'])} | "
            f"**{_fmt_bytes(e['archive_bytes'])}** | **{e['ratio']:.2f}x** | {e['bits_per_byte']:.3f} | "
            f"{_fmt_bytes(e['weights_bytes'])} | {_fmt_bytes(e['bitstream_bytes'])} | "
            f"{_fmt_bytes(e['base_model_bytes'])} | {_fmt_bytes(e['standalone_total_bytes'])} | "
            f"{e['compress_s']:.2f}s | {e['decompress_s']:.2f}s | {e['peak_vram_mb']:.0f} MB | "
            f"{'PASS' if e['sha256_ok'] else 'FAIL'} |"
        )

    full_rows = [e for e in entries if e.get("suite") == "full_slice"]
    if full_rows:
        md_lines.extend([
            "",
            "## 2. Full 4MB Slice Results (Baselines + S4)",
            "",
            "| Arena | Codec | Prep | Orig | Archive | Ratio | Bits/Byte | Comp Time | Dec Time | SHA-256 |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ])
        for e in full_rows:
            md_lines.append(
                f"| {e['arena']} | `{e['codec']}` | `{e['preprocess']}` | {_fmt_bytes(e['orig_bytes'])} | "
                f"**{_fmt_bytes(e['archive_bytes'])}** | **{e['ratio']:.2f}x** | {e['bits_per_byte']:.3f} | "
                f"{e['compress_s']:.2f}s | {e['decompress_s']:.2f}s | {'PASS' if e['sha256_ok'] else 'FAIL'} |"
            )

    ab_rows = [e for e in entries if e.get("suite") == "ablation_none"]
    if ab_rows:
        md_lines.extend([
            "",
            "## 3. Binary `none` vs `pe-bcj` Preprocessing Ablation",
            "",
            "| Arena | Codec | `none` Size (Ratio) | `pe-bcj` Size (Ratio) | `pe-bcj` Gain |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ])
        for ab in ab_rows:
            match = [
                e for e in entries
                if e.get("suite") == "neural_slice" and e["arena"] == ab["arena"] and e["codec"] == ab["codec"]
            ]
            if match:
                m = match[0]
                gain = (ab["archive_bytes"] - m["archive_bytes"]) / max(1, ab["archive_bytes"]) * 100.0
                md_lines.append(
                    f"| {ab['arena']} | `{ab['codec']}` | {_fmt_bytes(ab['archive_bytes'])} ({ab['ratio']:.2f}x) | "
                    f"{_fmt_bytes(m['archive_bytes'])} ({m['ratio']:.2f}x) | {gain:+.2f}% |"
                )

    s2_rows = [e for e in entries if e.get("suite") == "neural_slice" and e["codec"] == "s2"]
    if s2_rows:
        md_lines.extend([
            "",
            "## 4. S2 MDL Trade-off Breakdown (LoRA Weights vs Bitstream vs Frozen S1)",
            "",
            "| Arena | S1 Total | S2 LoRA Weights | S2 Bitstream | S2 Total | Delta vs S1 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for s2 in s2_rows:
            s1_m = [e for e in entries if e.get("suite") == "neural_slice" and e["arena"] == s2["arena"] and e["codec"] == "s1"]
            s1_sz = s1_m[0]["archive_bytes"] if s1_m else 0
            delta = ((s1_sz - s2["archive_bytes"]) / max(1, s1_sz) * 100.0) if s1_sz else 0.0
            md_lines.append(
                f"| {s2['arena']} | {_fmt_bytes(s1_sz)} | {_fmt_bytes(s2['weights_bytes'])} | "
                f"{_fmt_bytes(s2['bitstream_bytes'])} | **{_fmt_bytes(s2['archive_bytes'])}** | {delta:+.2f}% |"
            )

    media_s4 = [e for e in entries if e["codec"] == "s4" and e.get("psnr_db") is not None]
    if media_s4:
        md_lines.extend([
            "",
            "## 5. S4 Uncompressed Media Pure-Weight Reconstruction (Zero Residual vs Lossless)",
            "",
            "| Suite | Device | Orig Size | Pure Weights | Pure-Weight Ratio | PSNR | SSIM | Lossless Total | SHA-256 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ])
        for e in media_s4:
            pw_ratio = e["orig_bytes"] / max(1, e["weights_bytes"])
            md_lines.append(
                f"| {e['suite']} | `{e['device']}` | {_fmt_bytes(e['orig_bytes'])} | {_fmt_bytes(e['weights_bytes'])} | "
                f"**{pw_ratio:.2f}x** | **{e['psnr_db']:.2f} dB** | **{e['ssim']:.4f}** | "
                f"{_fmt_bytes(e['archive_bytes'])} | {'PASS' if e['sha256_ok'] else 'FAIL'} |"
            )

    cd_rows = [e for e in entries if e.get("suite") == "cross_device"]
    if cd_rows or probes:
        md_lines.extend([
            "",
            "## 6. Cross-Device OpenVINO Benchmark (CUDA vs Intel AI Boost NPU vs CPU)",
            "",
            "| Workload | Device | Status | Decode / Batch Latency | Throughput | Notes |",
            "| :--- | :--- | :---: | ---: | ---: | :--- |",
        ])
        for e in cd_rows:
            md_lines.append(
                f"| S4 Media Decode ({_fmt_bytes(e['orig_bytes'])}) | `{e['device'].upper()}` | PASS | "
                f"{e['decompress_s'] * 1000:.1f} ms | {e['decompress_kbps']:.1f} KB/s | PSNR={e.get('psnr_db', 0):.2f} dB |"
            )
        for p in probes:
            status = "PASS" if p.get("ok") else f"ERR ({p.get('status')})"
            lat = p.get("ms_per_batch") or p.get("latency_ms")
            lat_s = f"{lat:.2f} ms" if lat is not None else "N/A"
            thr = p.get("steps_per_s")
            thr_s = f"{thr:.1f} step/s" if thr is not None else "N/A"
            note_raw = str(p.get("error") or "static-shape OK").replace("\r", " ").replace("\n", " ").replace("|", "/")
            if len(note_raw) > 140:
                note_raw = note_raw[:137] + "..."
            md_lines.append(
                f"| {p['model']} | `{p['device'].upper()}` | {status} | {lat_s} | {thr_s} | {note_raw} |"
            )

    md_path = out_path / "benchmark_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Render charts + embedded previews for interactive dashboard.html
    ratio_b64 = _plot_ratio_chart(entries)
    bpb_b64 = _plot_bpb_chart(entries)
    cd_b64 = _plot_cross_device_chart(entries, probes)

    previews_html = []
    seen_prev = set()
    for e in media_s4:
        p_str = e.get("preview_png")
        if p_str and p_str not in seen_prev:
            b64 = _img_path_to_b64(p_str)
            if b64:
                seen_prev.add(p_str)
                previews_html.append(
                    f"""<div class="card"><h4>{html.escape(e['suite'])} ({html.escape(e['device'].upper())}) — PSNR {e['psnr_db']:.2f} dB / SSIM {e['ssim']:.4f}</h4>
                    <p class="muted">Left: Original | Center: Pure-Weight Zero-Residual INR | Right: 5x Abs Error</p>
                    <img src="data:image/png;base64,{b64}" style="width:100%;border-radius:8px;border:1px solid #334155"/></div>"""
                )

    all_passed = all(e.get("sha256_ok", False) for e in entries)
    best_ratio = max((e["ratio"] for e in entries if e.get("suite") == "neural_slice"), default=0.0)
    best_media = max((e.get("psnr_db") or 0.0 for e in media_s4), default=0.0)

    table_rows_html = []
    for e in entries:
        badge = '<span class="badge pass">PASS</span>' if e["sha256_ok"] else '<span class="badge fail">FAIL</span>'
        table_rows_html.append(
            f"<tr data-arena='{html.escape(e['arena'])}' data-suite='{html.escape(e['suite'])}'>"
            f"<td>{html.escape(e['suite'])}</td>"
            f"<td>{html.escape(e['arena'])}</td>"
            f"<td><code>{html.escape(e['codec'].upper())}</code></td>"
            f"<td><code>{html.escape(e['preprocess'])}</code></td>"
            f"<td>{html.escape(e['device'].upper())}</td>"
            f"<td>{_fmt_bytes(e['orig_bytes'])}</td>"
            f"<td><b>{_fmt_bytes(e['archive_bytes'])}</b></td>"
            f"<td><b>{e['ratio']:.2f}x</b></td>"
            f"<td>{e['bits_per_byte']:.3f}</td>"
            f"<td>{_fmt_bytes(e['weights_bytes'])}</td>"
            f"<td>{_fmt_bytes(e['standalone_total_bytes'])}</td>"
            f"<td>{e['compress_s']:.2f}s</td>"
            f"<td>{e['decompress_s']:.2f}s</td>"
            f"<td>{badge}</td></tr>"
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>BetterZip Benchmark Dashboard</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:24px; }}
  .wrap {{ max-width:1360px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:26px; color:#f8fafc; }}
  .muted {{ color:#94a3b8; font-size:13px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin:18px 0; }}
  .kpi {{ background:#111827; border:1px solid #1e293b; border-radius:10px; padding:14px 16px; }}
  .kpi .val {{ font-size:24px; font-weight:700; color:#38bdf8; margin-top:4px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(500px,1fr)); gap:16px; margin:18px 0; }}
  .card {{ background:#111827; border:1px solid #1e293b; border-radius:10px; padding:16px; margin-bottom:16px; }}
  .filters {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:12px; }}
  button {{ background:#1e293b; color:#cbd5e1; border:1px solid #334155; padding:6px 12px; border-radius:6px; cursor:pointer; }}
  button.active, button:hover {{ background:#0284c7; color:#fff; border-color:#0284c7; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #1e293b; text-align:left; }}
  th {{ color:#94a3b8; cursor:pointer; user-select:none; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .pass {{ background:#064e3b; color:#34d399; }}
  .fail {{ background:#7f1d1d; color:#fca5a5; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>BetterZip — Neural & LLM Compression Lab Dashboard</h1>
  <div class="muted">GPU: {html.escape(str(hw.get('cuda_device')))} | OpenVINO: {html.escape(', '.join(hw.get('openvino_devices', [])))} | Generated: {html.escape(str(payload.get('generated_at', '')))}</div>

  <div class="kpis">
    <div class="kpi"><div class="muted">SHA-256 Lossless Integrity</div><div class="val" style="color:{'#34d399' if all_passed else '#f87171'}">{'100% PASS' if all_passed else 'FAIL'} ({len(entries)} runs)</div></div>
    <div class="kpi"><div class="muted">Peak Slice Compression Ratio</div><div class="val">{best_ratio:.2f}x</div></div>
    <div class="kpi"><div class="muted">S4 Pure-Weight Media Peak PSNR</div><div class="val">{best_media:.2f} dB</div></div>
    <div class="kpi"><div class="muted">Track A Shared Prior</div><div class="val" style="font-size:16px">{html.escape(str(cfg.get('model_name', 'Qwen2.5-Coder-0.5B')))}</div></div>
  </div>

  <div class="grid2">
    {f'<div class="card"><img src="data:image/png;base64,{ratio_b64}" style="width:100%"/></div>' if ratio_b64 else ''}
    {f'<div class="card"><img src="data:image/png;base64,{bpb_b64}" style="width:100%"/></div>' if bpb_b64 else ''}
  </div>

  {f'<div class="card"><img src="data:image/png;base64,{cd_b64}" style="max-width:780px;width:100%"/></div>' if cd_b64 else ''}

  {''.join(previews_html)}

  <div class="card">
    <h3 style="margin-top:0">All Verified Runs (Click headers to sort)</h3>
    <div class="filters">
      <button class="active" onclick="filterArena('all', this)">All Arenas</button>
      <button onclick="filterArena('arena1_text_code', this)">Arena 1: Text/Code</button>
      <button onclick="filterArena('arena2_win_binaries', this)">Arena 2: Win Binaries</button>
      <button onclick="filterArena('arena3_redundant_binaries', this)">Arena 3: Multi-Ver Binaries</button>
      <button onclick="filterArena('arena4_raw_media', this)">Arena 4: Raw Media</button>
    </div>
    <table id="benchTable">
      <thead><tr>
        <th>Suite</th><th>Arena</th><th>Codec</th><th>Prep</th><th>Device</th>
        <th>Orig</th><th>Archive</th><th>Ratio</th><th>Bits/Byte</th>
        <th>Weights</th><th>Standalone Total</th><th>Comp</th><th>Dec</th><th>SHA-256</th>
      </tr></thead>
      <tbody>{''.join(table_rows_html)}</tbody>
    </table>
  </div>
</div>
<script>
function filterArena(arena, btn) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('#benchTable tbody tr').forEach(tr => {{
    tr.style.display = (arena === 'all' || tr.dataset.arena === arena) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    html_path = out_path / "dashboard.html"
    html_path.write_text(html_doc, encoding="utf-8")
    return {"markdown": md_path, "html": html_path}
