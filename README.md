# BetterZip (ModelZip)

Personal LLM & Neural Parameter Compression Lab exploring lossless and parameter-restoration compression across text/code, Windows PE binaries, high-redundancy multi-version binaries, and uncompressed continuous media — with **RTX 4070 SUPER (CUDA)** training/coding and **Intel AI Boost (NPU) / CPU** OpenVINO inference support.

## Core Compression Engines

| Codec | Mechanism | External Prior | Key Feature |
| :--- | :--- | :---: | :--- |
| **`zstd` / `lzma2`** | Traditional dictionary/entropy baselines | 0 B | Level 19 (`window_log=27`) & LZMA2 preset 9 extreme |
| **`s1`** (`S1LlmAcCodec`) | Frozen `Qwen2.5-Coder-0.5B/1.5B` + Arithmetic Coding | ~942 MB | Lossless Byte-Level BPE bijection + Lockstep KV-Cache + GPU Top-512 Escape |
| **`s2`** (`S2LoraAcCodec`) | Base LLM + File-specific INT8 LoRA + Arithmetic Coding | ~942 MB | Per-channel INT8 LoRA + bit-exact dequantize-and-merge MDL trade-off |
| **`s3`** (`S3OnlineNncpCodec`) | Zero-prior online adaptive 256-byte Transformer | 0 B | Synchronized multi-stream online AdamW updates (NNCP-style) + OpenVINO static probe |
| **`s4`** (`S4InrParamCodec`) | Pure parameter restoration (`FourierMLPInr` / `HashGridINR`) + lossless residual | 0 B | Asymmetric fast decode on **CUDA / CPU / Intel NPU** + pure-weight PSNR/SSIM evaluation |

- **Reversible Preprocessors**: `none`, `pe-bcj` (PE section grouping + bijective x86-64 `0xE8`/`0xE9` BCJ filter), `media` (`BZRAW001` raw RGB sequence).
- **100% Integrity**: Every `.bzip` archive stores SHA-256 and per-block CRC32, verified on decompression.

## Setup (`uv`)

```powershell
uv venv --python C:\Users\ASUS\AppData\Local\Programs\Python\Python310\python.exe --system-site-packages .venv
uv pip install --python .venv\Scripts\python.exe constriction zstandard peft pefile pytest accelerate onnx
uv pip install --python .venv\Scripts\python.exe -e . --no-deps
```

## CLI Usage

```powershell
# Generate 4-arena benchmark datasets (4MB slice or 512MB full)
.\.venv\Scripts\betterzip.exe prepare-data --size slice --slice-mb 4 --out data\slice

# Compress & decompress with SHA-256 verification
.\.venv\Scripts\betterzip.exe compress input.exe out.bzip --codec s2 --preprocess pe-bcj --device cuda --resume
.\.venv\Scripts\betterzip.exe decompress out.bzip restored.exe --device cuda --resume

# Run full benchmark matrix + generate reports
.\.venv\Scripts\betterzip.exe bench --size slice --data-dir data\slice --out reports --neural-kb 128

# Run 512MB resumable overnight suite
.\scripts\run_512mb_overnight.ps1 -Model "Qwen/Qwen2.5-Coder-0.5B"
```

## Benchmarks & Tests

- Benchmark summary: [`reports/benchmark_report.md`](reports/benchmark_report.md)
- Interactive dashboard: [`reports/dashboard.html`](reports/dashboard.html)
- Run test suite: `.\.venv\Scripts\pytest.exe tests -v`
