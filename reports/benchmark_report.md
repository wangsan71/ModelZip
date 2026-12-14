# BetterZip Benchmark Report

- **Generated at**: 2026-12-15 01:37:31
- **CUDA GPU**: NVIDIA GeForce RTX 4070 SUPER
- **OpenVINO Devices**: CPU, GPU, NPU
- **Track A Base Model**: `Qwen/Qwen2.5-Coder-0.5B`

## 1. Dual-Track Main Scoreboard (Apples-to-Apples Slice)

| Arena | Codec | Prep | Orig | Archive | Ratio | Bits/Byte | Weights | Bitstream | Base Model | Standalone Total | Comp Time | Dec Time | Peak VRAM | SHA-256 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| arena1_text_code | `zstd` | `none` | 128.0 KB | **24.0 KB** | **5.33x** | 1.502 | 0 B | 24.0 KB | 0 B | 24.0 KB | 0.03s | 0.00s | 0 MB | PASS |
| arena1_text_code | `lzma2` | `none` | 128.0 KB | **23.6 KB** | **5.43x** | 1.475 | 0 B | 23.6 KB | 0 B | 23.6 KB | 0.02s | 0.00s | 0 MB | PASS |
| arena1_text_code | `s1` | `none` | 128.0 KB | **32.3 KB** | **3.96x** | 2.018 | 0 B | 23.9 KB | 942.32 MB | 942.36 MB | 21.53s | 21.07s | 1535 MB | PASS |
| arena1_text_code | `s2` | `none` | 128.0 KB | **1.12 MB** | **0.11x** | 71.879 | 1.11 MB | 10.1 KB | 942.32 MB | 943.45 MB | 27.87s | 21.29s | 7967 MB | PASS |
| arena1_text_code | `s3` | `none` | 128.0 KB | **48.6 KB** | **2.63x** | 3.039 | 0 B | 48.2 KB | 0 B | 48.6 KB | 19.67s | 19.99s | 1115 MB | PASS |
| arena1_text_code | `s4` | `none` | 128.0 KB | **146.1 KB** | **0.88x** | 9.132 | 43.8 KB | 101.8 KB | 0 B | 146.1 KB | 0.95s | 0.01s | 1053 MB | PASS |
| arena2_win_binaries | `zstd` | `pe-bcj` | 128.0 KB | **57.7 KB** | **2.22x** | 3.607 | 0 B | 57.7 KB | 0 B | 57.7 KB | 0.11s | 0.00s | 0 MB | PASS |
| arena2_win_binaries | `lzma2` | `pe-bcj` | 128.0 KB | **54.9 KB** | **2.33x** | 3.433 | 0 B | 54.9 KB | 0 B | 54.9 KB | 0.11s | 0.00s | 0 MB | PASS |
| arena2_win_binaries | `s1` | `pe-bcj` | 128.0 KB | **138.1 KB** | **0.93x** | 8.631 | 0 B | 120.7 KB | 942.32 MB | 942.46 MB | 44.02s | 43.82s | 1568 MB | PASS |
| arena2_win_binaries | `s2` | `pe-bcj` | 128.0 KB | **1.21 MB** | **0.10x** | 77.256 | 1.11 MB | 87.5 KB | 942.32 MB | 943.53 MB | 50.75s | 43.88s | 7967 MB | PASS |
| arena2_win_binaries | `s3` | `pe-bcj` | 128.0 KB | **85.3 KB** | **1.50x** | 5.332 | 0 B | 84.7 KB | 0 B | 85.3 KB | 19.93s | 19.76s | 1115 MB | PASS |
| arena2_win_binaries | `s4` | `pe-bcj` | 128.0 KB | **153.5 KB** | **0.83x** | 9.595 | 44.5 KB | 108.2 KB | 0 B | 153.5 KB | 1.04s | 0.02s | 1053 MB | PASS |
| arena3_redundant_binaries | `zstd` | `pe-bcj` | 128.0 KB | **57.7 KB** | **2.22x** | 3.607 | 0 B | 57.7 KB | 0 B | 57.7 KB | 0.11s | 0.00s | 0 MB | PASS |
| arena3_redundant_binaries | `lzma2` | `pe-bcj` | 128.0 KB | **54.9 KB** | **2.33x** | 3.431 | 0 B | 54.9 KB | 0 B | 54.9 KB | 0.11s | 0.00s | 0 MB | PASS |
| arena3_redundant_binaries | `s1` | `pe-bcj` | 128.0 KB | **138.1 KB** | **0.93x** | 8.634 | 0 B | 120.7 KB | 942.32 MB | 942.46 MB | 44.08s | 44.09s | 1568 MB | PASS |
| arena3_redundant_binaries | `s2` | `pe-bcj` | 128.0 KB | **1.21 MB** | **0.10x** | 77.214 | 1.10 MB | 87.5 KB | 942.32 MB | 943.53 MB | 50.64s | 44.03s | 7967 MB | PASS |
| arena3_redundant_binaries | `s3` | `pe-bcj` | 128.0 KB | **85.3 KB** | **1.50x** | 5.333 | 0 B | 84.7 KB | 0 B | 85.3 KB | 20.06s | 19.97s | 1115 MB | PASS |
| arena3_redundant_binaries | `s4` | `pe-bcj` | 128.0 KB | **153.5 KB** | **0.83x** | 9.596 | 44.6 KB | 108.2 KB | 0 B | 153.5 KB | 1.03s | 0.02s | 1053 MB | PASS |
| arena4_raw_media | `zstd` | `media` | 255.8 KB | **231.7 KB** | **1.10x** | 7.248 | 0 B | 231.7 KB | 0 B | 231.7 KB | 0.01s | 0.00s | 0 MB | PASS |
| arena4_raw_media | `lzma2` | `media` | 255.8 KB | **170.4 KB** | **1.50x** | 5.330 | 0 B | 170.4 KB | 0 B | 170.4 KB | 0.02s | 0.01s | 0 MB | PASS |
| arena4_raw_media | `s1` | `media` | 255.8 KB | **404.1 KB** | **0.63x** | 12.639 | 0 B | 365.6 KB | 942.32 MB | 942.72 MB | 90.48s | 89.92s | 1568 MB | PASS |
| arena4_raw_media | `s2` | `media` | 255.8 KB | **1.31 MB** | **0.19x** | 41.960 | 1.11 MB | 171.6 KB | 942.32 MB | 943.63 MB | 96.63s | 89.50s | 7967 MB | PASS |
| arena4_raw_media | `s3` | `media` | 255.8 KB | **161.5 KB** | **1.58x** | 5.051 | 0 B | 160.9 KB | 0 B | 161.5 KB | 39.50s | 39.34s | 1115 MB | PASS |
| arena4_raw_media | `s4` | `media` | 255.8 KB | **124.6 KB** | **2.05x** | 3.897 | 47.2 KB | 76.7 KB | 0 B | 124.6 KB | 1.25s | 0.48s | 1138 MB | PASS |

## 2. Full 4MB Slice Results (Baselines + S4)

| Arena | Codec | Prep | Orig | Archive | Ratio | Bits/Byte | Comp Time | Dec Time | SHA-256 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| arena1_text_code | `zstd` | `none` | 4.01 MB | **701.9 KB** | **5.86x** | 1.366 | 0.86s | 0.00s | PASS |
| arena1_text_code | `lzma2` | `none` | 4.01 MB | **688.3 KB** | **5.97x** | 1.340 | 0.98s | 0.02s | PASS |
| arena1_text_code | `s4` | `none` | 4.01 MB | **2.64 MB** | **1.52x** | 5.272 | 9.00s | 0.07s | PASS |
| arena2_win_binaries | `zstd` | `pe-bcj` | 4.05 MB | **1.20 MB** | **3.39x** | 2.361 | 3.53s | 0.07s | PASS |
| arena2_win_binaries | `lzma2` | `pe-bcj` | 4.05 MB | **1.09 MB** | **3.72x** | 2.150 | 3.64s | 0.11s | PASS |
| arena2_win_binaries | `s4` | `pe-bcj` | 4.05 MB | **3.58 MB** | **1.13x** | 7.075 | 11.41s | 0.13s | PASS |
| arena3_redundant_binaries | `zstd` | `pe-bcj` | 4.05 MB | **117.6 KB** | **35.29x** | 0.227 | 4.56s | 0.02s | PASS |
| arena3_redundant_binaries | `lzma2` | `pe-bcj` | 4.05 MB | **111.4 KB** | **37.24x** | 0.215 | 4.88s | 0.02s | PASS |
| arena3_redundant_binaries | `s4` | `pe-bcj` | 4.05 MB | **3.81 MB** | **1.06x** | 7.519 | 13.03s | 0.09s | PASS |
| arena4_raw_media | `zstd` | `media` | 4.00 MB | **3.53 MB** | **1.13x** | 7.064 | 0.41s | 0.01s | PASS |
| arena4_raw_media | `lzma2` | `media` | 4.00 MB | **2.65 MB** | **1.51x** | 5.302 | 0.67s | 0.12s | PASS |
| arena4_raw_media | `s4` | `media` | 4.00 MB | **1.87 MB** | **2.13x** | 3.750 | 9.52s | 0.10s | PASS |

## 3. Binary `none` vs `pe-bcj` Preprocessing Ablation

| Arena | Codec | `none` Size (Ratio) | `pe-bcj` Size (Ratio) | `pe-bcj` Gain |
| :--- | :--- | ---: | ---: | ---: |
| arena2_win_binaries | `zstd` | 57.6 KB (2.22x) | 57.7 KB (2.22x) | -0.13% |
| arena2_win_binaries | `lzma2` | 54.9 KB (2.33x) | 54.9 KB (2.33x) | -0.06% |
| arena2_win_binaries | `s3` | 85.6 KB (1.49x) | 85.3 KB (1.50x) | +0.38% |
| arena3_redundant_binaries | `zstd` | 57.6 KB (2.22x) | 57.7 KB (2.22x) | -0.15% |
| arena3_redundant_binaries | `lzma2` | 54.9 KB (2.33x) | 54.9 KB (2.33x) | -0.06% |
| arena3_redundant_binaries | `s3` | 85.5 KB (1.50x) | 85.3 KB (1.50x) | +0.25% |

## 4. S2 MDL Trade-off Breakdown (LoRA Weights vs Bitstream vs Frozen S1)

| Arena | S1 Total | S2 LoRA Weights | S2 Bitstream | S2 Total | Delta vs S1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| arena1_text_code | 32.3 KB | 1.11 MB | 10.1 KB | **1.12 MB** | -3462.08% |
| arena2_win_binaries | 138.1 KB | 1.11 MB | 87.5 KB | **1.21 MB** | -795.08% |
| arena3_redundant_binaries | 138.1 KB | 1.10 MB | 87.5 KB | **1.21 MB** | -794.30% |
| arena4_raw_media | 404.1 KB | 1.11 MB | 171.6 KB | **1.31 MB** | -231.99% |

## 5. S4 Uncompressed Media Pure-Weight Reconstruction (Zero Residual vs Lossless)

| Suite | Device | Orig Size | Pure Weights | Pure-Weight Ratio | PSNR | SSIM | Lossless Total | SHA-256 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| neural_slice | `cuda` | 255.8 KB | 47.2 KB | **5.42x** | **46.18 dB** | **0.9833** | 124.6 KB | PASS |
| full_slice | `cuda` | 4.00 MB | 43.7 KB | **93.72x** | **36.48 dB** | **0.9540** | 1.87 MB | PASS |
| cross_device | `cuda` | 511.5 KB | 47.0 KB | **10.88x** | **44.74 dB** | **0.9799** | 214.6 KB | PASS |
| cross_device | `cpu` | 511.5 KB | 47.0 KB | **10.88x** | **44.74 dB** | **0.9799** | 214.6 KB | PASS |
| cross_device | `npu` | 511.5 KB | 47.0 KB | **10.88x** | **44.72 dB** | **0.9798** | 214.8 KB | PASS |

## 6. Cross-Device OpenVINO Benchmark (CUDA vs Intel AI Boost NPU vs CPU)

| Workload | Device | Status | Decode / Batch Latency | Throughput | Notes |
| :--- | :--- | :---: | ---: | ---: | :--- |
| S4 Media Decode (511.5 KB) | `CUDA` | PASS | 969.1 ms | 527.8 KB/s | PSNR=44.74 dB |
| S4 Media Decode (511.5 KB) | `CPU` | PASS | 982.5 ms | 520.6 KB/s | PSNR=44.74 dB |
| S4 Media Decode (511.5 KB) | `NPU` | PASS | 1766.4 ms | 289.6 KB/s | PSNR=44.72 dB |
| S3 ByteTransformer (small) | `CPU` | PASS | 11.23 ms | 1424.8 step/s | static-shape OK |
| S1 Qwen2.5 Tiny Layer | `CPU` | PASS | 0.37 ms | N/A | static-shape OK |
| S3 ByteTransformer (small) | `NPU` | PASS | 19.90 ms | 803.9 step/s | static-shape OK |
| S1 Qwen2.5 Tiny Layer | `NPU` | ERR (unsupported) | N/A | N/A | RuntimeError: Exception from src\inference\src\cpp\core.cpp:112: Exception from src\inference\src\dev\plugin.cpp:53: Exception from src\p... |
