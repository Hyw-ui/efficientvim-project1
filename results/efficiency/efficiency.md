# Efficiency measurements

Device: NVIDIA GeForce RTX 4060 Laptop GPU | PyTorch 2.14.1+cu130 | CUDA 13.0 | fp32 | input 3×32×32

## Accuracy-cost resource table

| model | params | FLOPs (M) | peak train mem (MB) | batch-1 latency (ms) | throughput b128 (img/s) | train epoch (s) |
|---|---:|---:|---:|---:|---:|---:|
| resnet18 | 11,227,812 | 37.16 | 254.16 | 1.30 | 32187 | 6.01 |
| mobilenet_v3_small | 1,620,356 | 2.33 | 84.05 | 4.18 | 26467 | 6.84 |
| efficientvim_mini | 1,494,682 | 16.74 | 276.57 | 10.11 | 8544 | 14.41 |
| efficientvim_mini_conv | 1,494,402 | 17.98 | 290.65 | 11.93 | 8136 | 14.81 |

## Latency, throughput and memory detail

| model | latency b1/b32/b128 (ms) | throughput b1/b32/b128 (img/s) | inference mem b1/b128 (MB) |
|---|---:|---:|---:|
| resnet18 | 1.30 / 2.03 / 3.78 | 461 / 11009 / 32187 | 61.03 / 70.54 |
| mobilenet_v3_small | 4.18 / 4.35 / 4.95 | 206 / 6909 / 26467 | 23.27 / 29.79 |
| efficientvim_mini | 10.11 / 12.64 / 15.31 | 85 / 2109 / 8544 | 22.36 / 54.12 |
| efficientvim_mini_conv | 11.93 / 16.67 / 15.24 | 77 / 1985 / 8136 | 22.39 / 55.62 |

Notes:
- FLOPs use the official EfficientViM convention (`fvcore.nn.flop_count`, 1 MAC counted as 1 FLOP); elementwise/activation ops and max-pooling are ignored by that counter. See `flops_by_op_m` in `efficiency.json`.
- Latency is the median CUDA-event time per call after 50 warm-up calls; throughput is wall-clock time with a single synchronization at the end of a back-to-back burst. Each batch size is measured 3 times and the median is reported.
- Before timing, the GPU runs 30 4096×4096 fp32 matmuls to raise its clock. Laptop clocks can still fluctuate between runs.
- Peak memory is `torch.cuda.max_memory_allocated`; training memory is one complete AdamW step at batch 128 (model + optimizer + activations).
- Training epoch time is read from completed `metrics.jsonl` runs (first epoch dropped), excluding validation time.
