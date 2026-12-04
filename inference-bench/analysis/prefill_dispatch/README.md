# WildChat under PD: prefill all-gather vs all-to-all

Super v3, PD disaggregation, WildChat prompts with natural output lengths (~2,300 output tokens at
the median), streaming client (true TTFT). Decode pool always uses all-gather (`nvls`); only the
prefill pool's MoE dispatcher changes: all-gather (`nvls`, blue) vs all-to-all (`nvl_a2a`, orange).
Each level: 90 s warmup, then two 300 s windows pooled. Zero errors in every run.

| config | prefill pool | decode pool | prefill engines per EP group |
|---|---|---|---|
| narrow | 2 nodes, TP8 x EP8 | 2 nodes, TP8 x EP8 | 1 |
| balanced (32+32) | 8 nodes, TP4 x DP8, EP32 | 8 nodes, TP4 x DP8, EP32 | 8 |
| wide | 1 node, TP4 x EP4 | 16 nodes, TP4 x DP16, EP64 | 1 |

Narrow uses the fixed-metrics repeat (`_r2`) runs; the first narrow runs agree on TTFT within a few ms
(their prefill step time / busy numbers predate the idle-gap fix).

## Takeaways

- **TTFT:** no difference in narrow or wide. In balanced (32+32) all-gather is 6-11% lower at every
  concurrency, because its prefill steps are ~10-15% shorter (135-153 ms vs 155-167 ms).
- **Prefill step size never reaches the crossover** (~1.4k-4k tokens per collective, shaded band).
  Narrow and balanced stay at ~150-170 tokens per engine step; wide grows to ~1,000 as its single
  prefill node saturates (99% busy at 2,048 users). Balanced's per-collective size reaches 580-680
  because 8 engines share each EP group.
- **Decode TPOT and throughput are the same across arms** (decode always runs all-gather), so the
  comparison is clean.
- **Balanced has a large overhead unrelated to the dispatcher:** a ~155-token prefill step takes ~150 ms
  (32 ms in narrow, 44 ms in wide), and 50-87% of its prefill-pool forwards are EP dummy forwards. This
  is why its TTFT is about twice the others'. Not yet profiled.

## TTFT

![TTFT](ttft.png)

Values are all-gather / all-to-all.

**narrow**

| users | TTFT p50 (ms) | TTFT p90 (ms) | TTFT p99 (ms) |
|---|---|---|---|
| 8 | 107 / 107 | 136 / 137 | 250 / 337 |
| 16 | 117 / 116 | 143 / 144 | 193 / 192 |
| 32 | 133 / 133 | 168 / 166 | 210 / 214 |
| 64 | 145 / 144 | 181 / 184 | 265 / 225 |
| 128 | 157 / 160 | 197 / 198 | 266 / 290 |
| 256 | 194 / 193 | 243 / 244 | 330 / 330 |

**balanced**

| users | TTFT p50 (ms) | TTFT p90 (ms) | TTFT p99 (ms) |
|---|---|---|---|
| 32 | 232 / 258 | 302 / 338 | 405 / 441 |
| 64 | 252 / 272 | 346 / 379 | 427 / 451 |
| 128 | 253 / 285 | 339 / 392 | 420 / 462 |
| 256 | 280 / 312 | 361 / 409 | 455 / 500 |
| 512 | 299 / 338 | 363 / 434 | 1044 / 2021 |
| 1024 | 346 / 368 | 420 / 452 | 525 / 563 |

**wide**

| users | TTFT p50 (ms) | TTFT p90 (ms) | TTFT p99 (ms) |
|---|---|---|---|
| 64 | 113 / 112 | 222 / 231 | 297 / 331 |
| 128 | 118 / 118 | 239 / 238 | 294 / 314 |
| 256 | 130 / 132 | 256 / 262 | 365 / 382 |
| 512 | 168 / 169 | 311 / 320 | 410 / 421 |
| 1024 | 286 / 297 | 408 / 419 | 464 / 472 |
| 2048 | 394 / 400 | 493 / 499 | 895 / 860 |

## Decode TPOT and throughput

![TPOT](tpot.png)

![Throughput](throughput.png)

Values are all-gather / all-to-all. Output tok/s per GPU counts both pools' GPUs.

**narrow**

| users | TPOT p50 (ms) | TPOT p90 (ms) | output tok/s per GPU | requests/s |
|---|---|---|---|---|
| 8 | 6.43 / 6.42 | 6.45 / 6.43 | 77 / 77 | 0.37 / 0.43 |
| 16 | 7.46 / 7.35 | 7.50 / 7.41 | 133 / 135 | 0.68 / 0.78 |
| 32 | 9.20 / 9.06 | 9.27 / 9.10 | 216 / 219 | 1.07 / 1.18 |
| 64 | 10.23 / 10.08 | 10.27 / 10.18 | 389 / 394 | 2.09 / 2.14 |
| 128 | 11.73 / 11.93 | 11.86 / 12.02 | 677 / 666 | 3.68 / 3.63 |
| 256 | 15.24 / 15.02 | 15.39 / 15.24 | 1043 / 1057 | 5.73 / 5.80 |

**balanced**

| users | TPOT p50 (ms) | TPOT p90 (ms) | output tok/s per GPU | requests/s |
|---|---|---|---|---|
| 32 | 6.28 / 6.30 | 6.32 / 6.35 | 78 / 78 | 1.67 / 1.72 |
| 64 | 6.78 / 6.72 | 6.88 / 6.77 | 145 / 146 | 2.99 / 3.11 |
| 128 | 7.34 / 7.31 | 7.45 / 7.40 | 268 / 269 | 5.49 / 5.80 |
| 256 | 7.98 / 7.99 | 8.10 / 8.04 | 494 / 493 | 10.57 / 10.84 |
| 512 | 9.63 / 9.48 | 9.89 / 9.59 | 817 / 830 | 17.42 / 18.20 |
| 1024 | 12.91 / 12.39 | 13.14 / 12.55 | 1223 / 1277 | 27 / 28 |

**wide**

| users | TPOT p50 (ms) | TPOT p90 (ms) | output tok/s per GPU | requests/s |
|---|---|---|---|---|
| 64 | 6.06 / 6.06 | 6.09 / 6.11 | 154 / 154 | 3.67 / 3.51 |
| 128 | 6.42 / 6.47 | 6.48 / 6.56 | 289 / 287 | 6.71 / 6.60 |
| 256 | 7.02 / 7.13 | 7.11 / 7.21 | 530 / 523 | 12.23 / 12.00 |
| 512 | 8.07 / 7.99 | 8.14 / 8.05 | 924 / 933 | 21 / 21 |
| 1024 | 9.85 / 9.90 | 9.91 / 10.05 | 1512 / 1503 | 35 / 35 |
| 2048 | 13.69 / 13.57 | 13.88 / 13.72 | 2172 / 2191 | 51 / 51 |

## Prefill pool

![Prefill step size](prefill_step_size.png)

![Prefill step time](prefill_step_time.png)

![Prefill busy](prefill_busy.png)

Values are all-gather / all-to-all. "Busy" is the share of each prefill engine's time spent in prefill
steps. "Tokens / MoE collective" counts every engine in the EP group (equal to tokens per step when
there is one engine per group).

**narrow**

| users | tokens / prefill step | tokens / MoE collective | prefill step (ms) | prefill busy |
|---|---|---|---|---|
| 8 | 160 / 151 | 160 / 151 | 35 / 34 | 0.01 / 0.01 |
| 16 | 148 / 135 | 148 / 135 | 31 / 31 | 0.02 / 0.02 |
| 32 | 152 / 157 | 152 / 157 | 31 / 32 | 0.03 / 0.04 |
| 64 | 168 / 165 | 168 / 165 | 32 / 32 | 0.07 / 0.07 |
| 128 | 155 / 153 | 155 / 153 | 32 / 32 | 0.11 / 0.11 |
| 256 | 168 / 167 | 168 / 167 | 33 / 33 | 0.18 / 0.18 |

**balanced**

| users | tokens / prefill step | tokens / MoE collective | prefill step (ms) | prefill busy |
|---|---|---|---|---|
| 32 | 154 / 151 | 160 / 157 | 148 / 164 | 0.03 / 0.04 |
| 64 | 164 / 162 | 183 / 182 | 154 / 168 | 0.06 / 0.07 |
| 128 | 152 / 152 | 188 / 202 | 138 / 157 | 0.10 / 0.11 |
| 256 | 154 / 152 | 262 / 290 | 140 / 159 | 0.18 / 0.22 |
| 512 | 158 / 161 | 373 / 460 | 135 / 159 | 0.29 / 0.35 |
| 1024 | 163 / 171 | 576 / 680 | 143 / 156 | 0.44 / 0.49 |

**wide**

| users | tokens / prefill step | tokens / MoE collective | prefill step (ms) | prefill busy |
|---|---|---|---|---|
| 64 | 160 / 159 | 160 / 159 | 44 / 44 | 0.15 / 0.15 |
| 128 | 166 / 167 | 166 / 167 | 45 / 45 | 0.27 / 0.27 |
| 256 | 188 / 189 | 188 / 189 | 48 / 48 | 0.47 / 0.46 |
| 512 | 252 / 257 | 252 / 257 | 55 / 57 | 0.71 / 0.73 |
| 1024 | 457 / 467 | 457 / 467 | 79 / 81 | 0.92 / 0.92 |
| 2048 | 979 / 1006 | 979 / 1006 | 124 / 128 | 0.99 / 0.99 |

## Data and reproduction

All numbers: [summary.csv](summary.csv). Each run's client data (`config.env`, `steady.jsonl` per
window, `steady.requests.jsonl` per request, and `knobs.env` where the run was launched with one) is in
[raw/](raw/); server logs are not kept. The first narrow runs, whose prefill step time and busy numbers
count idle time, are summarized separately in [../prefill_dispatch_narrow_r1/](../prefill_dispatch_narrow_r1/summary.csv).

The balanced config is `inference-bench/configs/disagg/superv3_balanced_ep32.env`; narrow and wide are
`superv3_narrow_ep.env` and `superv3_wide_ep.env`. Every run sets `PREFILL_DISPATCHER=nvls|nvl_a2a`,
`CLIENT=steady STEADY_DATASET=wildchat STEADY_STREAM=1 STEADY_WARMUP=90 STEADY_WINDOW=300 STEADY_WINDOWS=2`.

Regenerate the plots and tables from the raw data:

```bash
R=inference-bench/analysis/prefill_dispatch/raw
python3 inference-bench/analysis/plot_prefill_dispatch.py \
    narrow:nvls=$R/20261202_234505_wildchat_superv3_narrow_ep_prefill_nvls_r2 \
    narrow:nvl_a2a=$R/20261202_234505_wildchat_superv3_narrow_ep_prefill_nvl_a2a_r2 \
    balanced:nvls=$R/20261202_232132_wildchat_superv3_balanced_ep32_prefill_nvls \
    balanced:nvl_a2a=$R/20261202_232132_wildchat_superv3_balanced_ep32_prefill_nvl_a2a \
    wide:nvls=$R/20261203_031844_wildchat_superv3_wide_ep_prefill_nvls \
    wide:nvl_a2a=$R/20261203_033105_wildchat_superv3_wide_ep_prefill_nvl_a2a \
    --out inference-bench/analysis/prefill_dispatch
```
