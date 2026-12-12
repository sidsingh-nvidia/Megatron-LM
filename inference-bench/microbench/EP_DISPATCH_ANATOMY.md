# Why our NVLink expert dispatchers beat DeepEP and FlashInfer: anatomy of one MoE layer

EP4 on one GB200 node, Nemotron 3 Ultra's MoE (dispatched hidden 2048 bf16, 512 experts, top-22),
dispatch + combine only (no expert GEMM), everything under CUDA graphs. Measured 2026-12-11.

![anatomy](results/ep_dispatch_anatomy.png)

## Headline (uninstrumented, µs per MoE layer, 16-layer CUDA graph, max over ranks)

| Tokens/GPU | DeepEP | FlashInfer (as in vLLM 0.32) | ours: all-to-all | ours: multicast all-gather |
|---|---|---|---|---|
| 8 | 35.9 | 22.0 | 16.7 | 13.5 |
| 256 | 42.7 | 36.3 | 25.5 | 24.7 |

Our unicast all-to-all is ~2x faster than DeepEP at decode, so multicast is not the main reason.

## Measured breakdown (in-kernel %globaltimer stamps, 8 tokens/GPU, 4-rank median)

Every kernel of every steady-state layer is stamped (entry, phase boundaries, last-warp exit);
segments close to the measured layer time within ~0.5 µs. Probes add 1.8-3.2 µs per layer.

| Component | DeepEP | FlashInfer | ours AGV |
|---|---|---|---|
| cross-rank barriers (+ in-flight store drain) | 18.0 (4 barriers) | 5.9 (2) | 7.25 (2) |
| layout protocol | 5.25 (count, grid-reduce, exchange) | 4.6 (slot atomics + sanitize kernel) | 0.12 (1 metadata kernel per step / 48 layers) |
| issue loads / stores | 2.6 | 8.5 (combine: 22 index lookups + remote loads per token) | 3.6 |
| copy / reduce epilogues | 5.25 | 2.0 (prepare-combine copy) | 0 |
| kernel boundaries | 6.9 (4 kernels, cooperative launches) | 2.6 (5 kernels, PDL) | 4.25 (3 kernels) |
| other | 0.75 tails | | 1.0 routing pack |
| **layer** | **38.75** | **23.6** | **16.25** |

At 256 tokens/GPU FlashInfer adds an 11 µs **CTA second wave**: one combine CTA per token at
1 CTA/SM, so 104 of 256 CTAs start only after first-wave CTAs exit (measured from the stamps).

## The explanation

1. **One synchronization per collective (vs DeepEP's two).** DeepEP's dispatch and combine are
   self-contained pushes: each kernel has a prologue barrier (remote buffer free) and an end
   barrier (data landed). Ours pushes on dispatch and pulls on combine, each with one barrier; the
   write-after-read hazards are ordered by the other collective's barrier. (~48% of DeepEP's gap.)
2. **A routing-independent, step-scoped token layout (vs both).** A token's row is
   `rank_offset + i` everywhere, fixed for the step by one metadata kernel. DeepEP and FlashInfer
   derive the receive layout from each layer's routing, and pay for it every layer: DeepEP's
   count protocol plus copy/reduce epilogues (~46% of its gap); FlashInfer's slot atomics,
   sanitize kernel, prepare-combine copy and index-chasing combine (all of its decode gap).
   The per-token slot atomics themselves are cheap (DeepEP's data warps finish in ~1.25 µs); the
   cost is the protocol and the extra passes around them.
3. Not the barrier implementation: FlashInfer's single-warp flag barrier is ~0.7 µs cheaper per
   collective than ours at decode. And not multicast: at EP4/top-22 every token reaches every
   rank, and our AGV and A2A totals converge once NVLink ingress dominates (>= 256 tokens/GPU).

## Caveats

- "barrier" includes draining posted stores; at larger token counts read barrier + issue as one
  budget (our AGV's dispatch barrier grows to 8 µs at 256 tokens as multicast stores land).
- EP4 only; EP32/64 (Ultra's deployment) is the next measurement: DeepEP's barrier signals each
  peer and exchanges per-expert counts, FlashInfer writes per-peer counts and flags; ours is one
  multicast signal per barrier.

## Tools (no library code changed; instrumented copies only)

- `ep_dispatch_anatomy.py`: graph-level timing of ours (server dispatcher classes) and DeepEP
  (`EPBuffer` as `DeepEPDispatcher` calls it), plus ablations: ours without the metadata kernel,
  dispatch-only, combine-only, metadata alone; DeepEP fresh vs cached dispatch.
- `deepep_layer_timeline.py`: DeepEP's JIT headers copied, stamped, loaded via
  `deep_ep._C.init_jit`. `deepep_phase_timeline.py`: the earlier last-layer version (plus
  `--cached`, `--barrier-only`, `--num-sms`).
- `ours_layer_timeline.py`: our Triton kernels copied to a scratch package, stamped, swapped into
  the dispatcher module (barrier code and registry stay the production module's).
- `flashinfer_anatomy.py` / `flashinfer_layer_timeline.py`: FlashInfer 0.7.0 `MoeAlltoAll` as vLLM
  0.32 calls it (run in the vLLM image); the timeline JIT-builds a stamped copy of
  `moeAlltoAllKernels.cu` under a new name.
- `plot_ep_dispatch_anatomy.py [--split]`: the figure from the `results/*_layers_*.log` files.
- `barrier_only_bench.py`: our end barrier vs an empty kernel (now also prints the empty floor).
- nsys with CUDA-graph node tracing inflates barrier-bound kernels several-fold; use it only for
  kernel counts.
