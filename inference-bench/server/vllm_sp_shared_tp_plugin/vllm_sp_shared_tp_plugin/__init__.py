"""vLLM general plugin: TP-sharded shared expert for Nemotron-H under sequence-parallel MoE.

With ``--enable-expert-parallel``, TP > 1 and DP > 1 (``use_sequence_parallel_moe``), stock
vLLM gives every TP rank 1/TP of the tokens for the whole MoE block and therefore replicates
the shared expert (``disable_tp=True``): every rank reads the full shared-expert weights to
process 1/TP of the tokens. Decode is weight-bandwidth bound, so that costs TP x the shared
expert's weight reads, and TP x its memory.

Every TP rank already holds all the tokens before ``sequence_parallel_chunk``, so the shared
expert can stay TP-sharded on the full token set instead:

    shared  = shared_experts(x)                  # all tokens, TP-sharded, partial sum
    routed  = experts(sequence_parallel_chunk(x)) # 1/TP of the tokens, as before
    shared[rank's rows] += routed                 # in place, 1/TP of the rows
    out     = all_reduce(shared)                  # replaces the existing all-gather

Each row then carries one rank's routed output on top of the shared partials, so the one
all-reduce both sums the shared expert's TP partials and gathers the routed chunks.

The shared expert runs on vLLM's aux CUDA stream, overlapped with the gate and the routed
experts on the main stream (stock vLLM skips its own shared-expert overlap under
sequence-parallel MoE), for steps of at most VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD tokens
(vLLM's threshold for the same overlap; default 256). The whole MoE block runs inside one opaque
custom op (``vllm::sp_shared_tp_moe``), as vLLM's own stream overlap does inside ``moe_forward``,
so torch.compile never traces the stream switch; the all-reduce stays outside it.
``VLLM_SP_SHARED_OVERLAP=0`` runs the shared expert serially (A/B comparison).

Put this directory on PYTHONPATH (its ``.dist-info`` registers the ``vllm.general_plugins``
entry point) and set ``VLLM_SP_SHARED_TP=1``. Without it, or when sequence-parallel MoE is
off, the model is unchanged.
"""

import copy
import os


def _patch_nemotron_h() -> None:
    import torch

    import vllm.envs as envs
    from vllm.config import get_current_vllm_config
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_reduce,
    )
    from vllm.logger import init_logger
    from vllm.model_executor.models import nemotron_h
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.models.utils import sequence_parallel_chunk
    from vllm.utils.torch_utils import aux_stream, current_stream, direct_register_custom_op

    # Under the "vllm" logger, which vLLM configures; a top-level name would drop INFO.
    logger = init_logger(f"vllm.{__name__}")
    moe_cls = nemotron_h.NemotronHMoE
    if getattr(moe_cls, "_sp_shared_tp_patched", False):
        return
    orig_init = moe_cls.__init__
    orig_forward = moe_cls.forward

    def __init__(self, config, quant_config=None, parallel_config=None, prefix=""):
        sp = parallel_config is not None and parallel_config.use_sequence_parallel_moe
        n_shared = config.n_shared_experts or 0
        if not (sp and n_shared > 0):
            orig_init(self, config, quant_config, parallel_config, prefix)
            self._sp_shared_tp = False
            return
        # Build the routed experts without a shared expert, so the MoE runner neither runs nor
        # replicates it, then add a TP-sharded one that forward() runs on all the tokens.
        no_shared = copy.copy(config)
        no_shared.n_shared_experts = 0
        orig_init(self, no_shared, quant_config, parallel_config, prefix)
        self.n_shared_experts = n_shared
        self.shared_experts = nemotron_h.NemotronHMLP(
            config=config,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_shared_expert_intermediate_size * n_shared,
            quant_config=quant_config,
            reduce_results=False,
            is_sequence_parallel=False,
            prefix=f"{prefix}.shared_experts",
        )
        self._sp_shared_tp = True
        # Registered for the custom op, which looks the layer up by name (as moe_forward does).
        self._sp_layer_name = f"{prefix}.sp_shared_tp_moe"
        get_current_vllm_config().compilation_config.static_forward_context[
            self._sp_layer_name
        ] = self
        self._sp_overlap = os.environ.get("VLLM_SP_SHARED_OVERLAP", "1") == "1"
        self._sp_stream = aux_stream() if self._sp_overlap else None
        if self._sp_stream is not None:
            self._sp_input_ready = torch.cuda.Event()
            self._sp_output_ready = torch.cuda.Event()
        logger.info_once(
            "sp_shared_tp plugin: shared expert %s with the routed experts (aux CUDA stream, "
            "steps of <= %d tokens).",
            "overlapped" if self._sp_stream is not None else "NOT overlapped",
            envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD,
        )
        logger.info_once(
            "sp_shared_tp plugin: Nemotron-H shared expert TP-sharded over %d ranks under "
            "sequence-parallel MoE (one all-reduce replaces the MoE output all-gather).",
            get_tensor_model_parallel_world_size(),
        )

    def _sp_moe_partial(self, hidden_states):
        """This rank's MoE partial over all tokens, before the all-reduce: its TP partial of the
        shared expert, plus its routed chunk in its own rows."""
        num_tokens = hidden_states.shape[0]
        overlap = (
            self._sp_stream is not None
            and num_tokens <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
        )
        if overlap:
            # Fork: the shared expert on the aux stream, the gate + routed experts on this one.
            main = current_stream()
            self._sp_input_ready.record(main)
            with torch.cuda.stream(self._sp_stream):
                self._sp_input_ready.wait(self._sp_stream)
                shared_output = self.shared_experts(hidden_states)
                self._sp_output_ready.record(self._sp_stream)
        else:
            shared_output = self.shared_experts(hidden_states)

        chunk = sequence_parallel_chunk(hidden_states)
        router_logits, _ = self.gate(chunk)
        routed_output = self.experts(hidden_states=chunk, router_logits=router_logits)

        if overlap:
            self._sp_output_ready.wait(current_stream())  # join
        # Add the routed chunk into this rank's rows of the shared partial, in place (one kernel over
        # 1/TP of the rows). The other rows keep only the shared partial, so the all-reduce both sums
        # the shared expert's TP partials and gathers every rank's routed rows (each row gets one
        # rank's routed output). The last chunk may extend past num_tokens (padding rows): clip.
        start = get_tensor_model_parallel_rank() * chunk.shape[0]
        end = min(start + chunk.shape[0], num_tokens)
        if end > start:
            shared_output[start:end] += routed_output[: end - start]
        return shared_output

    def forward(self, hidden_states):
        if not self._sp_shared_tp:
            return orig_forward(self, hidden_states)
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        partial = torch.ops.vllm.sp_shared_tp_moe(hidden_states, self._sp_layer_name)
        return tensor_model_parallel_all_reduce(partial).view(num_tokens, hidden_dim)

    def _sp_shared_tp_moe(hidden_states: torch.Tensor, layer_name: str) -> torch.Tensor:
        layer = get_forward_context().no_compile_layers[layer_name]
        return layer._sp_moe_partial(hidden_states)

    def _sp_shared_tp_moe_fake(hidden_states: torch.Tensor, layer_name: str) -> torch.Tensor:
        return torch.empty_like(hidden_states)

    direct_register_custom_op(
        op_name="sp_shared_tp_moe",
        op_func=_sp_shared_tp_moe,
        fake_impl=_sp_shared_tp_moe_fake,
    )

    moe_cls.__init__ = __init__
    moe_cls._sp_moe_partial = _sp_moe_partial
    moe_cls.forward = forward
    moe_cls._sp_shared_tp_patched = True


def register() -> None:
    if os.environ.get("VLLM_SP_SHARED_TP", "0") != "1":
        return
    _patch_nemotron_h()
