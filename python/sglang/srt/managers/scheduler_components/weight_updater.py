from __future__ import annotations

import logging
import time
import traceback
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
)
from urllib.parse import urlparse

import msgspec
import torch

from sglang.srt.connector.utils import parse_model_name
from sglang.srt.constants import (
    GPU_MEMORY_ALL_TYPES,
    GPU_MEMORY_TYPE_CUDA_GRAPH,
    GPU_MEMORY_TYPE_KV_CACHE,
    GPU_MEMORY_TYPE_WEIGHTS,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.distributed.communication_op import (
    control_request_all_gather_object,
    control_request_barrier,
)
from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqInput,
    BeginWeightUpdateReqOutput,
    ChecksumInfo,
    CheckWeightsReqInput,
    CheckWeightsReqOutput,
    DestroyWeightsUpdateGroupReqInput,
    DestroyWeightsUpdateGroupReqOutput,
    EndWeightUpdateReqInput,
    EndWeightUpdateReqOutput,
    GetWeightsByNameReqInput,
    GetWeightsByNameReqOutput,
    InitWeightsUpdateGroupReqInput,
    InitWeightsUpdateGroupReqOutput,
    PluginWeightUpdateReqInput,
    PluginWeightUpdateReqOutput,
    ReleaseMemoryOccupationReqInput,
    ReleaseMemoryOccupationReqOutput,
    ResumeMemoryOccupationReqInput,
    ResumeMemoryOccupationReqOutput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromDiskReqOutput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromDistributedReqOutput,
    UpdateWeightsFromIPCReqInput,
    UpdateWeightsFromIPCReqOutput,
    UpdateWeightsFromTensorReqInput,
    UpdateWeightsFromTensorReqOutput,
)
from sglang.srt.managers.scheduler_components.request_list import (
    PD_KINDS,
    ListKind,
    assert_empty,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    LocalSerializedTensor,
    _direct_weight_update_shape_mismatch_error,
    release_local_serialized_tensors,
    unwrap_local_serialized_tensors,
    validate_direct_weight_update,
    validate_flattened_bucket_payload,
    validate_named_tensor_entries,
    validate_serialized_tensor_copies,
)
from sglang.srt.model_executor.weight_checker import overall_checksum
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_model, get_parallel

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

# The SchedulerWeightUpdaterManager methods Engine.collective_rpc may call.
RPC_METHODS = ("save_remote_model", "save_sharded_model")


def _merge_checksum_payloads(role_payloads: List[Tuple[str, Dict]]) -> Dict:
    merged: Dict[str, str] = {}
    parallelism_infos = []
    for role, p in role_payloads:
        for name, chk in p["checksums"].items():
            # only draft roles are prefixed, so target keys stay stable
            key = name if role == "target" else f"{role}.{name}"
            if key in merged:
                raise ValueError(f"checksum key collision: {key}")
            merged[key] = chk
        parallelism_infos.append(p["parallelism_info"])
    return {
        "checksums": merged,
        "per_gpu_checksum": overall_checksum(merged),
        "parallelism_info": parallelism_infos,
    }


def _parse_runner_selector(selector: str) -> Set[str]:
    if selector == "all":
        return {"target", "draft"}
    if selector in ("target", "draft"):
        return {selector}
    raise ValueError(
        f"invalid selector {selector!r}; expected 'target', 'draft', or 'all'"
    )


class PluginWeightUpdateContext(msgspec.Struct, frozen=True):
    """What a platform weight transport sees on one TP rank."""

    # (role, model runner) of each runner the request selects: "target", then any "draft"
    # runners; read-only, except a transport that writes parameters itself
    runners: List[Tuple[str, ModelRunner]]
    tp_rank: int
    tp_size: int
    # per-rank storage kept across calls (e.g. registered receive buffers)
    state: Dict[str, Any]


class _WeightUpdateSession(msgspec.Struct, frozen=True):
    # recorded at begin so end finalizes the same runners
    selector: str
    loaded_weights: bool = False


class _PreparedTensorUpdate(msgspec.Struct, frozen=True):
    update_id: Optional[str]
    runners: List[Tuple[str, Any]]
    named_tensors: Any
    load_format: Optional[str]


def _not_paused() -> bool:
    return False


_FLUSH_REFUSED_MSG = (
    "Weights were updated, but the cache was not flushed because "
    "requests are still running or queued. Retract or finish "
    "them, then call /flush_cache."
)


@dataclass(kw_only=True, slots=True)
class SchedulerWeightUpdaterManager:
    tp_worker: Any
    draft_worker: Any
    memory_saver_adapter: Any
    flush_cache: Callable[..., bool]
    is_fully_idle: Callable[..., bool]
    is_paused: Callable[[], bool] = _not_paused
    scheduler: Optional[Any] = None
    metrics_collector: Optional[Any] = None
    offload_tags: set = field(default_factory=set)
    stashed_model_static_state: Any = None
    _session: Optional[_WeightUpdateSession] = None
    _prepared_tensor_update: Optional[_PreparedTensorUpdate] = None
    _active_tensor_update_id: Optional[str] = None
    _plugin_state: Dict[str, Any] = field(default_factory=dict)
    tp_cpu_group: Any = field(init=False)

    def __post_init__(self) -> None:
        self.tp_cpu_group = get_parallel().tp_group.cpu_group

    def has_active_tensor_transaction(self) -> bool:
        return (
            self._active_tensor_update_id is not None
            or self._prepared_tensor_update is not None
        )

    @contextmanager
    def _observe_weight_load(self, source: str) -> Iterator[None]:
        # Edge-trigger weight_load_duration_seconds at the end of each
        # update_weights_from_* call. Engine is paused during the update so
        # the periodic log_stats path can't carry this.
        # `source` distinguishes disk vs distributed vs tensor vs ipc.
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.metrics_collector is not None:
                self.metrics_collector.observe_weight_load(
                    time.perf_counter() - t0, source
                )

    def flush_cache_after_weight_update(
        self, recv_req, success: bool, message: str
    ) -> Tuple[bool, str]:
        """Flush the cache the old weights produced. A flush refused because
        requests are still running or queued fails the update call."""
        if recv_req.flush_cache and not self.flush_cache(
            empty_cache=recv_req.torch_empty_cache
        ):
            return False, (
                "Weights were updated, but the cache was not flushed because "
                "requests are still running or queued. Retract or finish them, "
                "then call /flush_cache."
            )
        return success, message

    def record_weight_version_after_update(self, weight_version: Optional[str]) -> None:
        self.scheduler.record_weight_version_change(new_version=weight_version)

    def update_weights_from_disk(self, recv_req: UpdateWeightFromDiskReqInput):
        """In-place update of the weights from disk."""
        with self._observe_weight_load("disk"):
            self.scheduler.wait_for_launched_forward()
            success, message = True, "Succeeded to update model weights."
            target_updated = False
            for role, runner in self._select_runners():
                success, message = runner.weight_updater.update_weights_from_disk(
                    recv_req.model_path,
                    recv_req.load_format,
                    recapture_cuda_graph=recv_req.recapture_cuda_graph,
                )
                if not success:
                    break
                target_updated |= role == "target"
            if success:
                self.record_weight_version_after_update(recv_req.weight_version)
            # the served weights changed even if a draft runner failed afterwards
            if target_updated:
                success, message = self.flush_cache_after_weight_update(
                    recv_req, success, message
                )
            if not success:
                logger.error(message)
            return UpdateWeightFromDiskReqOutput(
                success=success, message=message, num_paused_requests=0
            )

    def init_weights_update_group(self, recv_req: InitWeightsUpdateGroupReqInput):
        """Initialize the online model parameter update group."""
        success, message = self.tp_worker.init_weights_update_group(recv_req)
        return InitWeightsUpdateGroupReqOutput(success=success, message=message)

    def destroy_weights_update_group(
        self,
        recv_req: DestroyWeightsUpdateGroupReqInput,
    ):
        """Destroy the online model parameter update group."""
        success, message = self.tp_worker.destroy_weights_update_group(recv_req)
        return DestroyWeightsUpdateGroupReqOutput(success=success, message=message)

    def _select_runners(self, selector: str = "all") -> List[Tuple[str, Any]]:
        roles = _parse_runner_selector(selector)
        runners: List[Tuple[str, Any]] = []
        if "target" in roles:
            runners += self.tp_worker.weight_update_runners()
        if "draft" in roles and self.draft_worker is not None:
            runners += self.draft_worker.weight_update_runners()
        return runners

    def update_weights_from_distributed(
        self,
        recv_req: UpdateWeightsFromDistributedReqInput,
    ) -> Tuple[bool, str]:
        """Update the online model parameter, fanning out to the selected runners."""
        if self._session is None:
            return UpdateWeightsFromDistributedReqOutput(
                success=False,
                message="update_weights_from_distributed must run between "
                "begin_weight_update() and end_weight_update()",
            )
        with self._observe_weight_load("distributed"):
            self.scheduler.wait_for_launched_forward()
            # only the target runner joined the update group; drafts load its receive
            target = self.tp_worker.model_runner.weight_updater
            try:
                weights = target.receive_weights_from_distributed(
                    names=recv_req.names,
                    dtypes=recv_req.dtypes,
                    shapes=recv_req.shapes,
                    group_name=recv_req.group_name,
                    load_format=recv_req.load_format,
                )
            except Exception as e:
                success, message = False, f"Failed to receive weights: {e}"
                logger.error(message)
            else:
                success, message = self._load_into_selected_runners(
                    weights, recv_req.selector
                )
            if success:
                self._session = msgspec.structs.replace(
                    self._session, loaded_weights=True
                )
                self.record_weight_version_after_update(recv_req.weight_version)
                success, message = self.flush_cache_after_weight_update(
                    recv_req, success, message
                )
            return UpdateWeightsFromDistributedReqOutput(
                success=success, message=message
            )

    def _load_into_selected_runners(
        self, weights: List[Tuple[str, torch.Tensor]], selector: str
    ) -> Tuple[bool, str]:
        """Load tensors the target runner received into every selected runner."""
        success, message = True, "Succeeded to update parameter online."
        for _, runner in self._select_runners(selector):
            success, message = runner.weight_updater.load_weights_from_distributed(
                weights
            )
            if not success:
                break
        return success, message

    def update_weights_from_tensor(self, recv_req: UpdateWeightsFromTensorReqInput):
        """Update the online model parameter from tensors on the selected runners."""
        if isinstance(recv_req, UpdateWeightsFromTensorReqInput):
            phase = recv_req.phase
            update_id = recv_req.update_id
        else:
            phase = "single"
            update_id = None

        if phase == "abort":
            return self._abort_tensor_weight_update(recv_req, update_id)
        with self._observe_weight_load("tensor"):
            if phase == "apply":
                return self._apply_tensor_weight_update(recv_req, update_id)
            return self._prepare_tensor_weight_update(
                recv_req, phase=phase, update_id=update_id
            )

    def _abort_tensor_weight_update(
        self, recv_req: UpdateWeightsFromTensorReqInput, update_id: Optional[str]
    ) -> UpdateWeightsFromTensorReqOutput:
        prepared = self._prepared_tensor_update
        if prepared is not None and (
            update_id is None or prepared.update_id == update_id
        ):
            self._prepared_tensor_update = None
            del prepared
        if self._active_tensor_update_id is not None and (
            update_id is None or self._active_tensor_update_id == update_id
        ):
            self._active_tensor_update_id = None
        if recv_req.serialized_named_tensors:
            selector_failed = False
            try:
                runners = self._select_runners(recv_req.selector)
            except Exception:
                runners = []
                selector_failed = True
            if runners or selector_failed:
                try:
                    named_tensors = self.tp_worker.deserialize_own_rank(
                        recv_req.serialized_named_tensors
                    )
                except Exception as e:
                    logger.warning(
                        "Failed to deserialize cancelled tensor payload during abort: %s",
                        e,
                    )
                else:
                    release_local_serialized_tensors(named_tensors)
                    del named_tensors
        control_request_barrier()
        return UpdateWeightsFromTensorReqOutput(success=True, message="Aborted")

    def _flush_cache_locally_if_all_idle(
        self, recv_req, success: bool, message: str
    ) -> Tuple[bool, str]:
        try:
            can_flush = bool(self.is_fully_idle(ignore_waiting=self.is_paused()))
        except Exception as e:
            can_flush = False
            logger.error("is_fully_idle failed: %s", e)
        if not all(control_request_all_gather_object(can_flush)):
            return False, _FLUSH_REFUSED_MSG
        try:
            flushed, flush_msg = self.flush_cache_after_weight_update(
                recv_req, success, message
            )
            local_error = None if flushed else flush_msg
        except Exception as e:
            local_error = str(e)
        flush_errors = [
            e for e in control_request_all_gather_object(local_error) if e is not None
        ]
        if flush_errors:
            return False, " | ".join(dict.fromkeys(flush_errors))
        return success, message

    def _prepare_tensor_weight_update(
        self,
        recv_req: UpdateWeightsFromTensorReqInput,
        *,
        phase: str,
        update_id: Optional[str],
    ) -> UpdateWeightsFromTensorReqOutput:
        local_errors: List[str] = []
        runners: List[Tuple[str, Any]] = []
        selector_failed = False
        named_tensors = None
        decoded = False

        if phase not in ("single", "prepare"):
            local_errors.append(f"Unknown update_weights_from_tensor phase: {phase!r}")
        if phase == "prepare":
            if self.has_active_tensor_transaction():
                local_errors.append(
                    "update_weights_from_tensor prepare already has a pending transaction"
                )
            elif update_id is not None:
                self._active_tensor_update_id = update_id
        if self._session is None:
            local_errors.append(
                "update_weights_from_tensor must run between "
                "begin_weight_update() and end_weight_update()"
            )
        expected_payloads = get_parallel().tp_size * get_parallel().pp_size
        actual_payloads = len(recv_req.serialized_named_tensors)
        if actual_payloads != expected_payloads:
            local_errors.append(
                "serialized_named_tensors must hold one payload per engine rank "
                f"(tp_size * pp_size = {expected_payloads}), got {actual_payloads}"
            )

        try:
            runners = self._select_runners(recv_req.selector)
        except Exception as e:
            selector_failed = True
            local_errors.append(str(e))

        if not local_errors or (
            recv_req.serialized_named_tensors and (runners or selector_failed)
        ):
            try:
                named_tensors = self.tp_worker.deserialize_own_rank(
                    recv_req.serialized_named_tensors
                )
                decoded = True
            except Exception as e:
                if not local_errors:
                    local_errors.append(f"deserialize: {e}")

        if not local_errors and decoded and named_tensors is None and runners:
            local_errors.append(
                "update_weights_from_tensor payload deserialized to None"
            )

        if not local_errors and named_tensors is not None and runners:
            if recv_req.load_format == "flattened_bucket":
                structure_error = validate_flattened_bucket_payload(named_tensors)
            else:
                structure_error = validate_named_tensor_entries(
                    named_tensors, direct=recv_req.load_format == "direct"
                )
            if structure_error is not None:
                local_errors.append(structure_error)

        if not local_errors and named_tensors is not None:
            for role, runner in runners:
                try:
                    error = runner.weight_updater.load_rejection(
                        "update_weights_from_tensor"
                    )
                    if error is None and recv_req.load_format == "direct":
                        error = validate_direct_weight_update(
                            runner.weight_updater.get_model(), named_tensors
                        )
                    elif error is None and recv_req.load_format != "flattened_bucket":
                        error = validate_serialized_tensor_copies(named_tensors)
                except Exception as e:
                    error = str(e)
                if error is not None:
                    local_errors.append(f"{role}: {error}")

        released_by_unwrap = False
        if named_tensors is not None and recv_req.load_format != "flattened_bucket":
            if not local_errors and runners:
                had_serialized = any(
                    isinstance(t, LocalSerializedTensor) for _, t in named_tensors
                )
                released_by_unwrap = True
                try:
                    named_tensors = unwrap_local_serialized_tensors(
                        named_tensors, device=self.tp_worker.model_runner.device
                    )
                except Exception as e:
                    local_errors.append(f"unwrap: {e}")
                else:
                    if had_serialized and recv_req.load_format == "direct":
                        for role, runner in runners:
                            try:
                                error = _direct_weight_update_shape_mismatch_error(
                                    dict(
                                        runner.weight_updater.get_model().named_parameters()
                                    ),
                                    named_tensors,
                                )
                            except Exception as e:
                                error = str(e)
                            if error is not None:
                                local_errors.append(f"{role}: {error}")

        local_error = " | ".join(dict.fromkeys(local_errors)) or None
        group_errors = [
            e for e in control_request_all_gather_object(local_error) if e is not None
        ]
        if group_errors:
            if (
                named_tensors is not None
                and not released_by_unwrap
                and (runners or selector_failed)
            ):
                release_local_serialized_tensors(named_tensors)
            del named_tensors
            message = " | ".join(dict.fromkeys(group_errors))
            logger.error(message)
            control_request_barrier()
            return UpdateWeightsFromTensorReqOutput(success=False, message=message)

        self._prepared_tensor_update = _PreparedTensorUpdate(
            update_id=update_id,
            runners=runners,
            named_tensors=named_tensors,
            load_format=recv_req.load_format,
        )
        del named_tensors
        if phase == "prepare":
            control_request_barrier()
            return UpdateWeightsFromTensorReqOutput(success=True, message="Success")
        return self._apply_tensor_weight_update(recv_req, update_id)

    def _apply_tensor_weight_update(
        self,
        recv_req: UpdateWeightsFromTensorReqInput,
        update_id: Optional[str],
    ) -> UpdateWeightsFromTensorReqOutput:
        local_error: Optional[str] = None
        any_runner_mutated = False
        prepared = self._prepared_tensor_update

        if self._session is None:
            local_error = (
                "update_weights_from_tensor must run between "
                "begin_weight_update() and end_weight_update()"
            )
            if prepared is not None and (
                update_id is None or prepared.update_id == update_id
            ):
                self._prepared_tensor_update = None
            if self._active_tensor_update_id is not None and (
                update_id is None or self._active_tensor_update_id == update_id
            ):
                self._active_tensor_update_id = None
            del prepared
        elif prepared is None or prepared.update_id != update_id:
            if (
                prepared is None
                and update_id is not None
                and self._active_tensor_update_id == update_id
            ):
                self._active_tensor_update_id = None
            local_error = (
                "update_weights_from_tensor apply has no matching prepared batch"
            )
            del prepared
        else:
            self._prepared_tensor_update = None
            if self._active_tensor_update_id == update_id:
                self._active_tensor_update_id = None
            runners = prepared.runners
            named_tensors = prepared.named_tensors
            load_format = prepared.load_format
            del prepared
            try:
                self.scheduler.wait_for_launched_forward()
            except Exception as e:
                local_error = f"wait_for_launched_forward: {e}"
            else:
                for _, runner in runners:
                    if load_format != "direct":
                        any_runner_mutated = True
                    try:
                        ok, msg = runner.weight_updater.update_weights_from_tensor(
                            named_tensors=named_tensors,
                            load_format=load_format,
                        )
                    except Exception as e:
                        ok, msg = False, str(e)
                    if ok:
                        any_runner_mutated = True
                    else:
                        local_error = msg
                        break
            # Dropped before the flush, so torch_empty_cache can return their blocks.
            del named_tensors

        if any_runner_mutated and self._session is not None:
            self._session = msgspec.structs.replace(self._session, loaded_weights=True)

        load_errors = [
            e for e in control_request_all_gather_object(local_error) if e is not None
        ]
        if load_errors:
            success, message = False, " | ".join(dict.fromkeys(load_errors))
        else:
            success, message = True, "Success"
            if self._session is not None:
                self._session = msgspec.structs.replace(
                    self._session, loaded_weights=True
                )
            self.record_weight_version_after_update(recv_req.weight_version)
            if recv_req.flush_cache:
                success, message = self._flush_cache_locally_if_all_idle(
                    recv_req, success, message
                )

        if not success:
            logger.error(message)
        control_request_barrier()
        return UpdateWeightsFromTensorReqOutput(success=success, message=message)

    def update_weights_from_ipc(self, recv_req: UpdateWeightsFromIPCReqInput):
        """Update the online model parameter from IPC for checkpoint-engine integration."""
        with self._observe_weight_load("ipc"):
            self.scheduler.wait_for_launched_forward()
            success, message = True, "Succeeded to update model weights."
            target_updated = False
            for role, runner in self._select_runners():
                success, message = runner.weight_updater.update_weights_from_ipc(
                    recv_req
                )
                if not success:
                    break
                target_updated |= role == "target"
            if success:
                self.record_weight_version_after_update(recv_req.weight_version)
            # the served weights changed even if a draft runner failed afterwards
            if target_updated:
                success, message = self.flush_cache_after_weight_update(
                    recv_req, success, message
                )
            if not success:
                logger.error(message)
            control_request_barrier()
            return UpdateWeightsFromIPCReqOutput(success=success, message=message)

    def get_weights_by_name(self, recv_req: GetWeightsByNameReqInput):
        parameter = self.tp_worker.get_weights_by_name(recv_req)
        return GetWeightsByNameReqOutput(parameter=parameter)

    def _assert_weight_cache_inactive(self, op: str) -> None:
        """Reject freeing/restoring model weights while the CUDA IPC weight
        cache is active: the weights are shared with the daemon via CUDA IPC, so
        freeing them would leave the daemon and every peer pointing at released
        memory.
        """
        mode = get_model().weight_cache_mode
        if mode != "off":
            raise RuntimeError(
                f"[weight_cache] {op} of model weights is not supported while the "
                f"weight cache is active (--weight-cache-mode {mode}): the weights "
                f"are shared with the daemon via CUDA IPC, so freeing them would "
                f"corrupt the daemon's master copy and every co-attached engine. "
                f"Restart with --weight-cache-mode off to use this operation."
            )

    def begin_weight_update(self, recv_req: BeginWeightUpdateReqInput):
        """Open the session: restore in-place-packed weights on the selected runners."""
        if self._session is not None:
            return BeginWeightUpdateReqOutput(
                success=False,
                message="a weight-update session is already open; "
                "call end_weight_update() first",
            )
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        runners = self._select_runners(recv_req.selector)
        # Restoring packed weights already mutates storage. Check every runner
        # before touching any of them, including sessions used by P2P/RDMA
        # writers which bypass update_weights_from_tensor/distributed.
        for _, runner in runners:
            error = _unsupported_derived_weight_cache_error(
                runner.weight_updater.get_model()
            )
            if error is not None:
                return BeginWeightUpdateReqOutput(success=False, message=error)
        self.scheduler.wait_for_launched_forward()
        self._prepared_tensor_update = None
        for _, runner in runners:
            runner.weight_updater.begin_weight_update()
        self._session = _WeightUpdateSession(selector=recv_req.selector)
        control_request_barrier()
        return BeginWeightUpdateReqOutput(success=True, message="Success")

    def end_weight_update(self, recv_req: EndWeightUpdateReqInput):
        """Finalize the runners begin opened; post_load_weights only if no load ran (P2P/RDMA)."""
        if self.has_active_tensor_transaction():
            return EndWeightUpdateReqOutput(
                success=False,
                message="a tensor weight update is in progress; finish or abort it before end_weight_update()",
            )
        if self._session is None:
            return EndWeightUpdateReqOutput(
                success=False,
                message="no weight-update session is open; call begin_weight_update() first",
            )
        run_post_load = not self._session.loaded_weights
        self.scheduler.wait_for_launched_forward()
        errors = []
        for role, runner in self._select_runners(self._session.selector):
            error = runner.weight_updater.end_weight_update(run_post_load=run_post_load)
            if error is not None:
                errors.append(f"{role}: {error}")
        self._session = None
        error = " | ".join(errors) or None
        if error is not None:
            logger.error(error)
        # each group's replying rank must carry the outcome of every rank in its group
        group_errors = [
            e for e in control_request_all_gather_object(error) if e is not None
        ]
        return EndWeightUpdateReqOutput(
            success=not group_errors,
            message=" | ".join(dict.fromkeys(group_errors)) or "Success",
        )

    def plugin_weight_update(self, recv_req: PluginWeightUpdateReqInput):
        """Receive weights through a platform transport, then load them as update_weights_from_distributed does."""
        if self._session is None:
            return PluginWeightUpdateReqOutput(
                success=False,
                message="plugin_weight_update must run between "
                "begin_weight_update() and end_weight_update()",
            )
        handler = current_platform.get_weight_update_handlers().get(recv_req.handler)
        if handler is None:
            return PluginWeightUpdateReqOutput(
                success=False,
                message=f"this platform has no weight-update handler {recv_req.handler!r}",
            )
        runners = self._select_runners(recv_req.selector)
        # The load-side guards, before the transport runs: they are startup-determined and
        # rank-uniform, and a transport that writes parameters itself never reaches a load.
        for _, runner in runners:
            rejection = runner.weight_updater.load_rejection("plugin_weight_update")
            if rejection is not None:
                return PluginWeightUpdateReqOutput(success=False, message=rejection)
        context = PluginWeightUpdateContext(
            runners=runners,
            tp_rank=get_parallel().tp_rank,
            tp_size=get_parallel().tp_size,
            state=self._plugin_state,
        )
        with self._observe_weight_load("plugin"):
            self.scheduler.wait_for_launched_forward()
            try:
                weights = handler(context=context, payload=recv_req.payload)
                error = None
            except Exception as e:
                logger.exception("weight transport failed on this TP rank")
                weights, error = [], f"TP rank {context.tp_rank}: {e}"
            if error is None and weights:
                loaded, message = self._load_into_selected_runners(
                    weights, recv_req.selector
                )
                if not loaded:
                    error = f"TP rank {context.tp_rank}: {message}"
            # only TP rank 0 replies, so its reply must carry every rank's outcome
            success, message, counts = self._agree_across_tp_ranks(
                error=error, count=len(weights)
            )
            if success:
                if any(counts):
                    self._session = msgspec.structs.replace(
                        self._session, loaded_weights=True
                    )
                self.record_weight_version_after_update(recv_req.weight_version)
                success, message = self.flush_cache_after_weight_update(
                    recv_req, success, message
                )
            else:
                # each rank loads before the gather, so the ranks that did not fail already have
                message += "; the other TP ranks have loaded the bucket, redo it or retire the engine"
            return PluginWeightUpdateReqOutput(
                success=success,
                message=message,
                received_tensor_counts=counts if success else [],
            )

    def _agree_across_tp_ranks(
        self, *, error: Optional[str], count: int
    ) -> Tuple[bool, str, List[int]]:
        """Every rank reaches this gather, so one rank's failure fails all of them."""
        outcomes: List[Tuple[int, Optional[str]]] = [(0, None)] * get_parallel().tp_size
        torch.distributed.all_gather_object(
            outcomes, (count, error), group=self.tp_cpu_group
        )
        # an error several ranks hit (the same missing half, say) shows once
        errors = list(
            dict.fromkeys(error for _, error in outcomes if error is not None)
        )
        return (
            not errors,
            " | ".join(errors) or "Success",
            [count for count, _ in outcomes],
        )

    def release_memory_occupation(self, recv_req: ReleaseMemoryOccupationReqInput):
        scheduler = self.scheduler
        has_tx = self.has_active_tensor_transaction()
        can_release = (not has_tx) and self.is_fully_idle(
            ignore_waiting=scheduler is not None and scheduler.pause_state.paused
        )
        # A rank refusing alone would leave its peers in the barriers below.
        if not all(control_request_all_gather_object(can_release)):
            return ReleaseMemoryOccupationReqOutput(
                success=False,
                message=(
                    "cannot release memory occupation while a tensor weight update is in progress"
                    if has_tx
                    else "Memory was not released because requests are still "
                    "running or queued. Finish them, or pause generation in retract "
                    "mode, then retry."
                ),
            )

        tags = recv_req.tags

        if tags is None or len(tags) == 0:
            tags = GPU_MEMORY_ALL_TYPES

        # Only tags not yet released; each is recorded once its own release succeeds.
        tags = set(tags) - self.offload_tags

        if GPU_MEMORY_TYPE_KV_CACHE in tags:
            if scheduler is not None:
                # Held requests keep no KV and wait out the release.
                assert_empty(scheduler.request_lists(), PD_KINDS - {ListKind.PD_HELD})
                if scheduler.disaggregation_mode == DisaggregationMode.DECODE:
                    queue = getattr(scheduler, "disagg_decode_prealloc_queue", None)
                    if queue is not None:
                        queue.release_memory_occupation()
                elif scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
                    queue = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
                    if queue is not None:
                        queue.release_memory_occupation()
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_KV_CACHE)
            # Cannot be refused: its idle gate is the check at the top.
            self.flush_cache()
            self.offload_tags.add(GPU_MEMORY_TYPE_KV_CACHE)

        if GPU_MEMORY_TYPE_WEIGHTS in tags:
            self._assert_weight_cache_inactive("release_memory_occupation")
            self.stashed_model_static_state = _export_static_state(
                self.tp_worker.model_runner.model
            )
            control_request_barrier()
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_WEIGHTS)
            self.offload_tags.add(GPU_MEMORY_TYPE_WEIGHTS)

        if GPU_MEMORY_TYPE_CUDA_GRAPH in tags:
            self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_CUDA_GRAPH)
            self.offload_tags.add(GPU_MEMORY_TYPE_CUDA_GRAPH)

        torch.get_device_module().synchronize()
        # The verdict leaves on return; every peer that received the request must have released by then.
        control_request_barrier()

        return ReleaseMemoryOccupationReqOutput(success=True, message="Success")

    def resume_memory_occupation(self, recv_req: ResumeMemoryOccupationReqInput):
        tags = recv_req.tags

        if tags is None or len(tags) == 0:
            tags = GPU_MEMORY_ALL_TYPES

        # Only released tags; each is cleared once its own resume succeeds.
        tags = self.offload_tags.intersection(tags)

        if GPU_MEMORY_TYPE_CUDA_GRAPH in tags:
            self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_CUDA_GRAPH)
            self.offload_tags.discard(GPU_MEMORY_TYPE_CUDA_GRAPH)

        if GPU_MEMORY_TYPE_WEIGHTS in tags:
            self._assert_weight_cache_inactive("resume_memory_occupation")
            self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_WEIGHTS)
            control_request_barrier()
            _import_static_state(
                self.tp_worker.model_runner.model,
                self.stashed_model_static_state,
            )
            del self.stashed_model_static_state
            self.offload_tags.discard(GPU_MEMORY_TYPE_WEIGHTS)

        if GPU_MEMORY_TYPE_KV_CACHE in tags:
            self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_KV_CACHE)
            scheduler = self.scheduler
            if scheduler is not None:
                if scheduler.disaggregation_mode == DisaggregationMode.DECODE:
                    queue = getattr(scheduler, "disagg_decode_prealloc_queue", None)
                    if queue is not None:
                        queue.resume_memory_occupation()
                elif scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
                    queue = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
                    if queue is not None:
                        queue.resume_memory_occupation()
            self.offload_tags.discard(GPU_MEMORY_TYPE_KV_CACHE)

        return ResumeMemoryOccupationReqOutput()

    def check_weights(self, recv_req: CheckWeightsReqInput):
        try:
            role_payloads = []
            for role, runner in self._select_runners(recv_req.selector):
                p = runner.check_weights(
                    action=recv_req.action,
                    allow_quant_error=recv_req.allow_quant_error,
                    skip_tensor_list=recv_req.skip_tensor_list,
                    role=role,
                    names=recv_req.names,
                )
                if p is not None:
                    role_payloads.append((role, p))
            payload = _merge_checksum_payloads(role_payloads) if role_payloads else None

            if payload is not None:
                # One ChecksumInfo per rank, so the wire shape is a uniform List[ChecksumInfo].
                payload = [
                    msgspec.convert(p, ChecksumInfo)
                    for p in control_request_all_gather_object(payload)
                ]
            return CheckWeightsReqOutput(
                success=True, message="Success.", payload=payload
            )
        except Exception as e:
            logger.warning(f"check_weights see error: {e}")
            traceback.print_exc()
            return CheckWeightsReqOutput(success=False, message=f"{e}")

    def save_remote_model(self, params):
        url = params["url"]
        draft_url = params.get("draft_url", None)
        phase = params.get("_phase", "validate_and_write")
        if phase not in ("validate", "write", "validate_and_write"):
            raise ValueError(f"Unknown save_remote_model phase: {phase!r}")
        if self._session is not None or self.has_active_tensor_transaction():
            raise ValueError(
                "Cannot save_remote_model while a weight-update session or "
                "tensor weight update is active; finish it and call "
                "end_weight_update() first"
            )

        draft_runners = (
            self.draft_worker.weight_update_runners()
            if self.draft_worker is not None
            else []
        )
        if len(draft_runners) > 1:
            raise NotImplementedError(
                "save_remote_model does not support multiple draft runners "
                f"(got {len(draft_runners)})"
            )
        draft_runner = draft_runners[0][1] if draft_runners else None
        draft_layout = (
            self.draft_worker.draft_parallel_layout
            if draft_runner is not None
            else None
        )
        draft_tp_group = draft_layout.tp_group if draft_layout is not None else None
        skip_draft = draft_runner is None or (
            draft_tp_group is not None
            and get_parallel().tp_rank != draft_tp_group.rank_in_group
        )
        if draft_runner is not None:
            if draft_url is None:
                raise ValueError(
                    "draft_url must be provided when draft model is enabled"
                )
            if _remote_kv_namespace(url) == _remote_kv_namespace(draft_url):
                raise ValueError(
                    "url and draft_url must point to distinct remote KV namespaces"
                )
            from sglang.srt.speculative.spec_utils import (
                draft_pp_context,
                draft_tp_context,
            )

        skip = _is_later_dp_replica()
        if phase in ("validate", "validate_and_write"):
            error = None
            if not skip:
                parallel = get_parallel()
                target_pre_write_global = phase == "validate" or parallel.pp_rank == 0
                try:
                    self.tp_worker.model_runner.weight_exporter.validate_save_remote_model(
                        url, pre_write_global=target_pre_write_global
                    )
                    if not skip_draft:
                        from sglang.srt.model_loader.loader import RemoteModelLoader

                        RemoteModelLoader.check_distinct_save_targets(url, draft_url)
                        with (
                            draft_pp_context(),
                            draft_tp_context(draft_layout)
                            if draft_layout is not None
                            else nullcontext(),
                        ):
                            draft_runner.weight_exporter.validate_save_remote_model(
                                draft_url, pre_write_global=True
                            )
                except Exception as e:
                    error = str(e)

            errors = [
                e for e in control_request_all_gather_object(error) if e is not None
            ]
            if errors:
                raise ValueError("; ".join(dict.fromkeys(errors)))
            if phase == "validate":
                return

        if skip:
            return
        self.tp_worker.model_runner.weight_exporter.save_remote_model(
            url, _skip_prefix_check=True
        )
        if not skip_draft:
            with (
                draft_pp_context(),
                draft_tp_context(draft_layout)
                if draft_layout is not None
                else nullcontext(),
            ):
                draft_runner.weight_exporter.save_remote_model(
                    draft_url, _skip_prefix_check=True
                )

    def save_sharded_model(self, params):
        if _is_later_dp_replica():
            return
        self.tp_worker.model_runner.weight_exporter.save_sharded_model(
            path=params["path"],
            pattern=params["pattern"],
            max_size=params["max_size"],
        )


def _remote_kv_namespace(url: str) -> Tuple[str, str, Optional[int], str]:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "localhost").lower()
    if host in ("127.0.0.1", "::1"):
        host = "localhost"
    port = parsed.port
    if port is None and scheme == "redis":
        port = 6379
    return (scheme, host, port, parse_model_name(url))


def _is_later_dp_replica() -> bool:
    """A plain-DP replica after the first. Every replica holds the same weights
    under the same TP ranks, so only the first saves them; the others would
    write the same files."""
    parallel = get_parallel()
    return (
        parallel.num_dp_ranks > 1
        and not parallel.attn_dp_enabled
        and bool(parallel.dp_rank)
    )


def _export_static_state(model):
    return dict(
        buffers=[
            (name, buffer.detach().clone()) for name, buffer in model.named_buffers()
        ]
    )


def _import_static_state(model, static_params):
    with torch.inference_mode():
        self_named_buffers = dict(model.named_buffers())
        for name, tensor in static_params["buffers"]:
            self_named_buffers[name][...] = tensor
