"""Isolated multi-session batched inference server for FirstLight_CR V4 policies.

Executed ONLY as a child subprocess with `cwd=<FirstLight_CR>` and `PYTHONPATH=<FirstLight_CR>`
so zero FirstLight_CR modules are ever imported inside RoyaleEngine processes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import torch
from native_runner.contracts import EpisodeConfigV1, ObservationV1
from native_runner.training.v4.decoding import decode_action_sequence_v4
from native_runner.training.v4.expert import FIRST_POLICY_DECISION_TICK
from native_runner.training.v4.factory import build_episode_tensorizer_v4
from native_runner.training.v4.policy_session import load_policy_v4
from native_runner.training.v4.tensors import (
    RecurrentPolicyStateV4,
    UniversalSemanticBatchV4,
    concatenate_padded_tensor_records,
    concatenate_tensor_records,
)


@dataclass
class _SessionSlot:
    tensorizer: Any
    state: RecurrentPolicyStateV4
    first_decision: bool = True

    @property
    def actor_owner(self) -> int:
        return int(self.tensorizer.actor_owner)

    def end(self) -> None:
        self.tensorizer.end_episode()


class BatchedPolicyService:
    """Hosts one loaded V4 model and multiplexes multiple concurrent episode sessions."""

    def __init__(
        self,
        loaded: Any,
        *,
        device: str = "cpu",
        sample: bool = False,
        fp16: bool = False,
    ) -> None:
        self.loaded = loaded
        self.device = torch.device(device)
        self.sample = bool(sample)
        self.fp16 = bool(fp16 and self.device.type == "cuda")
        self.sessions: dict[str, _SessionSlot] = {}

    def end_session(self, session_id: str) -> None:
        slot = self.sessions.pop(session_id, None)
        if slot is not None:
            slot.end()

    def end_all(self) -> None:
        for sid in list(self.sessions):
            self.end_session(sid)

    def _start_session(self, request: dict[str, Any]) -> dict[str, Any]:
        sid = str(request.get("session_id", "default"))
        self.end_session(sid)
        episode = EpisodeConfigV1.from_mapping(request["episode"])
        observation = ObservationV1.from_mapping(request["observation"])
        tensorizer = build_episode_tensorizer_v4(episode, actor_owner=observation.owner)
        tensorizer.start_episode(
            observation,
            initial_elixir={int(k): float(v) for k, v in request["initial_elixir"].items()},
        )
        state = self.loaded.model.initial_state(1, device=self.device)
        self.sessions[sid] = _SessionSlot(tensorizer=tensorizer, state=state, first_decision=True)
        return {
            "ok": True,
            "session_id": sid,
            "checkpoint_id": self.loaded.checkpoint_id,
            "checkpoint_sha256": self.loaded.checkpoint_sha256,
        }

    def _act_batch(
        self,
        items: list[dict[str, Any]],
        *,
        sample_override: bool | None = None,
    ) -> dict[str, Any]:
        started_ns = time.perf_counter_ns()
        use_sample = self.sample if sample_override is None else bool(sample_override)
        results_by_idx: list[dict[str, Any] | None] = [None] * len(items)
        act_indices: list[int] = []
        act_slots: list[_SessionSlot] = []
        act_obs: list[ObservationV1] = []
        host_batches: list[UniversalSemanticBatchV4] = []
        states: list[RecurrentPolicyStateV4] = []
        first_flags: list[bool] = []

        for idx, item in enumerate(items):
            sid = str(item.get("session_id", "default"))
            slot = self.sessions.get(sid)
            if slot is None:
                raise ValueError(f"session {sid!r} is not started")
            obs = ObservationV1.from_mapping(item["observation"])
            if obs.owner != slot.actor_owner:
                raise ValueError(f"observation owner mismatch for session {sid!r}")
            mode = str(item.get("mode", "act"))
            if mode == "observe" or obs.tick < FIRST_POLICY_DECISION_TICK:
                slot.tensorizer.tensorize(obs, validate=False)
                results_by_idx[idx] = {
                    "session_id": sid,
                    "tick": obs.tick,
                    "actions": [],
                }
            else:
                host_batch = slot.tensorizer.tensorize(obs, validate=False)
                act_indices.append(idx)
                act_slots.append(slot)
                act_obs.append(obs)
                host_batches.append(host_batch)
                states.append(slot.state)
                first_flags.append(slot.first_decision)

        if act_indices:
            combined_host = concatenate_padded_tensor_records(tuple(host_batches))
            combined_state = concatenate_tensor_records(tuple(states))
            model_batch = combined_host.to_model_input(self.device)
            ep_start = torch.tensor(first_flags, dtype=torch.bool, device=self.device)

            with torch.inference_mode():
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.fp16,
                ):
                    if use_sample:
                        output = self.loaded.model.sample_for_ppo_rollout(
                            model_batch, combined_state, episode_start=ep_start, validate=False
                        )
                    else:
                        output = self.loaded.model.act(
                            model_batch, combined_state, episode_start=ep_start, validate=False
                        )

            next_hidden = output.next_state.hidden
            next_cell = output.next_state.cell
            for row, orig_idx in enumerate(act_indices):
                slot = act_slots[row]
                obs = act_obs[row]
                sid = str(items[orig_idx].get("session_id", "default"))
                decoded = decode_action_sequence_v4(
                    output.actions,
                    combined_host.candidates,
                    row=row,
                    observation=obs,
                    catalog=slot.tensorizer.catalog,
                    deck=slot.tensorizer.deck,
                    card_costs=slot.tensorizer.card_costs,
                    ability_id_by_vocab_id=slot.tensorizer.ability_id_by_vocab_id,
                    horizontal_mirror=slot.tensorizer.perspective.horizontal_mirror,
                    hand_slot_permutation=slot.tensorizer.perspective.hand_slot_permutation,
                    config=slot.tensorizer.config,
                    base_latency_ticks=1,
                    base_latency_ms=0.0,
                    validate=False,
                )
                slot.tensorizer.record_action(
                    output.actions, combined_host, row=row, validate=False
                )
                slot.state = RecurrentPolicyStateV4(
                    hidden=next_hidden[row : row + 1].detach().float().clone(),
                    cell=next_cell[row : row + 1].detach().float().clone(),
                )
                slot.first_decision = False
                results_by_idx[orig_idx] = {
                    "session_id": sid,
                    "tick": obs.tick,
                    "actions": [a.to_dict() for a in decoded.actions],
                }

        if self.device.type == "cuda" and act_indices:
            torch.cuda.synchronize(self.device)
        infer_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
        return {
            "ok": True,
            "results": results_by_idx,
            "inference_ms": infer_ms,
        }

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request["op"]
        if op == "ping":
            return {
                "ok": True,
                "device": str(self.device),
                "checkpoint_id": self.loaded.checkpoint_id,
            }
        if op == "start":
            return self._start_session(request)
        if op == "end":
            sid = request.get("session_id")
            if sid is None:
                self.end_all()
            else:
                self.end_session(str(sid))
            return {"ok": True}
        if op in ("act_batch", "step_batch"):
            req_sample = request.get("sample")
            return self._act_batch(
                list(request.get("items") or ()),
                sample_override=(None if req_sample is None else bool(req_sample)),
            )
        if op in ("observe", "act"):
            sid = str(request.get("session_id", "default"))
            batch_resp = self._act_batch(
                [{"session_id": sid, "observation": request["observation"], "mode": op}]
            )
            res = batch_resp["results"][0]
            return {
                "ok": True,
                "tick": res["tick"],
                "actions": res["actions"],
                "inference_ms": batch_resp["inference_ms"],
            }
        raise ValueError(
            f"Unsupported op {op!r}; expected ping, start, end, act_batch, observe, or act"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--firstlight-dir", default=None)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args(argv)

    if args.firstlight_dir:
        os.chdir(args.firstlight_dir)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_device(0 if dev.index is None else dev.index)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    loaded = load_policy_v4(args.checkpoint, device=args.device)
    service = BatchedPolicyService(
        loaded,
        device=args.device,
        sample=bool(args.sample),
        fp16=bool(args.fp16),
    )
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                result = service.handle(json.loads(line))
            except (ValueError, TypeError, KeyError, RuntimeError) as error:
                result = {"ok": False, "error": str(error)}
            print(json.dumps(result), flush=True)
    finally:
        service.end_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
