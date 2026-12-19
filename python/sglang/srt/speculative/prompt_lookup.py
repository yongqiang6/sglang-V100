"""Experimental prompt lookup for greedy Qwen MTP.

Only draft proposals change. The existing target verifier, state commit and
draft extend remain authoritative. CPU history comes from verified GPU outputs,
not the scheduler's potentially one-round-old overlap snapshot.

Each tracked request keeps its own suffix index; a batch proposes per row so
rows that hit can replace their draft tokens while the others keep MTP drafts.
"""

import logging

import torch

logger = logging.getLogger(__name__)


class PromptSuffixIndex:
    def __init__(self, prompt, width=3, match_length=8):
        self.width = width
        self.match_length = match_length
        self.continuations = {}
        for end in range(match_length, len(prompt) - width + 1):
            self.continuations[tuple(prompt[end - match_length : end])] = tuple(
                prompt[end : end + width]
            )
        self.suffix = list(prompt[-match_length:])

    def accept(self, tokens):
        self.suffix = (self.suffix + list(tokens))[-self.match_length :]

    def propose(self):
        return self.continuations.get(tuple(self.suffix))


class _PromptLookupState:
    __slots__ = ("request", "index", "attempt_ct", "hit_ct")

    def __init__(self, request, index):
        self.request = request
        self.index = index
        self.attempt_ct = 0
        self.hit_ct = 0


class GreedyPromptLookup:
    def __init__(self, width, device):
        self.width = width
        self.device = device
        self.states = {}
        self.pending = None
        self.cpu_tokens = None
        self.cpu_lengths = None

    def _drain(self):
        if self.pending is None:
            return
        event, cpu_tokens, cpu_lengths, rows, *sources = self.pending
        event.synchronize()
        lengths = cpu_lengths.tolist()
        tokens = cpu_tokens.tolist()
        self.pending = None
        for row, req in enumerate(rows):
            state = self.states.get(id(req))
            if state is None:
                continue
            count = int(lengths[row])
            if not 1 <= count <= self.width + 1:
                raise RuntimeError(
                    f"Invalid prompt-lookup acceptance count: {count}"
                )
            state.index.accept(tokens[row][:count])

    def _remove_state(self, req):
        self._remove_state_by_id(id(req))

    def _drop_finished(self):
        finished = [
            req_id for req_id, state in self.states.items() if state.request.finished()
        ]
        for req_id in finished:
            self._remove_state_by_id(req_id)

    def _remove_state_by_id(self, req_id):
        state = self.states.pop(req_id, None)
        if state is not None:
            logger.info(
                "Prompt lookup: %s, hits=%d, rounds=%d",
                state.request.rid,
                state.hit_ct,
                state.attempt_ct,
            )

    def _opted_out(self, req):
        custom = req.sampling_params.custom_params
        return isinstance(custom, dict) and custom.get("prompt_lookup") is False

    def reset(self):
        self._drain()
        for req_id in list(self.states):
            self._remove_state_by_id(req_id)

    def discard(self, reqs):
        """Drop lookup state for requests that are (re)entering prefill."""
        self._drain()
        for req in reqs:
            self._remove_state(req)

    def draft(self, batch, bonus_tokens):
        self._drain()
        self._drop_finished()
        if (
            batch.forward_mode.is_idle()
            or not batch.reqs
            or not batch.sampling_info.is_all_greedy
            or batch.has_grammar
        ):
            return None
        reqs = list(batch.reqs)
        proposals = [None] * len(reqs)
        new_rows = []
        for row, req in enumerate(reqs):
            if (
                req.finished()
                or req.multimodal_inputs is not None
                or self._opted_out(req)
            ):
                self._remove_state(req)
                continue
            if id(req) not in self.states:
                new_rows.append(row)
        if new_rows:
            bonus_flat = bonus_tokens.reshape(-1).cpu().tolist()
            for row in new_rows:
                req = reqs[row]
                state = _PromptLookupState(
                    req, PromptSuffixIndex(req.origin_input_ids, self.width)
                )
                state.index.accept([int(bonus_flat[row])])
                self.states[id(req)] = state
        any_hit = False
        for row, req in enumerate(reqs):
            state = self.states.get(id(req))
            if state is None:
                continue
            state.attempt_ct += 1
            proposal = state.index.propose()
            if proposal is None:
                continue
            state.hit_ct += 1
            proposals[row] = proposal
            any_hit = True
        return proposals if any_hit else None

    def observe(self, batch, accept_tokens, accept_lens):
        self._drain()
        rows = list(batch.reqs)
        if not rows or not any(id(req) in self.states for req in rows):
            return
        num_rows = min(len(rows), accept_tokens.shape[0])
        rows = rows[:num_rows]
        cols = accept_tokens.shape[1]
        if (
            self.cpu_tokens is None
            or tuple(self.cpu_tokens.shape) != (num_rows, cols)
            or tuple(self.cpu_lengths.shape) != (num_rows,)
        ):
            self.cpu_tokens = torch.empty(
                (num_rows, cols), dtype=torch.int32, pin_memory=True
            )
            self.cpu_lengths = torch.empty(
                (num_rows,), dtype=torch.int32, pin_memory=True
            )
        self.cpu_tokens.copy_(accept_tokens[:num_rows], non_blocking=True)
        self.cpu_lengths.copy_(accept_lens[:num_rows], non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        # Keep copy sources alive until the event has completed.
        self.pending = (
            event,
            self.cpu_tokens,
            self.cpu_lengths,
            rows,
            accept_tokens,
            accept_lens,
        )
