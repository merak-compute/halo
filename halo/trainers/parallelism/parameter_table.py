"""A model's parameters without the walk. (From the fleet's j000171, agent-0.)"""

# ``Module.parameters()`` visits every module of the tree and hashes every parameter on each call. A training step asks
# for them in ``zero_grad``: on Gemma 4 26B-A4B (749 modules, 981 parameters) about 2 ms of a host-bound optimizer
# phase. :class:`ParameterTable` keeps the walk's result with the slots it read, and before handing it out again checks
# that every module still has as many parameter and child slots and that every slot still holds the object it held,
# which costs a tenth of the walk. A tree that changed (an adapter added, a tensor re-registered, FSDP2's sharded and
# unsharded parameters swapped) fails the check and is walked again.

from __future__ import annotations

import torch.nn as nn


class ParameterTable:
    """``list(model.parameters())``, kept while the module tree holds the same objects in the same slots."""

    def __init__(self, model: nn.Module):
        self.model = model
        self._modules: list[tuple[nn.Module, int, int]] = []
        self._slots: list[tuple[dict, str, object]] = []
        self._parameters: list[nn.Parameter] | None = None

    def _walk(self) -> None:
        modules, slots, parameters, seen = [], [], [], set()
        for module in self.model.modules():
            held = module._parameters
            modules.append((module, len(held), len(module._modules)))
            for name, parameter in held.items():
                slots.append((held, name, parameter))
                # As ``named_parameters`` yields them: each object once, at its first slot.
                if parameter is not None and id(parameter) not in seen:
                    seen.add(id(parameter))
                    parameters.append(parameter)
        self._modules, self._slots, self._parameters = modules, slots, parameters

    def _still_holds(self) -> bool:
        for module, n_parameters, n_children in self._modules:
            if len(module._parameters) != n_parameters or len(module._modules) != n_children:
                return False
        for held, name, parameter in self._slots:
            if held.get(name) is not parameter:
                return False
        return True

    def parameters(self) -> list[nn.Parameter]:
        """The model's parameters in ``Module.parameters()`` order. The caller must not keep or change the list."""
        if self._parameters is None or not self._still_holds():
            self._walk()
        return self._parameters

    def zero_grad(self, set_to_none: bool = True) -> None:
        """``Module.zero_grad`` for the default ``set_to_none``; any other call goes to the module's own."""
        if not set_to_none:
            nn.Module.zero_grad(self.model, set_to_none=False)
            return
        for parameter in self.parameters():
            if parameter.grad is not None:
                parameter.grad = None
