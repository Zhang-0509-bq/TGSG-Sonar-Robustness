"""Observe or replace only the final four scales of a frozen M1 forward."""

from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from unittest.mock import patch

import numpy as np
import torch

from phase3.legacy import benchmark
from phase3.runtime import BATCH_SIZE

from .evidence import BANDS, require

LOGIT_ATOL = 1e-5
LOGIT_RTOL = 1e-5
GATE_ATOL = 1e-6
METRIC_ATOL = 1e-12


def array_digest(named):
    digest = sha256()
    for name, value in named:
        array = np.asarray(value)
        digest.update(f"{name}:{array.dtype.str}:{array.shape}\n".encode("utf-8"))
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def batch_digest(inputs):
    return array_digest((str(i), tensor.detach().cpu().numpy()) for i, tensor in enumerate(inputs))


def frozen_state(model, prepare):
    require(all(not item.training for item in model.modules()), "A model submodule is in training mode")
    params = list(model.named_parameters())
    require(all(not p.requires_grad and p.grad is None for _, p in params), "Unexpected trainable parameter or gradient")
    tensors = [("parameter/" + name, v) for name, v in params]
    tensors += [("buffer/" + name, v) for name, v in model.named_buffers()]
    for name, value in tensors:
        require(torch.isfinite(value).all().item(), f"Non-finite frozen tensor: {name}")
    state = array_digest((name, v.detach().cpu().numpy()) for name, v in tensors)
    stats = [prepare.mean, prepare.std, *prepare.descriptor_moments]
    require(all(np.isfinite(value).all() for value in stats), "Non-finite source normalization statistics")
    return dict(model_and_buffers_sha256=state,
                normalization_sha256=array_digest((str(i), value) for i, value in enumerate(stats)))


@dataclass(frozen=True)
class CleanGates:
    identity: tuple
    values: MappingProxyType

    @classmethod
    def capture(cls, identity, samples, gates):
        require(len(samples) == len(set(samples)) and gates.shape == (len(samples), len(BANDS)),
                "Unexpected clean gates or duplicate source sample IDs")
        by_sample = {}
        for sample, gate in zip(samples, gates):
            require(np.isfinite(gate).all() and ((0 < gate) & (gate < 2)).all(), "Invalid cached clean gate")
            gate = gate.copy()
            gate.setflags(write=False)
            by_sample[sample] = gate
        return cls(identity, MappingProxyType(by_sample))

    def select(self, identity, samples):
        require(self.identity == identity, "Clean gate came from a different checkpoint or source")
        require(len(samples) == len(set(samples)), "Duplicate sample in requested clean gate batch")
        try:
            return np.stack([self.values[sample] for sample in samples])
        except KeyError as exc:
            raise ValueError(f"Missing clean gate for {exc.args[0]}") from exc


def controlled_forward(model, inputs, replacement=None):
    """Use the ordinary classifier forward; a hook only observes the backbone input."""
    observed = []
    checked = []
    gate_method = model.gates
    had_instance_override = "gates" in vars(model)
    before = tuple(value.detach().clone() for value in inputs)

    def gate(*args, **kwargs):
        value = gate_method(*args, **kwargs) if replacement is None else replacement
        require(value.shape == (len(inputs[0]), len(BANDS)) and value.device == inputs[0].device
                and value.dtype == inputs[0].dtype, "Wrong final gate type, device, or shape")
        require(torch.isfinite(value).all().item() and ((0 < value) & (value < 2)).all().item(),
                "Non-finite or out-of-range gate output")
        observed.append(value.detach().clone())
        return value

    def check_scaled_input(_module, args):
        require(len(observed) == 1 and len(args) == 1, "Expected one final gate and one backbone input")
        expected = before[0] * observed[0][:, :, None, None]
        require(torch.equal(args[0], expected), "Backbone input differs from the expected broadcast-scaled coefficients")
        checked.append(True)

    handle = model.backbone.register_forward_pre_hook(check_scaled_input)
    try:
        with patch.object(model, "gates", gate):
            logits = model(*inputs)
    finally:
        handle.remove()
    require(("gates" in vars(model)) == had_instance_override and model.gates == gate_method,
            "Original gate method was not restored")
    require(len(observed) == len(checked) == 1, "Expected exactly one gate and one backbone call")
    require(all(torch.equal(original, actual) for original, actual in zip(before, inputs)),
            "Model mutated shared input tensors")
    if replacement is not None:
        require(torch.equal(observed[0], replacement), "Override did not reach the final gate output")
    require(torch.isfinite(logits).all().item(), "Non-finite logits")
    return logits, observed[0]


def predict(model, inputs, samples, device, arm, identity, clean=None):
    require(arm in ("A", "B", "C") and len(samples) == len(set(samples)) and len(samples) > 0
            and all(len(t) == len(samples) for t in inputs), "Invalid arm or input/sample alignment")
    require(arm != "C" or clean is not None, "C requires a matching clean-gate cache")
    logits, gates = [], []
    with torch.no_grad():
        for start in range(0, len(samples), BATCH_SIZE):
            stop = start + BATCH_SIZE
            batch = tuple(x[start:stop].to(device) for x in inputs)
            override = None
            if arm == "B":
                override = batch[0].new_ones((len(batch[0]), len(BANDS)))
            if arm == "C":
                override = torch.from_numpy(clean.select(identity, samples[start:stop])).to(
                    device=batch[0].device, dtype=batch[0].dtype)
            prediction, observed = controlled_forward(model, batch, override)
            if arm == "B":
                require(torch.equal(observed, torch.ones_like(observed)), "B did not use all ones")
            logits.append(prediction.cpu().numpy())
            gates.append(observed.cpu().numpy())
    return np.concatenate(logits), np.concatenate(gates)


def parity(new_logits, new_gates, old_logits, old_gates, labels, samples, expected_metrics):
    old = np.asarray(old_logits, dtype=np.float64)
    old_g = np.asarray(old_gates, dtype=np.float64)
    require(new_logits.shape == old.shape and new_gates.shape == old_g.shape
            and len(samples) == len(labels) == len(old), "Different reference shape")
    delta = np.abs(new_logits.astype(np.float64) - old)
    limit = LOGIT_ATOL + LOGIT_RTOL * np.abs(old)
    worst = np.unravel_index(delta.argmax(), delta.shape)
    worst_relative = np.unravel_index((delta / limit).argmax(), delta.shape)
    gate_delta = np.abs(new_gates.astype(np.float64) - old_g)
    gate_worst = np.unravel_index(gate_delta.argmax(), gate_delta.shape)
    changed = int(np.count_nonzero(new_logits.argmax(axis=1) != old.argmax(axis=1)))
    numeric = benchmark.metrics(new_logits, labels)
    scores = {name: abs(numeric[name] - expected_metrics[name]) for name in ("accuracy", "macro_f1")}
    cm_equal = numeric["confusion_matrix"] == expected_metrics["confusion_matrix"]
    logits_within_tol = bool((delta <= limit).all())
    n_equal = numeric["n"] == expected_metrics["n"]
    error = {
        "bitwise_logits_equal": (np.ascontiguousarray(new_logits, dtype=np.float32).tobytes()
                                 == np.ascontiguousarray(old, dtype=np.float32).tobytes()),
        "logits_within_tolerance": logits_within_tol,
        "max_abs_logit_error": float(delta[worst]),
        "max_abs_logit_sample": samples[worst[0]],
        "max_bound_ratio": float((delta / limit)[worst_relative]),
        "max_bound_ratio_sample": samples[worst_relative[0]],
        "max_abs_gate_error": float(gate_delta[gate_worst]),
        "max_gate_error_sample": samples[gate_worst[0]],
        "max_gate_error_subband": BANDS[gate_worst[1]],
        "changed_argmax_count": changed,
        "confusion_equal": cm_equal,
        "sample_count_equal": n_equal,
        "accuracy_abs_error": scores["accuracy"],
        "macro_f1_abs_error": scores["macro_f1"],
    }
    error["passed"] = (logits_within_tol and error["max_abs_gate_error"] <= GATE_ATOL
                       and changed == 0 and cm_equal and n_equal
                       and max(scores.values()) <= METRIC_ATOL)
    return numeric, error


def correctness(left, right, labels):
    left_ok = left.argmax(axis=1) == labels
    right_ok = right.argmax(axis=1) == labels
    return {
        "n": len(labels),
        "right_wrong_to_left_correct": int(np.count_nonzero(~right_ok & left_ok)),
        "right_correct_to_left_wrong": int(np.count_nonzero(right_ok & ~left_ok)),
    }

