"""Post-training quantization of the decoder: E3 (from E2), E8 (from E7) and E9 (the teacher).

Recipes (``configs/quantization.yaml``, D08):

* ``w4`` / ``w8``: GPTQ (``gptq.py``) with 4 or 8 bits and groups of 128 input columns, on
  the decoder's linear layers only; calibrated on the same 128 training images as the pruning
  criteria (``data/splits.make_calibration_subset`` with the run seed).
* ``w8a8``: LLM.int8 from bitsandbytes (8-bit weights and activations, 16-bit outliers); it
  needs no calibration and is applied when the model is loaded.

GPTQ runs on the model in memory, layer by layer: the inputs of each decoder layer's linear
layers are collected on the calibration examples (image, question and ground-truth answer in
the chat template), its matrices are rounded, the rounded weights are written back, and the
next layer is calibrated on the outputs of the already rounded layers (the sequential scheme of
the GPTQ paper). Working in memory is what lets E8 quantize a pruned model, whose layers have
different widths and cannot be reloaded with ``from_pretrained``.

A quantized checkpoint stores our codes and scales (``quantized.npz``, packed with
``grid.pack_codes``) and a manifest saying which model it starts from. Loading rebuilds the
parent model and swaps every target layer for a kernel module (``kernels.py``); the kernel
class is a setting (``quantization.kernel_class``) chosen by the smoke test RC-Q0.

torch is imported only inside the functions that need it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from medcompress.compression.quantization import grid
from medcompress.compression.quantization.gptq import DEFAULT_BLOCK_SIZE, DEFAULT_DAMPING
from medcompress.compression.quantization.kernels import (
    DECODER_TARGETS,
    LLM_INT8_THRESHOLD,
    PARENT_OF,
)
from medcompress.config import ConfigError, find_todos

if TYPE_CHECKING:
    from medcompress.config import RunContext
    from medcompress.data.base import VQASample
    from medcompress.models.base import VLMWrapper

PTQ_BACKENDS: tuple[str, ...] = ("gptq", "llm_int8", "awq")
"""``awq``: GPTQModel's AWQ with the ``AwqTorchLinear`` kernel (E3 ``awq_w4``, exploratory;
amendment of 2026-11-20; :mod:`medcompress.compression.quantization.awq`)."""
CALIBRATED_BACKENDS: tuple[str, ...] = ("gptq", "awq")
QUANTIZED_SUBDIR = "quantized"
MANIFEST_NAME = "quant_manifest.json"
TENSORS_NAME = "quantized.npz"
FORMAT_VERSION = 1
REFERENCE_KERNEL = "reference"
"""``quantization.kernel_class`` value that loads :class:`ReferenceQuantLinear` (tests, CPU);
such a model fails the low-precision kernel check and is never reported as quantized."""
_SHARED_INPUT = {
    "q_proj": "attn_in",
    "k_proj": "attn_in",
    "v_proj": "attn_in",
    "o_proj": "attn_out",
    "gate_proj": "mlp_in",
    "up_proj": "mlp_in",
    "down_proj": "mlp_act",
}


def _open(value: Any) -> bool:
    return value is None or bool(find_todos({"v": value}))


# ----------------------------------------------------------------------- settings


@dataclass(frozen=True)
class PTQRecipe:
    """One quantization recipe, resolved for a run."""

    name: str
    backend: str
    weight_bits: int
    activation_bits: int | None
    group_size: int | None
    targets: tuple[str, ...]
    calibration_size: int | None
    damping: float = DEFAULT_DAMPING
    block_size: int = DEFAULT_BLOCK_SIZE
    llm_int8_threshold: float = LLM_INT8_THRESHOLD

    @classmethod
    def from_config(cls, config: Mapping[str, Any], variant: str | None = None) -> PTQRecipe:
        """Read the recipe named by ``quantization.recipe`` (``by_variant``: the run's variant).

        Raises:
            ConfigError: the recipe is unknown, or a value it needs is missing or ``TODO``.
        """
        section = config.get("quantization") or {}
        name = section.get("recipe")
        if name == "by_variant":
            name = variant
        if _open(name):
            raise ConfigError("settings still open: quantization.recipe")
        recipes = section.get("recipes") or {}
        if name not in recipes:
            raise ConfigError(f"unknown quantization recipe {name!r}; known: {sorted(recipes)}")
        recipe = recipes[name]
        backend = recipe.get("backend")
        if backend not in PTQ_BACKENDS:
            raise ConfigError(
                f"quantization backend must be one of {PTQ_BACKENDS}, got {backend!r}"
            )
        open_keys = []
        bits = recipe.get("weight_bits")
        group = recipe.get("group_size")
        size = (section.get("calibration") or {}).get("size")
        if _open(bits):
            open_keys.append(f"quantization.recipes.{name}.weight_bits")
        if backend in CALIBRATED_BACKENDS:
            if _open(group):
                open_keys.append(f"quantization.recipes.{name}.group_size")
            if _open(size):
                open_keys.append("quantization.calibration.size")
        if open_keys:
            raise ConfigError(f"settings still open: {', '.join(open_keys)}")
        targets = tuple(section.get("targets") or DECODER_TARGETS)
        unknown = sorted(set(targets) - set(DECODER_TARGETS))
        if unknown:
            raise ConfigError(f"unknown quantization targets {unknown}; known: {DECODER_TARGETS}")
        if backend == "gptq" and int(bits) not in grid.SUPPORTED_BITS:
            raise ConfigError(f"GPTQ bits must be one of {grid.SUPPORTED_BITS}")
        if backend == "awq":
            from medcompress.compression.quantization.awq import check_targets

            if int(bits) != 4:
                raise ConfigError("the AWQ arm is 4-bit (amendment of 2026-11-20)")
            try:
                check_targets(targets)
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
        return cls(
            name=str(name),
            backend=str(backend),
            weight_bits=int(bits),
            activation_bits=recipe.get("activation_bits"),
            group_size=int(group) if backend in CALIBRATED_BACKENDS else None,
            targets=targets,
            calibration_size=int(size) if backend in CALIBRATED_BACKENDS else None,
            damping=float(recipe.get("damping", DEFAULT_DAMPING)),
            block_size=int(recipe.get("block_size", DEFAULT_BLOCK_SIZE)),
            llm_int8_threshold=float(recipe.get("llm_int8_threshold", LLM_INT8_THRESHOLD)),
        )


def kernel_class_from_config(config: Mapping[str, Any]) -> str:
    """``quantization.kernel_class``: a dotted GPTQModel class, or ``"reference"``."""
    value = (config.get("quantization") or {}).get("kernel_class")
    if _open(value):
        raise ConfigError("settings still open: quantization.kernel_class (set after RC-Q0)")
    return str(value)


QUANT_LIBRARIES: tuple[str, ...] = ("gptqmodel", "bitsandbytes")
"""Packages whose versions RC-Q0 pinned for the quantized arms (``library_versions``)."""


def library_versions_from_config(config: Mapping[str, Any]) -> dict[str, str]:
    """``quantization.library_versions``: package name -> version string (set after RC-Q0).

    Raises:
        ConfigError: the value is open, not a mapping, or lacks gptqmodel or bitsandbytes.
    """
    value = (config.get("quantization") or {}).get("library_versions")
    if _open(value):
        raise ConfigError("settings still open: quantization.library_versions (set after RC-Q0)")
    if not isinstance(value, Mapping):
        raise ConfigError("quantization.library_versions must map a package to its version")
    missing = [name for name in QUANT_LIBRARIES if name not in value]
    if missing:
        raise ConfigError(f"quantization.library_versions lacks {missing}")
    return {str(name): str(version) for name, version in value.items()}


def installed_versions(packages: Sequence[str]) -> dict[str, str | None]:
    """The installed version of each package (None if it is not installed)."""
    from importlib import metadata

    out: dict[str, str | None] = {}
    for name in packages:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def quantized_dir(config: Mapping[str, Any], run: RunContext) -> Path:
    """``<checkpoint_root>/<ID>[/<variant>]/<budget|nobudget>/seed<k>/quantized``."""
    tag = run.experiment_tag.replace(":", "/")
    base = Path(config["paths"]["checkpoint_root"]) / tag / (run.budget or "nobudget")
    return base / f"seed{run.seed}" / QUANTIZED_SUBDIR


# --------------------------------------------------------------------- checkpoint


@dataclass(frozen=True)
class QuantizedMatrix:
    """The codes ``(out, in)`` and scales ``(out, n_groups)`` of one decoder matrix."""

    key: str
    codes: np.ndarray
    scales: np.ndarray
    bits: int
    group_size: int

    def dequantized(self) -> np.ndarray:
        """``(q - z) * s`` as float64."""
        return grid.dequantize(self.codes, self.scales, self.bits, self.group_size)


def save_quantized(
    records: Mapping[str, QuantizedMatrix],
    recipe: PTQRecipe,
    directory: Path | str,
    *,
    start_from: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``quantized.npz`` (packed codes, 32-bit scales) and the manifest; return the folder.

    ``start_from`` names the parent model (experiment, budget, seed) that loading rebuilds.
    A recipe applied at load time (LLM.int8) has no records; only the manifest is written.
    The scales are stored in 32 bit, so a 32-bit model reloads exactly the modules the run
    installed (the tiny test models); stored in 16 bit, its scales were rounded by up to
    2**-11, which moved log-probabilities by up to 4e-4 on the Kaggle machines (RC-M1, RC-Q0).
    A 16-bit model (the real runs) casts them to 16 bit as the kernels keep them; the arms are
    always evaluated from the reloaded model. ``quantized_weight_bytes`` still counts 16-bit
    scales, the kernels' storage.
    """
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for key, rec in sorted(records.items()):
        arrays[f"{key}.qweight"] = grid.pack_codes(rec.codes, rec.bits)
        arrays[f"{key}.scales"] = rec.scales.astype(np.float32)
        arrays[f"{key}.in_features"] = np.array(rec.codes.shape[1], dtype=np.int64)
    if arrays:
        from medcompress.utils.disk import require_free_disk

        require_free_disk(out, sum(a.nbytes for a in arrays.values()), "the quantized model")
        np.savez(out / TENSORS_NAME, **arrays)
    manifest = {
        "format_version": FORMAT_VERSION,
        "recipe": asdict(recipe),
        "start_from": dict(start_from),
        "matrices": sorted(records),
        "quantized_weight_bytes": int(
            sum(grid.packed_bytes(*r.codes.shape, r.bits, r.group_size) for r in records.values())
        ),
        **dict(extra or {}),
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def read_quantized(directory: Path | str) -> tuple[dict[str, Any], dict[str, QuantizedMatrix]]:
    """Return the manifest and the records of a quantized checkpoint."""
    folder = Path(directory)
    manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{folder}: unsupported format_version {manifest.get('format_version')!r}")
    recipe = manifest["recipe"]
    records: dict[str, QuantizedMatrix] = {}
    if manifest["matrices"]:
        with np.load(folder / TENSORS_NAME, allow_pickle=False) as data:
            for key in manifest["matrices"]:
                in_features = int(data[f"{key}.in_features"])
                codes = grid.unpack_codes(
                    data[f"{key}.qweight"], recipe["weight_bits"], in_features
                )
                records[key] = QuantizedMatrix(
                    key,
                    codes,
                    data[f"{key}.scales"].astype(np.float64),
                    int(recipe["weight_bits"]),
                    int(recipe["group_size"]),
                )
    return manifest, records


# --------------------------------------------------------------------- calibration


def calibration_batches(
    model: VLMWrapper, samples: Sequence[VQASample], data_root: Path
) -> list[Any]:
    """One model input per calibration example: image, question and ground-truth answer.

    Built with the training batch code (chat template, answer tokens and the stop token
    appended), one example per batch, so no padding enters the Hessians. The inputs stay on
    the CPU and go to the model's device one at a time (:func:`collect_hessians`): kept on the
    GPU, 128 images' float32 pixel values are about a gigabyte (2026-11-12, E9).
    """
    from medcompress.compression.distillation.batching import (
        assemble,
        ground_truth_ids,
        prompt_inputs,
    )

    out = []
    pad = model.tokenizer.pad_token_id  # type: ignore[attr-defined]
    for sample in samples:
        prompt = prompt_inputs(model, Path(data_root) / sample.image_path, sample.question)  # type: ignore[arg-type]
        batch = assemble([prompt], [ground_truth_ids(model, sample.answer)], pad)  # type: ignore[arg-type]
        out.append({k: v.to("cpu") for k, v in batch.inputs.items()})
    return out


class _StopForward(Exception):
    """Raised by a hook to end a forward pass once the layer of interest has run."""


def collect_hessians(
    model: VLMWrapper | Any,
    layer_index: int,
    batches: Sequence[Mapping[str, Any]],
    names: Sequence[str],
    *,
    inspect_inputs: Callable[[str, Any], None] | None = None,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """``{target name: H}`` for one decoder layer: ``H = 2 / n * sum x x^T`` of its inputs.

    Targets that read the same input (q/k/v; gate/up) share one Hessian.
    An input observer bypasses accumulation and sees all target linears. The forward is
    cut after the layer, so calibrating layer ``i`` costs ``i + 1`` layers per example.
    A non-finite Hessian stops the stage and names the calibration examples whose inputs were
    not finite (``labels``: their sample ids; 2026-11-13: one such token makes every entry NaN).
    """
    import torch

    from medcompress.compression.pruning.surgery import find_decoder_stack

    module = getattr(model, "module", model)
    layer = find_decoder_stack(module).layers[layer_index]
    parents = {"self_attn": layer.self_attn, "mlp": layer.mlp}
    sources: dict[str, str] = {}
    for name in names:
        sources.setdefault(name if inspect_inputs else _SHARED_INPUT[name], name)
    sums: dict[str, Any] = {}
    counts: dict[str, int] = {}
    bounds: dict[str, tuple[Any, Any]] = {}
    current = {"batch": 0}
    nonfinite_batches: dict[str, list[int]] = {}
    handles = []

    def make_hook(source: str) -> Any:
        def hook(_module: Any, args: tuple) -> None:
            inputs = args[0].detach().reshape(-1, args[0].shape[-1])
            if inspect_inputs is not None:
                inspect_inputs(sources[source], inputs)
                return
            if inputs.shape[0] == 0:
                return
            with torch.autocast(device_type=inputs.device.type, enabled=False):
                x = inputs.float()
                if not bool(torch.isfinite(x).all()):  # named in the error below
                    nonfinite_batches.setdefault(source, []).append(current["batch"])
                low, high = torch.aminmax(x)
                if source in bounds:
                    previous_low, previous_high = bounds[source]
                    low = torch.minimum(previous_low, low)
                    high = torch.maximum(previous_high, high)
                bounds[source] = low, high
                n_old = counts.get(source, 0)
                total = n_old + x.shape[0]
                if source not in sums:
                    sums[source] = x.new_zeros((x.shape[1], x.shape[1]))
                sums[source] *= n_old / total
                x = (2.0 / total) ** 0.5 * x
                sums[source] += x.T @ x
                counts[source] = total

        return hook

    for source, name in sources.items():
        linear = getattr(parents[PARENT_OF[name]], name)
        handles.append(linear.register_forward_pre_hook(make_hook(source)))

    def stop(_module: Any, _args: tuple, _output: Any) -> None:
        raise _StopForward

    handles.append(layer.register_forward_hook(stop))
    device = module.device  # where the inputs go (the first GPU of a split model)
    try:
        with torch.inference_mode():
            for index, batch in enumerate(batches):
                current["batch"] = index
                try:
                    module(**{k: v.to(device) for k, v in batch.items()}, use_cache=False)
                except _StopForward:
                    pass
    finally:
        for handle in handles:
            handle.remove()
    if inspect_inputs is not None:
        return {}
    for source, name in sources.items():
        if source not in sums:
            raise ValueError(f"GPTQ layer {layer_index} {name}: no calibration tokens")
        h = sums[source]
        # Bound the temporary masks for the teacher's largest Hessian.
        nonfinite = sum((~torch.isfinite(chunk)).sum() for chunk in h.split(256))
        if nonfinite.item():
            low, high = bounds[source]
            matrices = ", ".join(n for n in names if _SHARED_INPUT[n] == source)
            bad = nonfinite_batches.get(source, [])
            named = [labels[i] if labels is not None else f"#{i}" for i in bad]
            raise ValueError(
                f"GPTQ layer {layer_index} {matrices}: Hessian has {nonfinite.item()} "
                f"non-finite entries; input min={low.item():.6g}, max={high.item():.6g} (running "
                f"bounds over all {len(batches)} examples); non-finite inputs in {len(bad)} "
                f"calibration example(s): {named[:10]}"
            )
    return {name: sums[_SHARED_INPUT[name]] for name in names}


def gptq_quantize_decoder(
    model: VLMWrapper | Any,
    batches: Sequence[Mapping[str, Any]],
    recipe: PTQRecipe,
    *,
    log: Any = print,
    pick_device: Any = None,
    damping_retries: dict[str, dict[str, float | int]] | None = None,
    batch_labels: Sequence[str] | None = None,
) -> dict[str, QuantizedMatrix]:
    """Round every target matrix of the decoder with GPTQ, layer after layer (in place).

    Nothing is kept on the GPU between layers: each layer's Hessians come from a fresh forward
    pass of each calibration example (its inputs moved from the CPU one at a time) cut after
    that layer. Each matrix's math runs where :func:`~medcompress.compression.quantization.
    placement.pick_gptq_device` finds room (``pick_device`` replaces it in tests); the log shows
    every GPU's memory before and after each layer (2026-11-13).

    The rounded weights replace the original ones in the model (still 16-bit tensors), so
    each layer is calibrated on the outputs of the rounded layers before it. Returns the codes
    and scales per matrix; :func:`install_quantized` then swaps in the kernel modules.
    """
    import torch

    from medcompress.compression.pruning.surgery import find_decoder_stack
    from medcompress.compression.quantization.gptq import gptq_torch
    from medcompress.compression.quantization.kernels import target_path
    from medcompress.compression.quantization.placement import (
        memory_report,
        pick_gptq_device,
        reset_peaks,
    )

    if recipe.backend != "gptq" or recipe.group_size is None:
        raise ValueError("gptq_quantize_decoder needs a GPTQ recipe")
    module = getattr(model, "module", model)
    stack = find_decoder_stack(module)
    records: dict[str, QuantizedMatrix] = {}
    pick = pick_device or pick_gptq_device
    targets = list(recipe.targets)
    count = len(stack.layers)
    for i, layer in enumerate(stack.layers):
        reset_peaks()
        log(f"GPTQ: layer {i + 1}/{count} start; {memory_report() or 'no GPU'}")
        hessians = collect_hessians(model, i, batches, targets, labels=batch_labels)
        for k, name in enumerate(targets):
            linear = getattr(getattr(layer, PARENT_OF[name]), name)
            # q/k/v and gate/up share one Hessian; its last user takes it over and frees it
            last = not any(_SHARED_INPUT[n] == _SHARED_INPUT[name] for n in targets[k + 1 :])
            out_features, in_features = linear.weight.shape
            device = pick(linear.weight.device, in_features, out_features)
            if device != linear.weight.device:
                log(f"GPTQ: layer {i + 1} {name}: math on {device}, not "
                    f"{linear.weight.device} (room); {memory_report()}")  # fmt: skip
            key = target_path(i, name)
            result = gptq_torch(
                linear.weight,
                hessians.pop(name),
                bits=recipe.weight_bits,
                group_size=recipe.group_size,
                damping=recipe.damping,
                block_size=recipe.block_size,
                device=device,
                consume_hessian=last,
                matrix=key,
                log=log,
            )
            if damping_retries is not None and result.damping_retries:
                damping_retries[key] = {
                    "retries": result.damping_retries,
                    "effective_damping": result.effective_damping,
                }
            with torch.no_grad():
                rounded = torch.as_tensor(result.dequantized(), dtype=linear.weight.dtype)
                linear.weight.copy_(rounded.to(linear.weight.device))
            records[key] = QuantizedMatrix(
                key, result.codes, result.scales, recipe.weight_bits, recipe.group_size
            )
            del result, rounded
        del hessians
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"GPTQ: layer {i + 1}/{count} done; {memory_report() or 'no GPU'} (peak: this layer)")
    return records


def verify_against_parent(
    records: Mapping[str, QuantizedMatrix], targets: Sequence[tuple[str, Any, str]]
) -> str:
    """Check that a checkpoint holds exactly the parent's decoder matrices, each with the
    parent's shape; return a one-line summary (2026-11-13: E9's hand-off is accepted only when
    its files are the teacher's decoder: 28 layers, hidden size 3,584).

    Raises:
        ValueError: a matrix is missing, extra (another model's layers), or of another shape.
    """
    wanted = {key for key, _, _ in targets}
    missing = sorted(wanted - set(records))
    extra = sorted(set(records) - wanted)
    if missing:
        raise ValueError(f"the checkpoint lacks {len(missing)} matrices, e.g. {missing[:3]}")
    if extra:
        raise ValueError(f"the checkpoint has {len(extra)} matrices the parent lacks, e.g. "
                         f"{extra[:3]}: another model's decoder")  # fmt: skip
    shapes: dict[str, tuple[int, ...]] = {}
    layers = set()
    for key, parent, attr in targets:
        old = getattr(parent, attr)
        if tuple(old.weight.shape) != records[key].codes.shape:
            raise ValueError(
                f"{key}: shape {tuple(old.weight.shape)} != {records[key].codes.shape}"
            )
        shapes.setdefault(attr, records[key].codes.shape)
        layers.add(key.split(".", 1)[0])  # ``layer<i>`` (kernels.target_path)
    listed = ", ".join(f"{name} {s[0]} x {s[1]}" for name, s in shapes.items())
    return (f"quantized checkpoint matches the parent: {len(records)} matrices in {len(layers)} "
            f"decoder layers, shapes {listed}")  # fmt: skip


def install_quantized(
    model: VLMWrapper | Any,
    records: Mapping[str, QuantizedMatrix],
    recipe: PTQRecipe,
    *,
    kernel_class: str,
) -> None:
    """Replace every target linear layer by a kernel module holding its codes and scales."""
    from medcompress.compression.quantization.kernels import (
        build_gptq_linear,
        build_reference_linear,
        decoder_targets,
    )

    targets = decoder_targets(model, recipe.targets)
    verify_against_parent(records, targets)
    for key, parent, attr in targets:
        old, rec = getattr(parent, attr), records[key]
        kwargs = {
            "bits": rec.bits,
            "group_size": rec.group_size,
            "dtype": old.weight.dtype,
            "device": old.weight.device,
        }
        if kernel_class == REFERENCE_KERNEL:
            new = build_reference_linear(rec.codes, rec.scales, old.bias, **kwargs)
        else:
            new = build_gptq_linear(
                rec.codes, rec.scales, old.bias, kernel_class=kernel_class, **kwargs
            )
        setattr(parent, attr, new)
        free_replaced(old, new)
    release_cached_memory()


def free_replaced(old: Any, new: Any) -> None:
    """Free the tensors of a replaced module now (2026-11-15).

    A replaced fp16 linear can stay referenced elsewhere (an uncollected adapter wrapper of the
    merged E2 LoRA held the parent's projections), so its weights stayed on the GPU next to the
    quantized model: RC-E3 seed 0's benchmark peaks were each about E2's fp16 decoder (5.67 GB)
    above the model. Every tensor of ``old`` is pointed at an empty tensor on its device, which
    frees its storage whoever still holds the module; a storage the new module shares (a bias
    passed through) stays alive through the new module's own tensor.
    """
    from medcompress.utils.memory import free_module_tensors

    free_module_tensors(old)


def release_cached_memory() -> None:
    """Collect garbage and give this process's free cached GPU memory back."""
    from medcompress.utils.memory import release_gpu_cache

    release_gpu_cache()


def apply_llm_int8(model: VLMWrapper | Any, recipe: PTQRecipe) -> None:
    """Replace every target linear layer by a bitsandbytes LLM.int8 layer (needs a GPU)."""
    from medcompress.compression.quantization.kernels import build_int8_linear, decoder_targets

    for _key, parent, attr in decoder_targets(model, recipe.targets):
        old = getattr(parent, attr)
        new = build_int8_linear(old, recipe.llm_int8_threshold)
        setattr(parent, attr, new)
        free_replaced(old, new)
    release_cached_memory()


def load_quantized(model: VLMWrapper | Any, directory: Path | str, *, kernel_class: str) -> Any:
    """Turn the parent ``model`` into the quantized model saved in ``directory``."""
    manifest, records = read_quantized(directory)
    recipe = PTQRecipe(**{**manifest["recipe"], "targets": tuple(manifest["recipe"]["targets"])})
    if recipe.backend == "llm_int8":
        apply_llm_int8(model, recipe)
    else:
        install_quantized(model, records, recipe, kernel_class=kernel_class)
    return model


# ---------------------------------------------------------------------- the stage


GPTQ_MARGIN_BYTES = 3 * 2**29
"""Room per GPU beyond the GPTQ buffers (1.5 GiB): the CUDA context, the layer's other
Hessians, one example's activations and its inputs."""


def gptq_max_memory(
    capacities: Sequence[int], weights_bytes: int, in_features: int, out_features: int
) -> dict[int, int]:
    """``{gpu: cap}`` for the weights of a model split over ``capacities`` (bytes per GPU), so
    every GPU keeps room for the GPTQ buffers of the largest matrix
    (:func:`~medcompress.compression.quantization.gptq.gptq_peak_bytes`) plus
    :data:`GPTQ_MARGIN_BYTES`. ``from_pretrained`` balances the layers under these caps.

    Raises:
        ConfigError: the caps cannot hold the weights (the model would go to the CPU).
    """
    from medcompress.compression.quantization.gptq import gptq_peak_bytes

    room = gptq_peak_bytes(in_features, out_features) + GPTQ_MARGIN_BYTES
    caps = {i: int(c) - room for i, c in enumerate(capacities)}
    if sum(max(c, 0) for c in caps.values()) < weights_bytes:
        raise ConfigError(
            f"the GPUs ({len(capacities)}) cannot hold {weights_bytes / 2**30:.1f} GiB of weights "
            f"and keep {room / 2**30:.1f} GiB each for GPTQ"
        )
    return caps


def _teacher_device_map(spec: Any, model_config: Mapping[str, Any], log: Any = print) -> Any:
    """E9: the teacher's explicit device map over the T4s, every module counted, balanced, each
    GPU under the cap of :func:`gptq_max_memory` (room for the largest GPTQ matrix); printed.
    None without torch or CUDA (the tests; the loader then stops itself)."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    from medcompress.compression.quantization.placement import model_skeleton, plan_for_model

    _skeleton, hub = model_skeleton(spec)
    text = getattr(hub, "text_config", hub)
    hidden, intermediate = int(text.hidden_size), int(text.intermediate_size)
    stored = (model_config.get("model") or {}).get("parameters_stored")
    log(f"teacher placement: config parameters_stored {stored}")

    def caps(capacities: Sequence[int], weights: int) -> dict[int, int]:
        return gptq_max_memory(capacities, weights, max(hidden, intermediate), hidden)

    return plan_for_model(spec, caps=caps, log=log)


def parent_of(run: RunContext) -> dict[str, Any]:
    """The model a quantized run starts from: E3 <- E2, E8 <- E7 (same budget), E9 <- E0,
    E10Q <- E10 (the merged 2B, 2026-11-14), E4 <- the pretrained student (its codes come from
    quantization-aware training)."""
    if run.experiment_id == "E4":
        return {"experiment": "pretrained", "budget": None, "seed": run.seed}
    if run.experiment_id == "E3":
        return {"experiment": "E2", "budget": None, "seed": run.seed}
    if run.experiment_id == "E8":
        if run.budget is None:
            raise ConfigError("E8 belongs to a budget (--budget)")
        return {"experiment": "E7", "budget": run.budget, "seed": run.seed}
    if run.experiment_id == "E9":
        return {"experiment": "E0", "budget": None, "seed": 0}
    if run.experiment_id == "E10Q":
        return {"experiment": "E10", "budget": None, "seed": run.seed}
    raise ValueError(f"{run.experiment_id} is not a post-training quantization arm")


def calibration_model(run: RunContext) -> str:
    """Whose fp16 check cleans the calibration set of a quantized run: the teacher for E9, the
    2B of E10 for E10Q (2026-11-14), the 3B student (E2 of the seed) for every other arm."""
    parent = parent_of(run)["experiment"]
    return {"E0": "teacher", "E10": "e10"}.get(parent, "student")


def load_parent(config: Mapping[str, Any], run: RunContext, side: int) -> VLMWrapper:
    """Load the 16-bit model that ``run`` quantizes (adapters merged, pruning replayed)."""
    from medcompress.config import RunContext as Run
    from medcompress.config import load_config
    from medcompress.evaluation.runner import load_trained_student

    parent = parent_of(run)
    if parent["experiment"] == "pretrained":
        from medcompress.config import student_config_path
        from medcompress.models.loading import ModelSpec, load_model

        student = student_config_path(config)
        if _open(student):
            raise ConfigError("settings still open: model.config (the student)")
        spec = ModelSpec.from_config(load_config(student))
        return load_model(spec, allow_candidate=True, image_longest_side=side)
    if parent["experiment"] == "E0":
        from medcompress.compression.quantization.placement import GIB, placed_bytes
        from medcompress.models.loading import ModelSpec, load_model

        teacher = load_config(config["components"]["teacher"])
        spec = ModelSpec.from_config(teacher)
        device_map = _teacher_device_map(spec, teacher)  # explicit, every module counted
        model = load_model(spec, image_longest_side=side, device_map=device_map)
        placed = placed_bytes(getattr(model, "module", model))
        print(
            "teacher placement: loaded "
            + ", ".join(f"{d} {b / GIB:.2f} GiB" for d, b in sorted(placed.items()))
        )
        return model
    if parent["experiment"] == "E10":  # the 2B of E10's own config (model.config), merged
        return load_trained_student(config, "E10", run.seed, side)
    student = load_trained_student(config, "E2", run.seed, side)
    if parent["experiment"] == "E2":
        return student
    from medcompress.compression.pruning.checkpoint import load_pruned
    from medcompress.compression.recovery import pruned_dir

    return load_pruned(student, pruned_dir(config, Run("E7", seed=run.seed, budget=run.budget)))


def awq_quantize(
    config: Mapping[str, Any],
    run: RunContext,
    recipe: PTQRecipe,
    model: VLMWrapper,
    batches: Sequence[Any],
) -> dict[str, Any]:
    """E3 ``awq_w4`` (amendment of 2026-11-20): save the merged parent (with its processor) to
    a temporary folder, release it, run GPTQModel's AWQ on that copy with ``batches`` (the GPTQ
    arms' calibration inputs) and save the result to ``<quantized>/awq``; the temporary copy is
    removed. Returns what the manifest records."""
    import shutil

    from medcompress.compression.quantization import awq
    from medcompress.models.loading import release_model
    from medcompress.utils.disk import require_free_disk

    folder = quantized_dir(config, run)
    source = folder.parent / awq.SOURCE_SUBDIR
    target = folder / awq.AWQ_SUBDIR
    module = getattr(model, "module", model)
    recipes = (config.get("quantization") or {}).get("recipes") or {}
    symmetric = bool((recipes.get(recipe.name) or {}).get("symmetric", True))
    generation = getattr(module, "generation_config", None)
    generation_dict = generation.to_dict() if generation is not None else None
    need = sum(p.numel() * p.element_size() for p in module.parameters())
    require_free_disk(folder.parent, 2 * need, "the AWQ source copy and the quantized model")
    shutil.rmtree(source, ignore_errors=True)
    module.save_pretrained(str(source), safe_serialization=True)
    processor = getattr(model, "processor", None)
    if processor is not None:
        processor.save_pretrained(str(source))
    release_model(model)
    release_cached_memory()
    try:
        import torch

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        assert recipe.group_size is not None
        info = awq.quantize_folder(source, target, batches, bits=recipe.weight_bits,
                                   group_size=recipe.group_size, symmetric=symmetric,
                                   device=device)  # fmt: skip
    finally:
        shutil.rmtree(source, ignore_errors=True)
    info["quantized_weight_bytes"] = awq.quantized_weight_bytes(target)
    info["checkpoint"] = awq.AWQ_SUBDIR
    info["symmetric"] = symmetric
    info["generation_config"] = generation_dict  # the parent's, restored at load time
    return info


def quantized_checkpoint_complete(folder: Path | str) -> bool:
    """A saved quantized checkpoint is complete: the manifest and the GPTQ codes, or the AWQ
    checkpoint (amendment of 2026-11-20), or the manifest alone for LLM.int8."""
    folder = Path(folder)
    if not (folder / MANIFEST_NAME).is_file():
        return False
    manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    backend = (manifest.get("recipe") or {}).get("backend")
    if backend == "awq":
        from medcompress.compression.quantization.awq import AWQ_SUBDIR

        return any((folder / AWQ_SUBDIR).glob("*.safetensors"))
    if backend == "llm_int8":
        return True
    return (folder / TENSORS_NAME).is_file()


def load_awq_quantized(
    config: Mapping[str, Any], run: RunContext, side: int, *, processor: Any = None
) -> VLMWrapper:
    """E3 ``awq_w4`` for evaluation and timing: the AWQ checkpoint loaded by GPTQModel with the
    ``AwqTorchLinear`` kernel, wrapped like the student: the processor loaded as ``load_model``
    loads it (the student's pinned source; ``processor`` replaces it in tests), the image side,
    and the parent's own generation config restored from the manifest (GPTQModel rewrites it on
    load). The parent is not loaded."""
    import torch

    from medcompress.compression.quantization import awq
    from medcompress.config import load_config, student_config_path
    from medcompress.models.hf import HFVLMWrapper
    from medcompress.models.loading import ModelSpec, load_processor, require_on_gpu

    folder = quantized_dir(config, run) / awq.AWQ_SUBDIR
    if not any(folder.glob("*.safetensors")):
        raise ConfigError(f"no AWQ checkpoint at {folder}: run stage 03 first (or attach its "
                          "hand-off)")  # fmt: skip
    spec = ModelSpec.from_config(load_config(student_config_path(config)))
    cuda = torch.cuda.is_available()
    module = awq.load_folder(folder, device="cuda:0" if cuda else "cpu",
                             dtype=torch.float16 if cuda else torch.float32)  # fmt: skip
    manifest_path = folder.parent / MANIFEST_NAME
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding="utf-8")).get("awq") or {}
        if saved.get("generation_config"):
            from transformers import GenerationConfig

            module.generation_config = GenerationConfig.from_dict(saved["generation_config"])
    if processor is None:
        processor = load_processor(spec)
    wrapper = HFVLMWrapper(module, processor, spec, image_longest_side=side)
    require_on_gpu(module, f"{run.experiment_tag} (AWQ)")
    return wrapper


def load_run_quantized(config: Mapping[str, Any], run: RunContext, side: int) -> VLMWrapper:
    """The quantized model of ``run`` for evaluation and timing (runner, benchmark).

    The checkpoint must have been made from this run's parent (its ``start_from``) and hold
    exactly the parent's decoder matrices with their shapes; the check is printed."""
    from medcompress.compression.quantization.kernels import decoder_targets

    folder = quantized_dir(config, run)
    manifest: dict[str, Any] = {}
    if (folder / MANIFEST_NAME).is_file():  # checked before the parent is loaded
        manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
        made_from = (manifest.get("start_from") or {}).get("experiment")
        expected = parent_of(run)["experiment"]
        if made_from != expected:
            raise ValueError(f"{folder}: made from {made_from!r}, but {run.experiment_tag} "
                             f"starts from {expected!r}")  # fmt: skip
        if (manifest.get("recipe") or {}).get("backend") == "awq":  # 2026-11-20: no parent load
            return load_awq_quantized(config, run, side)
    model = load_parent(config, run, side)  # its own checks first (adapters, settings)
    if not manifest:
        raise ConfigError(f"no quantized checkpoint at {folder}: run stage 03 first (or attach "
                          "its hand-off)")  # fmt: skip
    made_from = (manifest.get("start_from") or {}).get("experiment")
    if manifest.get("matrices"):
        _manifest, records = read_quantized(folder)
        targets = decoder_targets(model, tuple(manifest["recipe"]["targets"]))
        print(f"{run.experiment_tag}: {verify_against_parent(records, targets)} (made from "
              f"{made_from})", flush=True)  # fmt: skip
        del records
    return load_quantized(model, folder, kernel_class=kernel_class_from_config(config))


def run_quantization(
    config: Mapping[str, Any],
    run: RunContext | None,
    *,
    model: VLMWrapper | None = None,
    train: Sequence[VQASample] | None = None,
    calibration_seed: int | None = None,
    rows_file: Path | None = None,
) -> None:
    """Stage entry point for ``scripts/03_quantize.py``.

    GPTQ recipes: loads the parent model (``model`` replaces it in tests), draws the 128
    calibration images with the run seed, rounds the decoder layer by layer and saves the codes
    to :func:`quantized_dir`. LLM.int8: writes only the manifest (it is applied at load time).
    Writes ``quantization_*`` rows to the run's ``metrics.csv``.

    ``calibration_seed`` and ``rows_file``: another seed's calibration set and another rows file,
    for the post hoc seeds of E3 only (amendment of 2026-12-27; ``evaluation/post_hoc.py``).

    Used by: E3, E8, E9.
    """
    from medcompress.utils.io import upsert_results

    if run is None:
        raise ConfigError("--exp is required")
    recipe = PTQRecipe.from_config(config, run.variant)
    parent = parent_of(run)
    paths = config["paths"]
    rows: dict[str, float] = {}
    extra: dict[str, Any] = {}
    records: dict[str, QuantizedMatrix] = {}
    if recipe.backend in CALIBRATED_BACKENDS:
        side = config.get("inputs", {}).get("image_longest_side")
        if model is None and _open(side):
            raise ConfigError("settings still open: inputs.image_longest_side")
        if train is None:
            from medcompress.compression.pruning.stage import load_train_samples

            train = load_train_samples(config)
        from medcompress.data.calibration import calibration_set

        assert recipe.calibration_size is not None
        # the images the fp16 check replaced are left out (amendment of 2026-11-13); the
        # teacher's own check for E9, the student's for E3 and E8; refused without the check
        model_name = calibration_model(run)
        calibration = calibration_set(
            config, train, recipe.calibration_size,
            run.seed if calibration_seed is None else calibration_seed, model_name,
        )  # fmt: skip
        if model is None:
            model = load_parent(config, run, int(side))
        started = time.perf_counter()
        batches = calibration_batches(model, calibration, Path(paths["data_root"]))
        if recipe.backend == "awq":
            extra["awq"] = awq_quantize(config, run, recipe, model, batches)  # releases model
            rows["quantized_matrices_awq"] = float(extra["awq"].get("quantized_modules", 0))
            model = None
        else:
            retries: dict[str, dict[str, float | int]] = {}
            records = gptq_quantize_decoder(
                model, batches, recipe, damping_retries=retries,
                batch_labels=[s.sample_id for s in calibration],
            )  # fmt: skip
            rows["quantization_damping_retries"] = sum(r["retries"] for r in retries.values())
            if retries:
                rows["quantization_max_effective_damping"] = max(
                    r["effective_damping"] for r in retries.values()
                )
                extra["damping_retries"] = retries
        rows["quantization_seconds"] = time.perf_counter() - started
        rows["quantization_calibration_images"] = float(len(calibration))
        extra["calibration_sample_ids"] = [s.sample_id for s in calibration]
    if isinstance((config.get("quantization") or {}).get("library_versions"), Mapping):
        pinned = library_versions_from_config(config)  # provenance of the saved codes
        extra["library_versions"] = {
            "pinned": pinned,
            "installed": installed_versions(list(pinned)),
        }
    directory = save_quantized(
        records, recipe, quantized_dir(config, run), start_from=parent, extra=extra
    )
    rows["quantized_matrices"] = float(len(records))
    if records:
        manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
        rows["quantized_weight_bytes"] = float(manifest["quantized_weight_bytes"])
    if recipe.backend == "awq":
        rows["quantized_matrices"] = rows.pop("quantized_matrices_awq")
        rows["quantized_weight_bytes"] = float(extra["awq"]["quantized_weight_bytes"])
    rows["quantization_weight_bits"] = float(recipe.weight_bits)
    target = rows_file or run.run_dir(paths["results_root"]) / "metrics.csv"
    upsert_results(
        [
            {
                "experiment": run.experiment_tag,
                "budget": run.budget or "",
                "seed": run.seed,
                "metric": name,
                "value": value,
            }
            for name, value in rows.items()
        ],
        target,
    )
    print(
        f"quantized {run.experiment_tag} with {recipe.name} ({recipe.backend}); saved {directory}"
    )
