"""OpenVINO inference backend with fixed-batch padding support."""

from __future__ import annotations

import copy

import numpy as np
import torch

DEVICE_MAP = {"npu": "NPU", "cpu": "CPU", "igpu": "GPU"}


def available_devices() -> list[str]:
    """Return the OpenVINO devices reported by the local runtime."""
    import openvino as ov

    return list(ov.Core().available_devices)


def _torch_dtype_to_numpy(dtype: torch.dtype) -> np.dtype:
    try:
        return torch.empty((), dtype=dtype).numpy().dtype
    except Exception:
        return np.dtype(np.float32)


class OpenVINOStaticRunner:
    """Compile a PyTorch module with OpenVINO for static-shape inference."""

    def __init__(
        self,
        torch_module: torch.nn.Module,
        example_shape: tuple[int, ...],
        device: str = "npu",
        input_dtype: torch.dtype = torch.float32,
    ) -> None:
        import openvino as ov

        shape = tuple(int(dim) for dim in example_shape)
        if not shape:
            raise ValueError("example_shape must include a batch dimension")
        if shape[0] <= 0:
            raise ValueError("example_shape batch dimension must be positive")

        self.example_shape = shape
        self.batch_size = shape[0]
        self.input_dtype = input_dtype
        self._np_dtype = _torch_dtype_to_numpy(input_dtype)
        self.device = device
        self.ov_device = DEVICE_MAP.get(str(device).lower(), str(device))

        try:
            module_cpu = copy.deepcopy(torch_module)
        except Exception:
            module_cpu = torch_module
        module_cpu = module_cpu.eval().cpu()
        self.module = module_cpu

        dummy = torch.zeros(self.example_shape, dtype=input_dtype)
        ov_model = ov.convert_model(
            module_cpu,
            example_input=dummy,
            input=ov.PartialShape(list(self.example_shape)),
        )
        self.ov_model = ov_model
        self.compiled = ov.Core().compile_model(ov_model, self.ov_device)

    def predict_batched(self, x_np: np.ndarray) -> np.ndarray:
        """Run inference for any leading batch size, padding chunks to static size."""
        x = np.asarray(x_np)
        if x.ndim == 0:
            raise ValueError("x_np must include a leading batch dimension")
        if x.dtype != self._np_dtype:
            x = x.astype(self._np_dtype, copy=False)

        total = int(x.shape[0])
        if total == 0:
            dummy = np.zeros(
                (self.batch_size, *x.shape[1:]), dtype=self._np_dtype
            )
            output = np.asarray(self.compiled([dummy])[0])
            return np.ascontiguousarray(output[:0])

        outputs: list[np.ndarray] = []
        for start in range(0, total, self.batch_size):
            end = min(start + self.batch_size, total)
            chunk = np.ascontiguousarray(x[start:end])
            actual = int(chunk.shape[0])
            if actual < self.batch_size:
                padded = np.zeros(
                    (self.batch_size, *chunk.shape[1:]), dtype=chunk.dtype
                )
                padded[:actual] = chunk
                chunk = padded
            output = np.asarray(self.compiled([chunk])[0])
            outputs.append(output[:actual])

        return np.ascontiguousarray(np.concatenate(outputs, axis=0))
