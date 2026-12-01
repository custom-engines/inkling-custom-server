"""Clean GGUF v3 reader with mmap + ggml_dequant_to_f32 bridge."""

from __future__ import annotations

import ctypes
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_T_FMT = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<B",  # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}

_LIB: ctypes.CDLL | None = None


def _load_dequant_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib_path = Path(__file__).resolve().parent / "_ggml_dequant.dylib"
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Missing {lib_path}. Build it with scripts/build_dequant.sh "
            "(requires a llama.cpp checkout; set LLAMA_CPP_DIR)."
        )
    lib = ctypes.CDLL(str(lib_path))
    lib.ggml_dequant_init.argtypes = []
    lib.ggml_dequant_init.restype = None
    lib.ggml_dequant_to_f32.argtypes = [
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
    ]
    lib.ggml_dequant_to_f32.restype = ctypes.c_int32
    lib.ggml_dequant_row_bytes.argtypes = [ctypes.c_int32, ctypes.c_int64]
    lib.ggml_dequant_row_bytes.restype = ctypes.c_int64
    lib.ggml_dequant_init()
    _LIB = lib
    return lib


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    dims_ggml: tuple[int, ...]  # [ne0, ne1, ...] (column-major / innermost first)
    shape: tuple[int, ...]  # row-major shape: tuple(reversed(dims_ggml))
    ggml_type: int
    offset: int  # relative to data_offset

    @property
    def n_elems(self) -> int:
        n = 1
        for d in self.dims_ggml:
            n *= d
        return n


class GGUFReader:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, GGUFTensorInfo] = {}
        self.data_offset: int = 0
        self._parse_header()

    def close(self) -> None:
        if hasattr(self, "_mm") and self._mm is not None:
            self._mm.close()
            self._mm = None
        if hasattr(self, "_fp") and self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "GGUFReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _rd(self, pos: int, fmt: str) -> tuple[Any, int]:
        sz = struct.calcsize(fmt)
        val = struct.unpack_from(fmt, self._mm, pos)[0]
        return val, pos + sz

    def _rstr(self, pos: int) -> tuple[str, int]:
        n, pos = self._rd(pos, "<Q")
        s = bytes(self._mm[pos : pos + n]).decode("utf-8", "replace")
        return s, pos + n

    def _rval(self, pos: int, t: int) -> tuple[Any, int]:
        if t == 8:
            return self._rstr(pos)
        if t == 9:
            at, pos = self._rd(pos, "<I")
            n, pos = self._rd(pos, "<Q")
            if at == 8:
                vals = []
                for _ in range(n):
                    s, pos = self._rstr(pos)
                    vals.append(s)
                return vals, pos
            if at in _T_FMT:
                fmt = _T_FMT[at]
                sz = struct.calcsize(fmt)
                vals = list(struct.unpack_from("<" + fmt[1] * n, self._mm, pos))
                return vals, pos + n * sz
            vals = []
            for _ in range(n):
                v, pos = self._rval(pos, at)
                vals.append(v)
            return vals, pos
        if t == 7:
            v, pos = self._rd(pos, "<B")
            return bool(v), pos
        return self._rd(pos, _T_FMT[t])

    def _parse_header(self) -> None:
        if self._mm[0:4] != b"GGUF":
            raise ValueError(f"{self.path} is not a GGUF file")
        pos = 4
        ver, pos = self._rd(pos, "<I")
        if ver < 2 or ver > 3:
            raise ValueError(f"Unsupported GGUF version: {ver}")
        n_tensors, pos = self._rd(pos, "<Q")
        n_kv, pos = self._rd(pos, "<Q")

        for _ in range(n_kv):
            key, pos = self._rstr(pos)
            vtype, pos = self._rd(pos, "<I")
            val, pos = self._rval(pos, vtype)
            self.metadata[key] = val

        align = int(self.metadata.get("general.alignment", 32))
        for _ in range(n_tensors):
            name, pos = self._rstr(pos)
            nd, pos = self._rd(pos, "<I")
            dims = []
            for _ in range(nd):
                d, pos = self._rd(pos, "<Q")
                dims.append(d)
            tt, pos = self._rd(pos, "<I")
            off, pos = self._rd(pos, "<Q")
            self.tensors[name] = GGUFTensorInfo(
                name=name,
                dims_ggml=tuple(dims),
                shape=tuple(reversed(dims)),
                ggml_type=tt,
                offset=off,
            )

        self.data_offset = (pos + align - 1) // align * align

    def read_tensor_f32(self, name: str) -> np.ndarray:
        """Read and dequantize tensor to contiguous row-major float32 numpy array."""
        lib = _load_dequant_lib()
        info = self.tensors[name]
        ne0 = info.dims_ggml[0]
        n_rows = info.n_elems // ne0
        row_bytes = lib.ggml_dequant_row_bytes(info.ggml_type, ne0)
        total_bytes = row_bytes * n_rows

        start = self.data_offset + info.offset
        raw = np.frombuffer(self._mm, dtype=np.uint8, count=total_bytes, offset=start)
        out = np.empty(info.shape, dtype=np.float32)

        rc = lib.ggml_dequant_to_f32(
            info.ggml_type,
            raw.ctypes.data,
            out.ctypes.data,
            info.n_elems,
        )
        if rc != 0:
            raise RuntimeError(
                f"Failed to dequantize tensor {name} (ggml_type={info.ggml_type})"
            )
        return out
