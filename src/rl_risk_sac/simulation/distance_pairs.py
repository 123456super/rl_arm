"""Validated geom-pair plans with an optional cached native MuJoCo loop.

Compile against this installation's headers/library once, under a process
lock. Missing toolchains retain the identical scalar Python kernel path.
Plans contain arrays only; model/data pointers are resolved on every call.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

import mujoco
import numpy as np

_native_error = None


@lru_cache(maxsize=1)
def _native_library():
    global _native_error
    try:
        if platform.system() != 'Linux':
            raise RuntimeError('native distance helper requires Linux')
        import fcntl
        compiler = shutil.which(os.environ.get('CC', 'cc'))
        if compiler is None:
            raise RuntimeError('C compiler unavailable')
        package = Path(mujoco.__file__).parent
        source = Path(__file__).with_name('_distance_pairs.c')
        library = next(package.glob('libmujoco.so*'))
        stamp = (f'{library.resolve()}:{library.stat().st_size}:{library.stat().st_mtime_ns}:'
                 f'{mujoco.__version__}:{platform.machine()}').encode()
        signature = hashlib.sha256(source.read_bytes() + stamp).hexdigest()[:24]
        cache = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'rl-risk-sac/mujoco'
        cache.mkdir(parents=True, exist_ok=True)
        output = cache / f'distance_pairs_{signature}.so'
        with (cache / f'{signature}.lock').open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if not output.is_file():
                with tempfile.TemporaryDirectory(prefix='build-', dir=cache) as directory:
                    target = Path(directory) / 'pairs.so'
                    subprocess.run(
                        [compiler, '-O3', '-shared', '-fPIC', str(source),
                         '-I' + str(package / 'include'), str(library),
                         '-Wl,-rpath,' + str(package), '-o', str(target)],
                        check=True, capture_output=True, timeout=60,
                    )
                    target.replace(output)
        native = ctypes.CDLL(str(output))
        native.rr_mujoco_version.restype = ctypes.c_int
        if native.rr_mujoco_version() != mujoco.mj_version():
            raise RuntimeError('native distance helper MuJoCo version mismatch')
        arguments = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                     ctypes.c_int, ctypes.c_double, ctypes.c_void_p]
        for name in ('rr_distances_f32', 'rr_distances_f64'):
            function = getattr(native, name)
            function.argtypes, function.restype = arguments, None
        native.rr_closest_f64.argtypes = arguments + [ctypes.c_void_p]
        native.rr_closest_f64.restype = None
        native.rr_min_columns_f32.argtypes = arguments[:5] + [ctypes.c_int] + arguments[5:]
        native.rr_min_columns_f32.restype = None
        return native
    except (OSError, RuntimeError, StopIteration, subprocess.SubprocessError) as error:
        _native_error = str(error)
        return None


def native_distance_status():
    native = _native_library()
    return {'available': native is not None, 'fallback_reason': _native_error}


class DistancePairs:
    """A checked, immutable list of native geom IDs for one model topology."""

    def __init__(self, first, second, ngeom, *, dtype=np.float64):
        self.first = np.array(first, dtype=np.int32, copy=True, order='C')
        self.second = np.array(second, dtype=np.int32, copy=True, order='C')
        self.ngeom, self.dtype = int(ngeom), np.dtype(dtype)
        if self.first.ndim != 1 or self.first.shape != self.second.shape:
            raise ValueError('distance pairs require equally sized one-dimensional IDs')
        if self.dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise ValueError('distance pairs require float32 or float64 output')
        if (np.any(self.first < 0) or np.any(self.second < 0)
                or np.any(self.first >= self.ngeom) or np.any(self.second >= self.ngeom)
                or np.any(self.first == self.second)):
            raise ValueError('distance pairs require distinct valid geom IDs')
        self.first.flags.writeable = self.second.flags.writeable = False

    def evaluate(self, model, data, cutoff):
        if model.ngeom != self.ngeom:
            raise ValueError('distance plan does not match model topology')
        output = np.empty(len(self.first), dtype=self.dtype)
        if not len(output):
            return output
        native = _native_library()
        if native is None:
            for index, (first, second) in enumerate(zip(self.first, self.second)):
                output[index] = mujoco.mj_geomDistance(model, data, int(first), int(second), cutoff, None)
        else:
            function = native.rr_distances_f32 if self.dtype == np.dtype('float32') else native.rr_distances_f64
            function(model._address, data._address, self.first.ctypes.data, self.second.ctypes.data,
                     len(output), cutoff, output.ctypes.data)
        return output

    def evaluate_contacts(self, model, data, cutoff):
        """Double-precision distances and nearest points, in identical pair order."""
        if model.ngeom != self.ngeom:
            raise ValueError('distance plan does not match model topology')
        distances = np.empty(len(self.first), dtype=np.float64)
        fromto = np.zeros((len(self.first), 6), dtype=np.float64)
        if len(distances):
            native = _native_library()
            if native is None:
                for i, (first, second) in enumerate(zip(self.first, self.second)):
                    distances[i] = mujoco.mj_geomDistance(
                        model, data, int(first), int(second), cutoff, fromto[i])
            else:
                native.rr_closest_f64(
                    model._address, data._address, self.first.ctypes.data,
                    self.second.ctypes.data, len(distances), cutoff,
                    distances.ctypes.data, fromto.ctypes.data)
        return distances, fromto

    def minimum_columns(self, model, data, cutoff, columns):
        """Return float32 column minima without allocating the pair matrix."""
        if model.ngeom != self.ngeom:
            raise ValueError('distance plan does not match model topology')
        if (self.dtype != np.dtype('float32') or not isinstance(columns, (int, np.integer))
                or columns < 1 or len(self.first) % columns):
            raise ValueError('column minima require a float32 rectangular pair plan')
        native = _native_library()
        if native is None:
            values = self.evaluate(model, data, cutoff).reshape(-1, columns)
            return (values.min(axis=0) if len(values)
                    else np.full(columns, np.inf, dtype=np.float32))
        output = np.empty(columns, dtype=np.float32)
        native.rr_min_columns_f32(model._address, data._address,
            self.first.ctypes.data, self.second.ctypes.data, len(self.first),
            columns, cutoff, output.ctypes.data)
        return output
