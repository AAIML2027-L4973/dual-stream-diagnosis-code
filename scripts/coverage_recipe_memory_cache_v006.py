"""Per-worker bounded RGB working cache; never deletes disk or source evidence.

Experimental adapter, not yet installed in the production training loader.
Resident cache bytes are capped; one bounded returned payload and decoder memory
are additional. Worker count multiplies the configured per-worker resident cap.
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import threading

import numpy as np

from scripts.coverage_frame_recipe_v006 import regenerate


def recipe_key(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify_pixels(pixels, recipe):
    if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8:
        raise ValueError('cache_requires_uint8_array')
    if pixels.shape != (len(recipe['frames']), 224, 224, 3):
        raise ValueError('cache_pixel_shape_mismatch')
    for pixel, expected in zip(pixels, recipe['frames']):
        if hashlib.sha256(pixel.tobytes()).hexdigest() != expected['pixel_sha256']:
            raise ValueError('cache_pixel_hash_mismatch')


class RecipeMemoryCache:
    def __init__(self, max_bytes=512_000_000, max_payload_bytes=200_000_000, loader=regenerate):
        if not 0 < max_bytes <= 1_000_000_000 or not 0 < max_payload_bytes <= 200_000_000:
            raise ValueError('bounded_cache_limits_required')
        self.max_bytes = max_bytes
        self.max_payload_bytes = max_payload_bytes
        self.loader = loader
        self.items = OrderedDict()
        self.resident_bytes = 0
        self.hits = self.misses = self.evictions = 0
        self.lock = threading.RLock()

    def get(self, recipe_path, *, expected_sha256):
        data = Path(recipe_path).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError('immutable_recipe_changed')
        recipe = json.loads(data)
        count = len(recipe['frames'])
        if count <= 0 or count*224*224*3 > self.max_payload_bytes:
            raise ValueError('bounded_payload_required')
        key = recipe_key(recipe)
        with self.lock:
            if key in self.items:
                pixels = self.items.pop(key)
                verify_pixels(pixels, recipe)
                self.items[key] = pixels
                self.hits += 1
            else:
                pixels = self.loader(recipe)
                verify_pixels(pixels, recipe)
                self.misses += 1
                # Store immutable bytes so returned arrays cannot mutate cache data.
                pixels = np.frombuffer(pixels.tobytes(), dtype=np.uint8).reshape(pixels.shape)
                if pixels.nbytes <= self.max_bytes:
                    while self.resident_bytes + pixels.nbytes > self.max_bytes:
                        _, removed = self.items.popitem(last=False)
                        self.resident_bytes -= removed.nbytes
                        self.evictions += 1
                    self.items[key] = pixels
                    self.resident_bytes += pixels.nbytes
            # Immutable result; callers copy before any in-place augmentation.
            return pixels

    def stats(self):
        with self.lock:
            return dict(resident_bytes=self.resident_bytes, limit_bytes=self.max_bytes,
                        entries=len(self.items), hits=self.hits, misses=self.misses,
                        evictions=self.evictions, disk_pixel_bytes_created=0)
