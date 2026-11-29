import os
import numpy as np

from cloudvolume import Bbox, CloudVolume
import cloudvolume.cacheservice as cs


def _make_cached_volume(tmp_path, name="vol", fill_value=7):
  vol_dir = str(tmp_path / f"{name}_src")
  cache_dir = str(tmp_path / f"{name}_cache")
  data = np.full((128, 128, 64), fill_value, dtype=np.uint8)
  CloudVolume.from_numpy(
    data,
    vol_path="file://" + vol_dir,
    resolution=(4, 4, 40),
    chunk_size=(64, 64, 64),
    layer_type="image",
    compress=False,
  )
  return CloudVolume(
    "file://" + vol_dir,
    cache=cache_dir,
    compress_cache=False,
    lru_bytes=0,
    fill_missing=True,
  )


def test_flush_invalidates_directory_cache(tmp_path):
  cv = _make_cached_volume(tmp_path, "flush")
  cv[0:128, 0:128, 0:64]
  cv[0:128, 0:128, 0:64]
  mip_dir = os.path.normpath(os.path.join(cv.cache.path, cv.key))
  assert mip_dir in cs.DIRECTORY_CACHE

  # Unrelated sibling prefix must not be evicted
  sibling_key = os.path.normpath(cv.cache.path) + "_other/4_4_40"
  cs.DIRECTORY_CACHE[sibling_key] = (0.0, [])
  try:
    cv.cache.flush()
    assert mip_dir not in cs.DIRECTORY_CACHE
    assert sibling_key in cs.DIRECTORY_CACHE
  finally:
    cs.DIRECTORY_CACHE.pop(sibling_key, None)


def test_flush_preserve_invalidates_directory_cache_and_refetches(tmp_path):
  cv = _make_cached_volume(tmp_path, "preserve", fill_value=7)
  cv[0:128, 0:128, 0:64]
  cv[0:128, 0:128, 0:64]
  mip_dir = os.path.normpath(os.path.join(cv.cache.path, cv.key))
  assert mip_dir in cs.DIRECTORY_CACHE

  # Simulate coarse directory mtime granularity (unchanged st_mtime after delete)
  st = os.stat(mip_dir)
  cv.cache.flush(preserve=Bbox((0, 0, 0), (64, 64, 64)))
  os.utime(mip_dir, ns=(st.st_atime_ns, st.st_mtime_ns))

  assert mip_dir not in cs.DIRECTORY_CACHE
  # Must refetch flushed chunk rather than returning silent zeros
  out = cv[64:128, 64:128, 0:64]
  assert np.all(out == 7)


def test_flush_region_invalidates_directory_cache(tmp_path):
  cv = _make_cached_volume(tmp_path, "region")
  cv[0:128, 0:128, 0:64]
  cv[0:128, 0:128, 0:64]
  mip_dir = os.path.normpath(os.path.join(cv.cache.path, cv.key))
  assert mip_dir in cs.DIRECTORY_CACHE

  cv.cache.flush_region(Bbox((0, 0, 0), (64, 64, 64)))
  assert mip_dir not in cs.DIRECTORY_CACHE


def test_put_and_delete_invalidate_directory_cache(tmp_path):
  cv = _make_cached_volume(tmp_path, "put_del")
  cv[0:64, 0:64, 0:64]
  cv[0:64, 0:64, 0:64]
  mip_dir = os.path.normpath(os.path.join(cv.cache.path, cv.key))
  assert mip_dir in cs.DIRECTORY_CACHE

  relpath = os.path.join(cv.key, "64-128_0-64_0-64")
  cv.cache.put([(relpath, b"\x07" * (64 * 64 * 64))])
  assert mip_dir not in cs.DIRECTORY_CACHE

  cv[0:64, 0:64, 0:64]
  assert mip_dir in cs.DIRECTORY_CACHE

  cv.cache.delete([relpath])
  assert mip_dir not in cs.DIRECTORY_CACHE
