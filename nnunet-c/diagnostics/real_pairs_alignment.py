#!/usr/bin/env python3
"""E1a, part B6: alignment of every pair in world coordinates (read only, in memory).

For each pair of the pair list:

  * the box both series cover: the voxels of each series whose centres lie inside
    the grid of the other;
  * inside that box, the centroid in world mm of the bone mask (HU > 300) of each
    series, and their difference (thick minus thin: vector and length);
  * a rigid registration (SimpleITK) of the two series in world coordinates:
    translation in mm and rotation in degrees of the thick series relative to
    the thin one.

"moved" = translation above 1.0 mm or rotation above 1.0 degree. The bone
centroids are reported and decide nothing: a thresholded mask of 5 mm slices is
not the mask of thin slices, so their centroids differ without any motion.

World coordinates are those of the NIfTI affine as nibabel reads it (RAS+ mm; the
sform when it is set). Every series is used with its full affine, so a gantry
tilt stored as a sheared affine is honoured.

How the registration is done (each choice was measured on the phantom of the
self-test, which prints the numbers):

  * the thick series stays on its own slices and is never interpolated between
    them. Its voxels are averaged in-plane to samples of at most 2 mm; a sheared
    lattice (gantry tilt) is made orthogonal by resampling every slice inside
    its own plane, because SimpleITK cannot hold a sheared grid. It is the
    fixed image: its samples are the samples of the metric;
  * the thin series is the moving image. It is given the slice profile of the
    thick series (averaged along the slice normal of the thick series over the
    distance between the thick slice planes, less, in quadrature, what its own
    samples already average; the slice thickness is taken to be the slice
    spacing) and is put on a 1 mm grid parallel to the world axes;
  * the metric is the correlation of the HU values over every sample of the
    thick series that lies well inside the thin series (no random sampling:
    nothing depends on a seed);
  * two stages, starting at the identity: a regular-step gradient descent over
    two levels (linear interpolation) finds the neighbourhood; Powell's method
    with B-spline interpolation then finds the optimum. Only the first level of
    stage 1 touches the thick series (ITK smooths both images with a Gaussian of
    2 mm and takes every second sample); the result is that of stage 2, which
    reads the thick samples as they are.

Limits: one rigid transform for everything in the common coverage, so whatever
does not move with the head (table, head holder) pulls the result towards "no
motion"; and the phantom of the self-test has no noise and one reconstruction
kernel. The correlation at the identity and after the registration is recorded
for every pair.

What was measured and rejected: (a) both series resampled to one 2 mm grid, the
thick one interpolated between its slices: a gantry tilt of 12 degree without
any motion read as a rotation of 0.34 degree; (b) the thin series sampled on
the very lattice of the thick one: rotations about in-plane axes were
underrated (2 degree read as 0.45 degree), because two images that share a
sampling lattice correlate best where the lattices coincide; (c) the thin
series on a 2 mm grid instead of 1 mm: 1.0 degree about the front-back axis
read as 1.20 degree (0.99 degree at 1 mm); (d) gradient descent alone: the
rotation stops unconverged (1.2 degree read as 1.4 to 1.7 degree); (e) linear
interpolation in the last stage: the metric has a spike wherever two grids
coincide; (f) the sharp thin series, without the slice profile: printed by the
self-test.

Written: one JSON per pair in ``nnunet-c/real_pairs/alignment/`` (git ignores the
folder). A record that exists is kept and not computed again, so an interrupted
run is continued by running the same command. No image is written.

    python3 nnunet-c/diagnostics/real_pairs_alignment.py
    python3 nnunet-c/diagnostics/real_pairs_alignment.py --only <pair_id>
    python3 nnunet-c/diagnostics/real_pairs_alignment.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import real_pairs as rp  # noqa: E402

HU_CLAMP = (-1000.0, 2000.0)     # padding values and metal are clamped before anything is averaged
HU_AIR_MAX = -500.0              # a CT in HU has air: a volume whose minimum is above this is not in HU
MIN_EXTENT_MM = 12.0             # the common box must be this large along every world axis
MIN_SAMPLES = 2000               # ... and hold this many samples of the thick series, after the margin
MARGIN_MM = 4.0                  # thick samples closer than this to the edge of the thin series are left out
PROFILE_STEP_MM = 0.5            # the slice profile is averaged over points this far apart, or closer
PROFILE_MIN_MM = 0.5             # a profile shorter than this is not applied
PROFILE_HAVE = 3.0               # block mean (1) and linear interpolation (2) of the thin samples: profile_length
# stage 1: regular-step gradient descent, linear interpolation
REG_LEVELS = ((2, 2.0), (1, 0.0))   # (shrink factor, smoothing sigma in mm) per level
REG_ITERATIONS = 200
REG_MIN_STEP = 1e-3
# stage 2: Powell, B-spline interpolation, full resolution; a unit step is 1 degree / 1 mm
POWELL_ITERATIONS = 10           # rounds over the six parameters
POWELL_LINE_ITERATIONS = 20
POWELL_STEP = 0.25               # first step of a line search: 0.25 degree / 0.25 mm
POWELL_STEP_TOL = 0.005          # a line search ends within 0.005 degree / 0.005 mm
POWELL_VALUE_TOL = 1e-7          # relative change of the correlation that ends the search
ACCURACY_MM = 0.1                # the self-test requires its phantoms to be measured within these of
ACCURACY_DEG = 0.1               # their true motion; a result this close to a threshold is "borderline"
WORLD = "RAS+ mm of the NIfTI affine as nibabel reads it"
DIRECTION = "thick minus thin: where a point of the thin series lies in the thick series"


class Skip(Exception):
    """This pair cannot be aligned; the message says why (recorded, not raised further)."""


# ── volumes ──────────────────────────────────────────────────────────
def load_volume(path: str) -> Dict:
    import nibabel as nib

    return volume_of(nib.load(path))


def volume_of(img) -> Dict:
    """The stored voxels of a nibabel image (not yet scaled to HU), the scaling
    of the file, and the affine."""
    import numpy as np

    hdr = img.header
    if hdr.get_data_dtype().fields is not None:
        raise Skip(f"not a scalar volume (dtype {hdr.get_data_dtype()})")
    shape = tuple(int(n) for n in img.shape)
    if len(shape) < 3 or any(n > 1 for n in shape[3:]) or min(shape[:3]) < 2:
        raise Skip(f"not one 3-D volume (shape {'x'.join(map(str, shape))})")
    slope, inter = rp.stored_scaling(img)
    proxy = img.dataobj
    raw = np.asanyarray(proxy.get_unscaled() if hasattr(proxy, "get_unscaled") else proxy)
    return make_volume(raw.reshape(shape[:3]), np.asarray(img.affine, dtype=float), slope, inter)


def make_volume(raw, affine, slope: float = 1.0, inter: float = 0.0) -> Dict:
    import numpy as np

    if slope < 0:
        raise Skip(f"negative intensity scaling (scl_slope {slope})")
    lo, hi = float(raw.min()), float(raw.max())
    return {"raw": raw, "affine": np.asarray(affine, dtype=float), "slope": float(slope), "inter": float(inter),
            "hu_min": lo * slope + inter, "hu_max": hi * slope + inter,
            "geometry": rp.geometry(affine, raw.shape)}


def index_map(a: Dict, b: Dict):
    """4x4 matrix taking voxel indices of A to voxel indices of B (through world mm)."""
    import numpy as np
    return np.linalg.inv(b["affine"]) @ a["affine"]


def box_in(a: Dict, b: Dict) -> Optional[Tuple]:
    """Index range of A (inclusive lo, hi per axis) that can hold voxels inside B's grid."""
    import numpy as np

    nb = np.array(b["raw"].shape, dtype=float)
    corners = np.array([[x, y, z, 1.0] for x in (-0.5, nb[0] - 0.5) for y in (-0.5, nb[1] - 0.5)
                        for z in (-0.5, nb[2] - 0.5)])
    ca = (np.linalg.inv(index_map(a, b)) @ corners.T)[:3]
    lo = np.maximum(np.ceil(ca.min(axis=1) - 1e-9), 0).astype(int)
    hi = np.minimum(np.floor(ca.max(axis=1) + 1e-9), np.array(a["raw"].shape) - 1).astype(int)
    return None if np.any(hi < lo) else (lo, hi)


def bone_centroid(a: Dict, b: Dict, hu: float = rp.BONE_HU, chunk: int = 32):
    """Centroid in world mm of the voxels of A above ``hu`` whose centres lie
    inside the grid of B, and how many they are."""
    import numpy as np

    box = box_in(a, b)
    if box is None:
        return None, 0
    lo, hi = box
    M = index_map(a, b)
    nb = np.array(b["raw"].shape, dtype=float)[:, None]
    thr = (hu - a["inter"]) / a["slope"]
    total, count = np.zeros(3), 0
    for k0 in range(int(lo[2]), int(hi[2]) + 1, chunk):
        k1 = min(k0 + chunk, int(hi[2]) + 1)
        idx = np.nonzero(a["raw"][lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, k0:k1] > thr)
        if idx[0].size == 0:
            continue
        ijk = np.stack([idx[0] + lo[0], idx[1] + lo[1], idx[2] + k0]).astype(np.float64)
        ib = M[:3, :3] @ ijk + M[:3, 3:4]
        ok = np.all((ib >= -0.5) & (ib < nb - 0.5), axis=0)
        total += ijk[:, ok].sum(axis=1)
        count += int(ok.sum())
    if count == 0:
        return None, 0
    c = total / count
    return a["affine"][:3, :3] @ c + a["affine"][:3, 3], count


def slices_in_common(thick: Dict, thin: Dict) -> int:
    """Slices of the thick series whose centre, on the central line of the series,
    lies inside the grid of the thin series."""
    import numpy as np

    g = thick["geometry"]
    n = thick["raw"].shape
    idx = np.zeros((4, n[g["slice_axis"]]))
    idx[3] = 1.0
    for ax in g["inplane_axes"]:
        idx[ax] = (n[ax] - 1) / 2.0
    idx[g["slice_axis"]] = np.arange(n[g["slice_axis"]])
    ib = (index_map(thick, thin) @ idx)[:3]
    nb = np.array(thin["raw"].shape, dtype=float)[:, None]
    return int(np.all((ib >= -0.5) & (ib < nb - 0.5), axis=0).sum())


# ── sampling grids ───────────────────────────────────────────────────
def block_grid(affine, shape, voxel_sizes, target: float, keep_axis: Optional[int] = None):
    """The grid of ``block_mean``, from the header alone: voxels per block along
    each array axis, the number of blocks, and the affine of the block centres."""
    import numpy as np

    f = [max(1, int(math.floor(target / s + 1e-6))) for s in voxel_sizes]
    if keep_axis is not None:
        f[keep_axis] = 1
    n = [int(shape[i]) // f[i] for i in range(3)]
    if min(n) < 1:
        raise Skip("a series is thinner than one sample of the registration grid")
    T = np.eye(4)
    for i in range(3):
        T[i, i], T[i, 3] = f[i], (f[i] - 1) / 2.0
    return f, n, np.asarray(affine, dtype=float) @ T


def block_mean(v: Dict, target: float = rp.REG_GRID_MM, keep_axis: Optional[int] = None):
    """HU averaged over blocks of whole voxels, as large as fit into ``target`` mm
    along each array axis, and the affine of the averaged grid. ``keep_axis`` is
    an array axis that is not averaged (the slice axis of the thick series)."""
    import numpy as np

    raw = v["raw"]
    f, n, A_blocks = block_grid(v["affine"], raw.shape, v["geometry"]["voxel_sizes"], target, keep_axis)
    bounds = sorted(((HU_CLAMP[0] - v["inter"]) / v["slope"], (HU_CLAMP[1] - v["inter"]) / v["slope"]))
    x = raw[:n[0] * f[0], :n[1] * f[1], :n[2] * f[2]]
    if np.issubdtype(raw.dtype, np.integer):
        info = np.iinfo(raw.dtype)
        lo = raw.dtype.type(min(max(math.ceil(bounds[0]), info.min), info.max))
        hi = raw.dtype.type(min(max(math.floor(bounds[1]), info.min), info.max))
    else:
        lo, hi = raw.dtype.type(bounds[0]), raw.dtype.type(bounds[1])
    x = np.clip(x, lo, hi)
    if f[0] > 1:
        x = x.reshape(n[0], f[0], x.shape[1], x.shape[2]).mean(axis=1, dtype=np.float32)
    if f[1] > 1:
        x = x.reshape(n[0], n[1], f[1], x.shape[2]).mean(axis=2, dtype=np.float32)
    if f[2] > 1:
        x = x.reshape(n[0], n[1], n[2], f[2]).mean(axis=3, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32) * np.float32(v["slope"]) + np.float32(v["inter"])
    return x, A_blocks


def world_bbox(affine, shape):
    import numpy as np

    n = np.array(shape, dtype=float)
    corners = np.array([[x, y, z, 1.0] for x in (-0.5, n[0] - 0.5) for y in (-0.5, n[1] - 0.5)
                        for z in (-0.5, n[2] - 0.5)])
    w = (np.asarray(affine) @ corners.T)[:3]
    return w.min(axis=1), w.max(axis=1)


def common_grid(boxes: Sequence[Tuple], spacing: float = rp.REG_THIN_GRID_MM):
    """Origin (centre of the first sample) and size of the grid that fills the
    box, parallel to the world axes, that every series' bounding box covers."""
    import numpy as np

    lo = np.max([b[0] for b in boxes], axis=0)
    hi = np.min([b[1] for b in boxes], axis=0)
    n = np.floor((hi - lo) / spacing + 1e-9).astype(int)
    if np.any(hi - lo < MIN_EXTENT_MM):
        raise Skip(f"no common coverage (the common box is {np.round(np.maximum(hi - lo, 0), 1).tolist()} mm)")
    origin = lo + (hi - lo - n * spacing) / 2.0 + spacing / 2.0
    return origin, n


def resample(x, affine, target, shape, normal=None, length: float = 0.0, border: float = 0.5):
    """``x`` (on ``affine``) at the voxel centres of the grid ``target`` (4x4) by
    linear interpolation, and the mask of the samples that lie inside the grid
    of ``x`` (``border`` 0.5: anywhere in its voxels; 0: between its voxel
    centres, where nothing is extrapolated).

    With ``normal`` and ``length``: every sample is the mean of ``x`` over
    ``length`` mm along ``normal`` (a slice profile; points at most
    PROFILE_STEP_MM apart), and the mask keeps the samples whose whole profile
    lies inside the grid of ``x``."""
    import numpy as np
    from scipy import ndimage

    M = np.linalg.inv(affine) @ np.asarray(target, dtype=float)   # target index -> index of x
    shape = tuple(int(v) for v in shape)
    half = np.zeros(3)
    offsets = [np.zeros(3)]
    if normal is not None and length >= PROFILE_MIN_MM:
        k = max(2, int(math.ceil(length / PROFILE_STEP_MM)))
        per_mm = np.linalg.inv(affine)[:3, :3] @ np.asarray(normal, dtype=float)   # index of x per mm
        offsets = [((i + 0.5) / k - 0.5) * length * per_mm for i in range(k)]
        half = 0.5 * length * per_mm
    out = np.zeros(shape, dtype=np.float32)
    for o in offsets:
        out += ndimage.affine_transform(x, M[:3, :3], offset=M[:3, 3] + o, output_shape=shape,
                                        order=1, mode="nearest", output=np.float32)
    out /= np.float32(len(offsets))
    ii, jj, kk = np.meshgrid(*[np.arange(v, dtype=np.float64) for v in shape], indexing="ij", sparse=True)
    valid = np.ones(shape, dtype=bool)
    for d in range(3):
        c = M[d, 0] * ii + M[d, 1] * jj + M[d, 2] * kk + M[d, 3]
        for end in ((c - half[d], c + half[d]) if half.any() else (c,)):
            valid &= (end >= -border - 1e-6) & (end <= x.shape[d] - 1 + border + 1e-6)
    return out, valid


def grid_affine(origin, spacing: float = rp.REG_THIN_GRID_MM):
    import numpy as np

    G = np.eye(4)
    G[:3, :3] *= spacing
    G[:3, 3] = origin
    return G


def to_grid(x, affine, origin, n, spacing: float = rp.REG_THIN_GRID_MM, normal=None, length: float = 0.0):
    """``x`` on the grid of ``common_grid`` (``resample``)."""
    return resample(x, affine, grid_affine(origin, spacing), n, normal=normal, length=length)


def slice_lattice(x, affine, g: Dict):
    """The series on an orthogonal lattice that keeps its slices.

    Axes: u (the first in-plane axis of the series), v (in the slice plane, at a
    right angle to u) and the slice normal; spacings: the in-plane voxel sizes
    and the distance between the slice planes. Every slice is resampled inside
    its own plane only, so nothing is interpolated between slices; for a
    lattice that is orthogonal already nothing is interpolated at all. (A
    gantry tilt shears the stored lattice, and SimpleITK cannot hold a sheared
    grid.) Returns the array (axes u, v, slice), its 4x4 affine, and the mask
    of the samples that lie between voxel centres of the stored grid."""
    T, shape = lattice_grid(affine, x.shape, g)
    out, valid = resample(x, np_affine(affine), T, shape, border=0.0)
    return out, T, valid


def np_affine(affine):
    import numpy as np
    return np.asarray(affine, dtype=float)


def lattice_grid(affine, shape, g: Dict):
    """The lattice of ``slice_lattice``, from the header alone: its 4x4 affine
    (columns u, v and the slice normal) and its shape (nu, nv, slices)."""
    import numpy as np

    A = np.asarray(affine, dtype=float)
    k = g["slice_axis"]
    a, b = g["inplane_axes"]
    nrm = np.asarray(g["normal"], dtype=float)
    sa = float(np.linalg.norm(A[:3, a]))
    u = A[:3, a] / sa
    v = np.cross(nrm, u)                                  # (u, v, normal) is right-handed
    sb = abs(float(A[:3, b] @ v))
    perp = float(A[:3, k] @ nrm)
    corners = []
    for ia in (-0.5, shape[a] - 0.5):
        for ib in (-0.5, shape[b] - 0.5):
            for ik in (0.0, shape[k] - 1.0):
                idx = np.zeros(4)
                idx[a], idx[b], idx[k], idx[3] = ia, ib, ik, 1.0
                corners.append((A @ idx)[:3])
    corners = np.array(corners)
    cu, cv = corners @ u, corners @ v
    nu = max(1, int(math.floor((cu.max() - cu.min()) / sa + 1e-6)))
    nv = max(1, int(math.floor((cv.max() - cv.min()) / sb + 1e-6)))
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = u * sa, v * sb, nrm * perp
    T[:3, 3] = (cu.min() + sa / 2.0) * u + (cv.min() + sb / 2.0) * v + float(A[:3, 3] @ nrm) * nrm
    return T, (nu, nv, int(shape[k]))


def profile_length(thick: Dict, thin_affine) -> float:
    """Length in mm over which the thin series is averaged along the slice normal
    of the thick series, so that it has the slice profile of the thick one: the
    distance between the thick slice planes, less (in quadrature) what the
    samples of the thin series on ``thin_affine`` already average along that
    normal. A voxel block of edge h averages like a slab of h (variance
    h^2/12), and the linear interpolation between samples h apart adds twice
    that (h^2/6): together a slab of h * sqrt(3)."""
    import numpy as np

    g = thick["geometry"]
    normal = np.asarray(g["normal"], dtype=float)
    cols = np.asarray(thin_affine, dtype=float)[:3, :3]
    have2 = PROFILE_HAVE * float(sum((cols[:, i] @ normal) ** 2 for i in range(3)))
    return math.sqrt(max(0.0, float(g["slice_spacing_perp_mm"]) ** 2 - have2))


# ── rigid registration ───────────────────────────────────────────────
def sitk_image(a, affine, dtype):
    """The image object the registration uses: the array (axes as the affine's
    columns) with spacing, origin and direction of the 4x4 ``affine``. The world
    is the affine's own (RAS+), for the fixed and the moving image alike."""
    import numpy as np
    import SimpleITK as sitk

    im = sitk.GetImageFromArray(np.ascontiguousarray(a.transpose(2, 1, 0)).astype(dtype))
    cols = np.asarray(affine, dtype=float)[:3, :3]
    size = np.linalg.norm(cols, axis=0)
    im.SetSpacing(tuple(float(v) for v in size))
    im.SetOrigin(tuple(float(v) for v in np.asarray(affine, dtype=float)[:3, 3]))
    im.SetDirection(tuple(float(v) for v in (cols / size).ravel()))
    return im


def register(thick, lattice, thick_valid, thin, thin_valid, origin, spacing: float = rp.REG_THIN_GRID_MM,
             threads: int = 4) -> Dict:
    """Rigid transform between the thick series on its own slices and the thin
    series on the common grid.

    ``thick`` on ``lattice`` (4x4, orthogonal: ``slice_lattice``) is the fixed
    image: its samples are the metric's samples and it is never interpolated.
    ``thin``, on the grid at ``origin`` and already carrying the slice profile of
    the thick series, is the moving image and is interpolated.

    Euler angles about the centre of the common grid; correlation of the HU
    values over every sample of the common coverage (no random sampling); start
    at the identity. Stage 1: regular-step gradient descent over REG_LEVELS with
    linear interpolation. Stage 2: Powell at full resolution with B-spline
    interpolation, from the result of stage 1 (and from the identity as well
    when stage 1 ended at a worse correlation than the identity; the better
    result is kept).

    Reported as thick minus thin: x_thick = R (x_thin - centre) + centre + t.
    """
    import numpy as np
    import SimpleITK as sitk
    from scipy import ndimage

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(threads))
    G = grid_affine(origin, spacing)
    margin = max(2, int(round(MARGIN_MM / spacing)))
    core = ndimage.binary_erosion(thin_valid, iterations=margin)
    seen, inside = resample(core.astype(np.float32), G, lattice, thick.shape)
    fixed_mask = thick_valid & inside & (seen > 0.999)       # thick samples well inside the thin series
    moving_mask = ndimage.binary_erosion(thin_valid, iterations=margin // 2)
    if int(fixed_mask.sum()) < MIN_SAMPLES:
        raise Skip(f"common coverage too small to register ({int(fixed_mask.sum())} samples of the thick series)")

    image = sitk_image
    f = image(np.where(thick_valid, thick, HU_CLAMP[0]), lattice, np.float32)
    m = image(np.where(thin_valid, thin, HU_CLAMP[0]), G, np.float32)
    fm, mm = image(fixed_mask, lattice, np.uint8), image(moving_mask, G, np.uint8)
    centre = np.asarray(origin, dtype=float) + spacing * (np.array(thin.shape) - 1) / 2.0
    full = ((1, 0.0),)

    def method(levels, interpolator):
        R = sitk.ImageRegistrationMethod()
        R.SetMetricAsCorrelation()
        R.SetMetricSamplingStrategy(R.NONE)
        R.SetMetricFixedMask(fm)
        R.SetMetricMovingMask(mm)
        R.SetInterpolator(interpolator)
        R.SetShrinkFactorsPerLevel([lv[0] for lv in levels])
        R.SetSmoothingSigmasPerLevel([lv[1] for lv in levels])
        R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        return R

    def euler(params=(0.0,) * 6):
        t = sitk.Euler3DTransform()
        t.SetCenter(tuple(float(v) for v in centre))
        t.SetParameters(tuple(float(v) for v in params))
        return t

    def metric_at(params) -> float:
        R = method(full, sitk.sitkBSpline)
        R.SetInitialTransform(euler(params), inPlace=False)
        return float(R.MetricEvaluate(f, m))

    def powell(params):
        t = euler(params)
        R = method(full, sitk.sitkBSpline)
        R.SetOptimizerAsPowell(numberOfIterations=POWELL_ITERATIONS, maximumLineIterations=POWELL_LINE_ITERATIONS,
                               stepLength=POWELL_STEP, stepTolerance=POWELL_STEP_TOL,
                               valueTolerance=POWELL_VALUE_TOL)
        R.SetOptimizerScales([math.degrees(1.0)] * 3 + [1.0] * 3)   # a unit step: 1 degree, 1 mm
        R.SetInitialTransform(t, inPlace=True)
        R.Execute(f, m)
        return tuple(t.GetParameters()), int(R.GetOptimizerIteration()), R.GetOptimizerStopConditionDescription()

    def thick_minus_thin(params):
        """ITK's transform takes a point of the fixed image (thick) to the moving
        image (thin); its inverse about the same centre is what is reported."""
        tx = euler(params)
        Rm = np.array(tx.GetMatrix(), dtype=float).reshape(3, 3).T
        t = -Rm @ np.array(tx.GetTranslation(), dtype=float)
        inv = sitk.Euler3DTransform()
        inv.SetCenter(tuple(float(v) for v in centre))
        inv.SetMatrix(tuple(float(v) for v in Rm.ravel()))
        inv.SetTranslation(tuple(float(v) for v in t))
        angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Rm) - 1.0) / 2.0))))
        return Rm, t, angle, [math.degrees(v) for v in (inv.GetAngleX(), inv.GetAngleY(), inv.GetAngleZ())]

    metric_identity = metric_at((0.0,) * 6)
    t1 = euler()
    R = method(REG_LEVELS, sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=REG_MIN_STEP,
                                               numberOfIterations=REG_ITERATIONS, relaxationFactor=0.5,
                                               gradientMagnitudeTolerance=1e-8)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetInitialTransform(t1, inPlace=True)
    R.Execute(f, m)
    stage1 = tuple(t1.GetParameters())
    metric_stage1 = metric_at(stage1)

    params, rounds, stop = powell(stage1)
    metric_final, start = metric_at(params), "stage 1"
    if metric_stage1 > metric_identity:                    # the metric is minimised: stage 1 made it worse
        p2, r2, s2 = powell((0.0,) * 6)
        v2 = metric_at(p2)
        if v2 < metric_final:
            params, rounds, stop, metric_final, start = p2, r2, s2, v2, "identity"

    Rm, t, angle, angles = thick_minus_thin(params)
    _, t_s1, angle_s1, _ = thick_minus_thin(stage1)
    half = spacing * np.array(thin.shape) / 2.0
    corners = np.array([[sx * half[0], sy * half[1], sz * half[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    disp = (Rm @ corners.T).T + t - corners
    return {
        "reg_tx": float(t[0]), "reg_ty": float(t[1]), "reg_tz": float(t[2]),
        "reg_translation_mm": float(np.linalg.norm(t)),
        "reg_rx_deg": angles[0], "reg_ry_deg": angles[1], "reg_rz_deg": angles[2],
        "reg_rotation_deg": float(angle),
        "reg_max_displacement_mm": float(np.max(np.linalg.norm(disp, axis=1))),
        "reg_matrix": [[float(v) for v in row] for row in Rm],
        "reg_convention": "x_thick = R (x_thin - centre) + centre + t",
        "reg_metric_identity": metric_identity, "reg_metric_stage1": metric_stage1,
        "reg_metric_final": metric_final,
        "reg_stage1_translation_mm": float(np.linalg.norm(t_s1)), "reg_stage1_rotation_deg": float(angle_s1),
        "reg_powell_start": start, "reg_powell_rounds": rounds, "reg_stop": stop,
        "reg_centre": [float(v) for v in centre], "reg_samples": int(fixed_mask.sum()),
    }


# ── one pair ─────────────────────────────────────────────────────────
def align(thick: Dict, thin: Dict, threads: int = 4, profile: bool = True) -> Dict:
    """Bone centroids in the common box and the rigid transform of thick against
    thin. ``profile=False`` (self-test only) registers against the sharp thin series."""
    import numpy as np

    out: Dict = {"notes": []}
    for role, v in (("thick", thick), ("thin", thin)):
        g = v["geometry"]
        out[role] = {"shape": [int(n) for n in v["raw"].shape], "voxel_sizes": g["voxel_sizes"],
                     "slice_axis": g["slice_axis"], "tilt_deg": g["tilt_deg"], "oblique_deg": g["oblique_deg"],
                     "hu_min": v["hu_min"], "hu_max": v["hu_max"]}
        if v["hu_min"] > HU_AIR_MAX:
            raise Skip(f"the {role} series is not in HU (its minimum is {v['hu_min']:g})")
    if box_in(thick, thin) is None:
        raise Skip("no common coverage")
    out["thick_slices_in_common"] = slices_in_common(thick, thin)
    out["common_extent_slice_mm"] = out["thick_slices_in_common"] * thick["geometry"]["slice_spacing_mm"]

    c_thick, n_thick = bone_centroid(thick, thin)
    c_thin, n_thin = bone_centroid(thin, thick)
    out["bone_voxels_thick"], out["bone_voxels_thin"] = n_thick, n_thin
    out["bone_centroid_thick"] = None if c_thick is None else [float(v) for v in c_thick]
    out["bone_centroid_thin"] = None if c_thin is None else [float(v) for v in c_thin]
    if c_thick is None or c_thin is None:
        out["notes"].append(f"no voxel above {rp.BONE_HU:g} HU in the common box of a series: no bone centroid")
        d = [None, None, None]
        out["bone_centroid_diff_mm"] = None
    else:
        d = [float(v) for v in (c_thick - c_thin)]
        out["bone_centroid_diff_mm"] = float(np.linalg.norm(c_thick - c_thin))
    out["bone_centroid_dx"], out["bone_centroid_dy"], out["bone_centroid_dz"] = d

    xa, Aa = block_mean(thick, rp.REG_GRID_MM, keep_axis=thick["geometry"]["slice_axis"])
    xb, Ab = block_mean(thin, rp.REG_THIN_GRID_MM)
    origin, n = common_grid([world_bbox(Aa, xa.shape), world_bbox(Ab, xb.shape)])
    length = profile_length(thick, Ab) if profile else 0.0
    length = length if length >= PROFILE_MIN_MM else 0.0
    lat, L, lat_valid = slice_lattice(xa, Aa, thick["geometry"])     # the thick series, slices untouched
    soft, soft_valid = to_grid(xb, Ab, origin, n, normal=thick["geometry"]["normal"], length=length)
    del xa, xb
    out["grid_origin"], out["grid_shape"] = [float(v) for v in origin], [int(v) for v in n]
    out["thin_grid_mm"], out["thick_inplane_max_mm"] = rp.REG_THIN_GRID_MM, rp.REG_GRID_MM
    out["thick_lattice_shape"] = [int(v) for v in lat.shape]
    out["thick_lattice_spacing"] = [float(v) for v in np.linalg.norm(L[:3, :3], axis=0)]
    out["profile_mm"] = float(length)
    out.update(register(lat, L, lat_valid, soft, soft_valid, origin, threads=threads))
    out["moved"] = bool(rp.moved(out["reg_translation_mm"], out["reg_rotation_deg"]))
    if out["reg_metric_final"] > out["reg_metric_identity"] + 1e-6:
        out["notes"].append("the registration ended at a worse correlation than the identity")
    if out["reg_powell_start"] != "stage 1":
        out["notes"].append("stage 1 of the registration ended at a worse correlation than the identity; "
                            "the result is Powell's from the identity")
    if out["reg_powell_rounds"] >= POWELL_ITERATIONS:
        out["notes"].append(f"Powell used all {POWELL_ITERATIONS} rounds")
    return out


def borderline(translation_mm: float, rotation_deg: float) -> bool:
    """The flag "moved" would be another one at the other end of the accuracy the
    self-test shows (reported, decides nothing)."""
    return (rp.moved(translation_mm + ACCURACY_MM, rotation_deg + ACCURACY_DEG)
            != rp.moved(max(0.0, translation_mm - ACCURACY_MM), max(0.0, rotation_deg - ACCURACY_DEG)))


def record_path(pair_id: str, folder=rp.ALIGN_DIR) -> Path:
    return Path(folder) / f"{rp.safe_name(pair_id)}.json"


def load_records(pairs: Sequence[Dict], folder=rp.ALIGN_DIR) -> Dict[str, Dict]:
    """The alignment record of every pair; stops when one is missing or stale."""
    out, missing = {}, []
    for p in pairs:
        f = record_path(p["pair_id"], folder)
        if not f.is_file():
            missing.append(p["pair_id"])
            continue
        rec = ss.load_json(f)
        if (rec.get("pair_id"), rec.get("thick_path"), rec.get("thin_path")) != \
                (p["pair_id"], p["thick_path"], p["thin_path"]):
            raise ss.Stop(f"{f} is not the record of pair {p['pair_id']} of this pair list "
                          f"(other paths). Move it away and run the alignment again.")
        out[p["pair_id"]] = rec
    if missing:
        raise ss.Stop(f"no alignment record for {len(missing)} of {len(pairs)} pairs "
                      f"(e.g. {missing[:5]}). Run\n"
                      f"      python3 nnunet-c/diagnostics/real_pairs_alignment.py")
    return out


def one_line(rec: Dict) -> str:
    if rec["status"] != "ok":
        return f"NOT COMPUTED: {rec['error']}"
    c = rec["bone_centroid_diff_mm"]
    return (f"{'MOVED' if rec['moved'] else 'not moved'}  translation {rec['reg_translation_mm']:.2f} mm "
            f"({rec['reg_tx']:+.2f}, {rec['reg_ty']:+.2f}, {rec['reg_tz']:+.2f})  rotation "
            f"{rec['reg_rotation_deg']:.2f} deg  bone centroids "
            f"{'-' if c is None else f'{c:.2f} mm'}  correlation {-rec['reg_metric_identity']:.4f} -> "
            f"{-rec['reg_metric_final']:.4f}  thick slices in common {rec['thick_slices_in_common']}")


def run(csv_path: Path, folder: Path, only: Sequence[str], threads: int) -> int:
    try:
        import SimpleITK  # noqa: F401
    except ImportError:
        raise ss.Stop("SimpleITK is not installed here. Run this where nnunetv2 is installed "
                      "(nnunetv2 itself needs SimpleITK).")
    pairs = rp.read_pairs(csv_path)
    text, ok = rp.check_csv(pairs, with_d5=False)
    if not ok:
        print(text)
        raise ss.Stop("the pair list does not reproduce the counts of the task text; "
                      "run nnunet-c/diagnostics/real_pairs_csv_check.py and tell me before going on")
    rp.refuse_under_read_only_root(folder)
    unknown = sorted(set(only) - {p["pair_id"] for p in pairs})
    if unknown:
        raise ss.Stop(f"--only: not a pair_id of the pair list: {unknown}")
    todo = [p for p in pairs if not only or p["pair_id"] in only]
    folder.mkdir(parents=True, exist_ok=True)
    head = ss.git_head()
    print(f"[align] pair list {csv_path} (sha256 {ss.sha256_file(csv_path)[:16]}), code {head}")
    print(f"[align] rule B6: {rp.RULES['B6'][1]}")
    print(f"[align] world coordinates: {WORLD}; numbers are {DIRECTION}")
    print(f"[align] records: {folder} (an existing record is kept, not computed again)\n")

    recs: List[Dict] = []
    for i, p in enumerate(todo, start=1):
        f = record_path(p["pair_id"], folder)
        if f.is_file():
            rec = ss.load_json(f)
            if (rec.get("pair_id"), rec.get("thick_path"), rec.get("thin_path")) != \
                    (p["pair_id"], p["thick_path"], p["thin_path"]):
                raise ss.Stop(f"{f} is not the record of pair {p['pair_id']} of this pair list "
                              f"(other paths). Move it away and run this again.")
            tag = "kept"
        else:
            rec = {"pair_id": p["pair_id"], "thick_path": p["thick_path"], "thin_path": p["thin_path"],
                   "world": WORLD, "direction": DIRECTION, "code": head,
                   "date": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
            t0 = time.time()
            try:
                vols = {}
                for role in rp.ROLES:
                    if not os.path.exists(p[f"{role}_path"]):
                        raise Skip(f"{role} path does not exist")
                    try:
                        vols[role] = load_volume(p[f"{role}_path"])
                    except Skip as e:
                        raise Skip(f"{role}: {e}")
                    except Exception as e:  # noqa: BLE001
                        raise Skip(f"{role} cannot be read: {type(e).__name__}: {e}")
                rec.update(align(vols["thick"], vols["thin"], threads=threads))
                rec["status"] = "ok"
            except Skip as e:
                rec.update(status="error", error=str(e))
            except Exception as e:  # noqa: BLE001
                rec.update(status="error", error=f"{type(e).__name__}: {e}")
            rec["seconds"] = round(time.time() - t0, 1)
            tmp = f.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(rec, indent=1))
            os.replace(tmp, f)
            tag = "new"
        recs.append(rec)
        print(f"[align] {i}/{len(todo)} {p['pair_id']} ({tag}): {one_line(rec)}", flush=True)

    return summary(recs)


def summary(recs: Sequence[Dict]) -> int:
    import numpy as np

    good = [r for r in recs if r["status"] == "ok"]
    bad = [r for r in recs if r["status"] != "ok"]
    print(f"\n[align] {len(recs)} pairs: {len(good)} aligned, {len(bad)} not computed")
    if good:
        rows = []
        for name, key in (("translation mm", "reg_translation_mm"), ("rotation deg", "reg_rotation_deg"),
                          ("largest displacement in the common box mm", "reg_max_displacement_mm"),
                          ("bone centroid difference mm", "bone_centroid_diff_mm"),
                          ("correlation at the identity", "reg_metric_identity"),
                          ("correlation after registration", "reg_metric_final")):
            v = np.array([r[key] for r in good if r[key] is not None], dtype=float)
            if "correlation" in name:
                v = -v
            if v.size:
                rows.append([name, v.size] + [f"{np.percentile(v, q):.3f}" for q in (0, 25, 50, 75, 90, 100)])
        print(rp.table(["over the aligned pairs", "n", "min", "25 %", "median", "75 %", "90 %", "max"], rows))
        mv = [r for r in good if r["moved"]]
        print(f"\n[align] moved (translation above {rp.MOVED_MM} mm or rotation above {rp.MOVED_DEG} degree): "
              f"{len(mv)} of {len(good)}")
        if mv:
            print(rp.table(["pair_id", "translation mm", "tx", "ty", "tz", "rotation deg", "bone centroids mm"],
                           [[r["pair_id"], f"{r['reg_translation_mm']:.2f}", f"{r['reg_tx']:+.2f}",
                             f"{r['reg_ty']:+.2f}", f"{r['reg_tz']:+.2f}", f"{r['reg_rotation_deg']:.2f}",
                             "-" if r["bone_centroid_diff_mm"] is None else f"{r['bone_centroid_diff_mm']:.2f}"]
                            for r in mv]))
        noted = [r for r in good if r.get("notes")]
        if noted:
            print("\n[align] notes:")
            for r in noted:
                print(f"  {r['pair_id']}: {'; '.join(r['notes'])}")
    if bad:
        print("\n[align] not computed (S6):")
        print(rp.table(["pair_id", "why"], [[r["pair_id"], r["error"]] for r in bad]))
        print(f"STOP: {len(bad)} pair(s) could not be aligned")
        print("ALIGNMENT: records written, with STOP items")
        return 2
    print("ALIGNMENT: every pair has a record")
    return 0


# ── self-test: an analytic head, sampled as thick and thin series ────
def phantom_hu(x, y, z):
    """A head-like object in world mm: skull, brain, two orbits with globes, a
    sinus, and bone pieces placed without any symmetry."""
    import numpy as np

    hu = np.full(x.shape, -1000.0, dtype=np.float32)

    def ell(c, r):
        return ((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2 <= 1.0

    hu[ell((0, 0, 0), (70, 85, 78))] = 1000.0
    hu[ell((0, 0, 0), (64, 79, 72))] = 40.0
    hu[ell((-30, 62, -8), (15, 17, 15))] = -80.0
    hu[ell((32, 60, -6), (15, 17, 15))] = -80.0
    hu[ell((-30, 66, -8), (11, 11, 11))] = 15.0
    hu[ell((32, 64, -6), (11, 11, 11))] = 15.0
    hu[ell((2, 55, -34), (14, 12, 10))] = -1000.0
    hu[ell((-22, -18, 26), (9, 14, 7))] = 800.0
    hu[ell((25, 10, -30), (6, 22, 8))] = 900.0
    hu[ell((-5, -40, -20), (20, 6, 12))] = 700.0
    hu[ell((40, -30, 40), (8, 8, 16))] = 600.0
    return hu


def sample_series(affine, shape, thickness: float, motion=None, inter: float = 0.0) -> Dict:
    """The phantom as a scanner would store it on this grid: every voxel is the
    mean over the slice profile (``thickness`` along the normal of the slice
    plane). ``motion`` (4x4, rigid) is where the head is during this scan:
    x_head = motion @ x_phantom. Stored as integers with intercept ``inter``."""
    import numpy as np

    A = np.asarray(affine, dtype=float)
    g = rp.geometry(A, shape)
    normal = np.array(g["normal"])
    inv = np.eye(4) if motion is None else np.linalg.inv(motion)
    k_ax = g["slice_axis"]
    n_sub = max(2, int(math.ceil(thickness / 0.5)))
    offs = (np.arange(n_sub) + 0.5) / n_sub * thickness - thickness / 2.0
    out = np.empty(shape, dtype=np.float32)
    a, b = g["inplane_axes"]
    ia, ib = np.meshgrid(np.arange(shape[a], dtype=np.float64), np.arange(shape[b], dtype=np.float64), indexing="ij")
    for k in range(shape[k_ax]):
        idx = np.zeros((3,) + ia.shape)
        idx[a], idx[b], idx[k_ax] = ia, ib, k
        w = np.tensordot(A[:3, :3], idx, axes=1) + A[:3, 3][:, None, None]
        acc = np.zeros(ia.shape, dtype=np.float32)
        for o in offs:
            p = w + (o * normal)[:, None, None]
            q = np.tensordot(inv[:3, :3], p, axes=1) + inv[:3, 3][:, None, None]
            acc += phantom_hu(q[0].astype(np.float32), q[1].astype(np.float32), q[2].astype(np.float32))
        sl = [slice(None)] * 3
        sl[k_ax] = k
        out[tuple(sl)] = acc / n_sub
    raw = np.rint(out - inter).astype(np.int16)
    return make_volume(raw, A, 1.0, inter)


def _affine(vox, shape, centre, tilt_deg: float = 0.0, rot=None):
    """LAS grid (as dcm2niix writes axial CT) centred on ``centre``; ``tilt_deg``
    tilts the rows about x while the slices keep stepping along z (gantry tilt);
    ``rot`` rotates the whole grid."""
    import numpy as np

    M = np.diag([-vox[0], vox[1], vox[2]]).astype(float)
    if tilt_deg:
        t = math.radians(tilt_deg)
        M[:, 1] = vox[1] * np.array([0.0, math.cos(t), math.sin(t)])
    if rot is not None:
        M = rot @ M
    A = np.eye(4)
    A[:3, :3] = M
    A[:3, 3] = np.asarray(centre, dtype=float) - M @ ((np.array(shape) - 1) / 2.0)
    return A


def _rot(axis: int, deg: float):
    import numpy as np

    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def self_test(threads: int = 4) -> int:
    import numpy as np

    t_all = time.time()
    # ── arithmetic of the grids, on a linear ramp (exact) ────────────
    def ramp(A, shape):
        idx = np.indices(shape).reshape(3, -1).astype(float)
        w = A[:3, :3] @ idx + A[:3, 3:4]
        return (2.0 * w[0] - 3.0 * w[1] + 5.0 * w[2]).reshape(shape)

    A = _affine((0.45, 0.45, 5.0), (64, 60, 9), (3.0, -2.0, 7.0), tilt_deg=11.0)
    v = make_volume(np.rint(ramp(A, (64, 60, 9))).astype(np.int16), A, 1.0, 0.0)   # inside the HU clamp
    x, A2 = block_mean(v, 2.0)
    assert x.shape == (16, 15, 9), x.shape
    want = ramp(A2, x.shape)
    assert np.abs(x - want).max() < 0.51, np.abs(x - want).max()        # rounding of the stored integers
    origin, n = common_grid([world_bbox(A2, x.shape)], 2.0)
    g, valid = to_grid(x, A2, origin, n, 2.0)
    idx = np.indices(g.shape).reshape(3, -1).astype(float)
    w = origin[:, None] + 2.0 * idx
    want = (2.0 * w[0] - 3.0 * w[1] + 5.0 * w[2]).reshape(g.shape)
    core = np.zeros_like(valid)
    core[1:-1, 1:-1, 1:-1] = True
    assert valid.sum() > 500 and np.abs(g - want)[valid & core & _inside(x, A2, origin, n, 2.0)].max() < 0.6
    A1 = _affine((0.45, 0.45, 0.9), (64, 60, 9), (3.0, -2.0, 7.0))
    v1 = make_volume(np.rint(ramp(A1, (64, 60, 9))).astype(np.int16), A1, 1.0, 0.0)
    assert block_mean(v1, 2.0)[0].shape == (16, 15, 4)                    # two 0.9 mm slices fit into 2 mm ...
    x1, B1 = block_mean(v1, 2.0, keep_axis=v1["geometry"]["slice_axis"])
    assert x1.shape == (16, 15, 9) and np.abs(x1 - ramp(B1, x1.shape)).max() < 0.51   # ... but slices are kept
    print("[self-test] block mean and resampling of a sheared grid reproduce a linear ramp at the right "
          "world positions; the slice axis of the thick series is never averaged: OK")

    # ── the slice lattice: orthogonal, the slices untouched ───────────
    lat, T, ok = slice_lattice(x, A2, v["geometry"])
    cols = T[:3, :3]
    gram = cols.T @ cols
    assert np.abs(gram - np.diag(np.diag(gram))).max() < 1e-9 and np.linalg.det(cols) > 0
    assert abs(np.linalg.norm(cols[:, 2]) - 5.0 * math.cos(math.radians(11.0))) < 1e-9     # between slice planes
    assert abs(np.linalg.norm(cols[:, 0]) - 1.8) < 1e-9 and abs(np.linalg.norm(cols[:, 1]) - 1.8) < 1e-9
    assert lat.shape[2] == 9 and 0 < ok.sum() < ok.size                   # the corners of a sheared grid are outside
    assert np.abs(lat - ramp(T, lat.shape))[ok].max() < 0.6
    stack = np.broadcast_to(np.arange(9, dtype=np.float32), x.shape)      # every voxel holds its slice number
    lat_k, _, ok_k = slice_lattice(np.ascontiguousarray(stack), A2, v["geometry"])
    assert np.abs(lat_k - np.arange(9, dtype=np.float32))[ok_k].max() < 1e-4   # nothing is mixed between slices
    A0 = _affine((1.8, 1.8, 5.0), (16, 15, 9), (3.0, -2.0, 7.0))
    x0 = np.random.default_rng(0).normal(size=(16, 15, 9)).astype(np.float32)
    lat0, T0, ok0 = slice_lattice(x0, A0, rp.geometry(A0, x0.shape))
    assert ok0.all() and np.abs(lat0 - x0[:, ::-1, :]).max() < 1e-4       # an orthogonal grid: a copy (v runs backwards)
    idx0 = np.array([2.0, 3.0, 4.0, 1.0])
    assert np.abs(T0 @ idx0 - A0 @ np.array([2.0, 15 - 1 - 3.0, 4.0, 1.0])).max() < 1e-9
    print("[self-test] the lattice of the thick series: orthogonal, slice planes kept, a sheared grid resampled "
          "inside its slices only, an orthogonal grid copied: OK")

    # ── a file as nibabel loads it: the scaling is in the array proxy ──
    import nibabel as nib

    stored = (np.arange(6 * 5 * 4).reshape(6, 5, 4) * 30).astype(np.int16)        # 0 .. 3570
    vl = volume_of(rp.as_loaded_nifti(stored, np.diag([0.5, 0.5, 0.5, 1.0]), 1.0, -1024.0))
    assert (vl["slope"], vl["inter"]) == (1.0, -1024.0) and (vl["hu_min"], vl["hu_max"]) == (-1024.0, 2546.0), vl
    assert vl["raw"].dtype == np.int16 and np.array_equal(vl["raw"], stored)      # the stored values, untouched
    hu, _ = block_mean(vl, 0.5)
    assert np.abs(hu - np.clip(stored - 1024.0, *HU_CLAMP)).max() < 1e-3          # in HU, clamped
    vl = volume_of(rp.as_loaded_nifti(stored.astype(np.uint16), np.eye(4), 0.5, -1000.0))
    assert (vl["slope"], vl["inter"], vl["hu_min"], vl["hu_max"]) == (0.5, -1000.0, -1000.0, 785.0), vl
    hu, _ = block_mean(vl, 1.0)
    assert np.abs(hu - (stored * 0.5 - 1000.0)).max() < 1e-3
    vl = volume_of(nib.Nifti1Image(stored, np.eye(4)))                           # no scaling in the header
    assert (vl["slope"], vl["inter"], vl["hu_min"]) == (1.0, 0.0, 0.0)
    for img, word in ((nib.Nifti1Image(np.zeros((4, 4, 3, 2), np.int16), np.eye(4)), "not one 3-D volume"),
                      (rp.as_loaded_nifti(stored, np.eye(4), -1.0, 0.0), "negative intensity scaling")):
        try:
            volume_of(img)
        except Skip as e:
            assert word in str(e), e
        else:
            raise AssertionError(f"no Skip for {word}")
    print("[self-test] a file as nibabel loads it: scl_slope and scl_inter are read from the array proxy, the "
          "stored values are kept and turned into HU when they are averaged: OK")

    # ── a bone ball: centroid inside the common box ───────────────────
    Aa = _affine((1.0, 1.0, 1.0), (60, 60, 60), (0.0, 0.0, 0.0))
    idx = np.indices((60, 60, 60)).reshape(3, -1).astype(float)
    w = (Aa[:3, :3] @ idx + Aa[:3, 3:4])
    ball = ((w[0] - 4.0) ** 2 + (w[1] + 3.0) ** 2 + (w[2] - 2.0) ** 2 <= 15.0 ** 2).reshape(60, 60, 60)
    a = make_volume(np.where(ball, 1000, -1000).astype(np.int16), Aa)
    b_all = make_volume(np.full((80, 80, 16), -1000, np.int16), _affine((1.0, 1.0, 5.0), (80, 80, 16), (0.0, 0.0, 0.0)))
    c, cnt = bone_centroid(a, b_all)
    assert cnt == int(ball.sum()) and np.abs(c - np.array([4.0, -3.0, 2.0])).max() < 0.05, (c, cnt)
    b_half = make_volume(np.full((80, 80, 8), -1000, np.int16), _affine((1.0, 1.0, 5.0), (80, 80, 8), (0.0, 0.0, 22.0)))
    c, cnt = bone_centroid(a, b_half)                 # B covers z from 2 to 42: the upper half of the ball
    assert abs(c[2] - (2.0 + 3.0 * 15.0 / 8.0)) < 0.3 and abs(c[0] - 4.0) < 0.05, c
    c, cnt = bone_centroid(b_all, a)
    assert c is None and cnt == 0
    far = make_volume(np.full((10, 10, 10), -1000, np.int16), _affine((1.0, 1.0, 1.0), (10, 10, 10), (500.0, 0.0, 0.0)))
    assert box_in(a, far) is None
    print("[self-test] bone centroid of a ball, of the half of it another series covers, and of no bone: OK")

    # ── "moved" and "borderline" (arithmetic) ─────────────────────────
    assert not rp.moved(1.0, 1.0) and rp.moved(1.01, 0.0) and rp.moved(0.0, 1.01)     # "exceeds"
    assert borderline(0.95, 0.0) and borderline(1.05, 0.0) and borderline(0.2, 0.95) and borderline(0.2, 1.05)
    assert not borderline(0.5, 0.5) and not borderline(1.2, 0.0) and not borderline(0.0, 1.2)
    assert not borderline(0.95, 3.0)                  # moved by its rotation, whatever the translation
    print(f"[self-test] 'moved' is translation above {rp.MOVED_MM} mm or rotation above {rp.MOVED_DEG} degree; "
          f"'borderline' when {ACCURACY_MM} mm or {ACCURACY_DEG} degree more or less would change the flag: OK")

    # ── the phantom as a thin and as thick series ─────────────────────
    thin_shape, thin_vox = (222, 222, 220), (0.9, 0.9, 0.8)
    thick_shape, thick_vox = (222, 222, 30), (0.9, 0.9, 5.0)
    thin = sample_series(_affine(thin_vox, thin_shape, (1.5, -2.0, 0.6)), thin_shape, 0.8, inter=-1024.0)
    A_thick = _affine(thick_vox, thick_shape, (-1.0, 1.2, -1.7))

    def shift(v_):
        M = np.eye(4)
        M[:3, 3] = v_
        return M

    def about_origin(R):
        M = np.eye(4)
        M[:3, :3] = R
        return M

    half = thick_vox[2] / 2.0
    tilt = 12.0
    A_tilt = _affine(thick_vox, thick_shape, (-1.0, 1.2, -1.7), tilt_deg=tilt)
    tilted = sample_series(A_tilt, thick_shape, thick_vox[2] * math.cos(math.radians(tilt)))
    untilted_header = make_volume(tilted["raw"], A_thick)      # the same voxels, the tilt left out of the affine
    A_obl = _affine(thick_vox, thick_shape, (-1.0, 1.2, -1.7), rot=_rot(0, 8.0) @ _rot(2, 5.0))
    still = np.eye(4)
    # (name, thick series, where the head is during the thick scan (None: unknown), expected flag)
    cases = [
        ("no motion", sample_series(A_thick, thick_shape, 5.0), still, False),
        (f"moved by half a thick slice ({half} mm) along the slice axis",
         sample_series(A_thick, thick_shape, 5.0, motion=shift((0.0, 0.0, half))), shift((0.0, 0.0, half)), True),
        ("moved by 0.5 mm along the slice axis",
         sample_series(A_thick, thick_shape, 5.0, motion=shift((0.0, 0.0, 0.5))), shift((0.0, 0.0, 0.5)), False),
        ("moved by 1.5 mm in the slice plane",
         sample_series(A_thick, thick_shape, 5.0, motion=shift((1.5, 0.0, 0.0))), shift((1.5, 0.0, 0.0)), True),
        ("rotated by 2 degree about the left-right axis",
         sample_series(A_thick, thick_shape, 5.0, motion=about_origin(_rot(0, 2.0))), about_origin(_rot(0, 2.0)), True),
        ("rotated by 1.2 degree about the slice axis",
         sample_series(A_thick, thick_shape, 5.0, motion=about_origin(_rot(2, 1.2))), about_origin(_rot(2, 1.2)), True),
        ("rotated by 0.7 degree about the front-back axis",
         sample_series(A_thick, thick_shape, 5.0, motion=about_origin(_rot(1, 0.7))), about_origin(_rot(1, 0.7)), False),
        (f"gantry tilt {tilt:g} degree in the affine, no motion", tilted, still, False),
        (f"gantry tilt {tilt:g} degree in the affine, rotated by 0.7 degree about the front-back axis",
         sample_series(A_tilt, thick_shape, thick_vox[2] * math.cos(math.radians(tilt)),
                       motion=about_origin(_rot(1, 0.7))), about_origin(_rot(1, 0.7)), False),
        (f"gantry tilt {tilt:g} degree left out of the affine, no motion (must look moved)", untilted_header, None, True),
        ("oblique slices (grid rotated by 8 and 5 degree), no motion", sample_series(A_obl, thick_shape, 5.0), still, False),
    ]

    def errors(r, M):
        """Translation (mm) and rotation (degree) of the result against the true motion."""
        c = np.array(r["reg_centre"])
        t_true = M[:3, :3] @ c + M[:3, 3] - c
        t = np.array([r["reg_tx"], r["reg_ty"], r["reg_tz"]])
        D = np.array(r["reg_matrix"]) @ M[:3, :3].T
        return (float(np.linalg.norm(t - t_true)),
                math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(D) - 1.0) / 2.0)))))

    rows, res, worst = [], {}, [0.0, 0.0]
    for name, thick, M, want in cases:
        r = align(thick, thin, threads=threads)
        res[name] = r
        e = errors(r, M) if M is not None else None
        if e is not None:
            worst = [max(worst[0], e[0]), max(worst[1], e[1])]
        rows.append([name, f"{r['reg_translation_mm']:.2f}",
                     f"({r['reg_tx']:+.2f}, {r['reg_ty']:+.2f}, {r['reg_tz']:+.2f})", f"{r['reg_rotation_deg']:.2f}",
                     "-" if e is None else f"{e[0]:.2f} mm, {e[1]:.2f} deg",
                     f"{r['bone_centroid_diff_mm']:.2f}", f"{-r['reg_metric_identity']:.4f}",
                     f"{-r['reg_metric_final']:.4f}", "moved" if r["moved"] else "not moved",
                     "moved" if want else "not moved"])
    print(rp.table(["thick series against the same thin series", "translation mm", "(x, y, z)", "rotation deg",
                    "error against the true motion", "bone centroids mm", "corr. identity", "corr. final",
                    "flag", "expected"], rows))
    for (name, _, M, want), row in zip(cases, rows):
        assert res[name]["moved"] == want, f"{name}: flag {row[-2]}, expected {row[-1]}"
        if M is not None:
            e = errors(res[name], M)
            assert e[0] < ACCURACY_MM and e[1] < ACCURACY_DEG, f"{name}: error {e[0]:.3f} mm, {e[1]:.3f} degree"
    r = res[cases[1][0]]
    assert abs(r["reg_tz"] - half) < ACCURACY_MM and abs(r["bone_centroid_dz"] - half) < 1.0, r
    assert abs(res[cases[4][0]]["reg_rx_deg"] - 2.0) < ACCURACY_DEG
    assert abs(res[cases[5][0]]["reg_rz_deg"] - 1.2) < ACCURACY_DEG
    assert res[cases[0][0]]["thick_slices_in_common"] == 30
    assert abs(res[cases[0][0]]["profile_mm"] - math.sqrt(5.0 ** 2 - PROFILE_HAVE * 0.8 ** 2)) < 1e-6
    print(f"[self-test] largest error over the phantoms with a known motion: translation {worst[0]:.2f} mm, "
          f"rotation {worst[1]:.2f} degree (required: below {ACCURACY_MM} mm and {ACCURACY_DEG} degree)")
    print("[self-test] half a thick slice along the slice axis is flagged 'moved' (and measured as +2.5 mm "
          "along z, thick minus thin); a tilted affine without motion is not; the same voxels with the tilt "
          "left out of the affine are: OK")

    # ── why the thin series is given the slice profile of the thick one ──
    name, thick, M, _ = cases[4]
    sharp = align(thick, thin, threads=threads, profile=False)
    print(f"[self-test] {name}: measured {res[name]['reg_rotation_deg']:.2f} degree with the slice profile "
          f"(correlation {-res[name]['reg_metric_final']:.4f}), {sharp['reg_rotation_deg']:.2f} degree against "
          f"the sharp thin series (correlation {-sharp['reg_metric_final']:.4f})")
    assert sharp["profile_mm"] == 0.0 and res[name]["reg_metric_final"] < sharp["reg_metric_final"]

    # ── what cannot be aligned says why ───────────────────────────────
    for bad, word in ((make_volume(thin["raw"], thin["affine"], 1.0, 0.0), "not in HU"),
                      (make_volume(np.full((20, 20, 20), -1000, np.int16),
                                   _affine((1.0, 1.0, 1.0), (20, 20, 20), (900.0, 0.0, 0.0))), "no common coverage")):
        try:
            align(cases[0][1], bad, threads=threads)
        except Skip as e:
            assert word in str(e), e
        else:
            raise AssertionError(f"no Skip for {word}")
    print("[self-test] a series that is not in HU and a pair without common coverage are 'not computed', "
          "with the reason: OK")
    print(f"SELF-TEST PASS ({time.time() - t_all:.0f} s)")
    return 0


def _inside(x, affine, origin, n, spacing):
    """Samples of the grid that lie between voxel CENTRES of x (linear
    interpolation is exact there; beyond the outer centres it repeats the edge)."""
    import numpy as np

    M = np.linalg.inv(affine) @ grid_affine(origin, spacing)
    idx = np.indices(tuple(int(v) for v in n)).reshape(3, -1).astype(float)
    c = M[:3, :3] @ idx + M[:3, 3:4]
    ok = np.all((c >= 0) & (c <= np.array(x.shape)[:, None] - 1), axis=0)
    return ok.reshape(tuple(int(v) for v in n))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(rp.PAIR_CSV), help="the pair list (default: %(default)s)")
    ap.add_argument("--out-dir", default=str(rp.ALIGN_DIR), help="default: %(default)s")
    ap.add_argument("--only", action="append", default=[], help="a pair_id (may be repeated)")
    ap.add_argument("--threads", type=int, default=4, help="threads of the registration (default 4)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test(args.threads)
    return run(Path(args.csv), Path(args.out_dir), args.only, args.threads)


if __name__ == "__main__":
    sys.exit(main())
