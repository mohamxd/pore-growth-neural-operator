#!/usr/bin/env python3
"""
coupled_cfield_rollout_v6_time_extrapolation.py

V6 physics-structured coupled surrogate for reactive surface evolution.

Time-extrapolation experiment
-----------------------------
- Use ALL 75 trajectories: 5 geometries x 15 Pe/Da conditions.
- Train and validate ONLY on states/sequences with td <= 3000.
- No td > 3000 truth is used for optimization, validation, scheduler selection,
  early stopping, or long-rollout monitoring.
- After training, evaluate:
    (1) full autonomous rollout from td=0 to td=4000; and
    (2) isolated future rollout initialized from the TRUE td=3000 state and
        predicted autonomously to td=4000.
- The interval td > 3000 is therefore genuine temporal extrapolation.

V6 keeps the V5 physics structure and adds
------------------------------
1. Explicit flow operator:
       current geometry + Pe -> Ux(x,y), Uy(x,y)
   so Pe acts through transport instead of only as a generic latent condition.

2. Solver-based local growth target:
       vn_target = (cellMotionU . n) * vtk_time_scale / mean_initial_radius
   extracted from reactive_surface.vtp. The raw-topology diagnostic showed this
   matches geometry-derived interface normal velocity with corr~0.998 and R2~0.996.

3. Nonlocal boundary-competition interface law:
       close-to-surface internal C/U + coverage + curvature/orientation
       + Pe/Da + whole-boundary self-attention -> vn
   Each asperity can compare itself with competing upstream peaks, while the
   network still receives no geometry identity/template.

4. Physical regime separation:
   - Pe primarily conditions the flow operator.
   - Da and Da/Pe condition the reaction/interface operator.
   - Predicted U and C carry the local geometry-dependent physics.

5. Real coverage/chi from reactive_surface.vtp is used as a dynamic state.

6. Geometry is updated only through local normal velocity:
       x_next = x + vn * nx * dt
       y_next = y + vn * ny * dt
   followed by periodic angular reparameterization.

7. Concentration transition uses current/next predicted flow fields, current/next
   geometry, Pe/Da/DaPe, and coverage.

8. V6 keeps the 20-td coupled step, but the major change is not timestep.
   Growth features now use the trusted internal.vtu C/U at 0.01/0.02/0.04 r0,
   add fluid-validity and boundary-relative competition features, and apply
   global boundary attention before predicting vn.

9. reactive_surface.vtp C is explicitly excluded. The simulation author
   confirmed it is a solver working value, not physical concentration.

Expected data layout
--------------------
data_root/
  affine|similar|sinusoidal|sphere|triangle/
    velocity*/
      Pe...Da.../
        VTK/
          <state>_<raw_time>/
            internal.vtu
            boundary/reactive_surface.vtp

Raw VTK time = td * vtk_time_scale (default 1000).

Main outputs
------------
best_coupled_rollout_v6_holdout_<geometry>.pt
training_history.csv
rollout_metrics.csv
summary_by_td.csv
summary_final_by_geometry.csv
evaluation_summary.txt
geometry_holdout_summary_v6.txt
"""


from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset, RandomSampler


# =============================================================================
# Reproducibility / utilities
# =============================================================================


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("_") or "unknown"


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def mean_or_nan(vals: Sequence[Any]) -> float:
    out = []
    for v in vals:
        try:
            x = float(v)
        except Exception:
            continue
        if np.isfinite(x):
            out.append(x)
    return float(np.mean(out)) if out else float("nan")


# =============================================================================
# VTK discovery
# =============================================================================


@dataclass
class RunRecord:
    geometry: str
    velocity: str
    case_name: str
    trajectory_key: str
    raw_timestep: int
    run_dir: Path
    surface_vtp: Path
    internal_vtu: Path
    pe: float
    da: float


def parse_pe_da(case_name: str) -> Tuple[float, float]:
    m = re.search(r"Pe([0-9eE+\-.]+)Da([0-9eE+\-.]+)", case_name)
    if not m:
        raise ValueError(f"Could not parse Pe/Da from: {case_name}")
    return float(m.group(1)), float(m.group(2))


def parse_raw_timestep(name: str) -> int:
    m = re.search(r"(?:^|_)(\d+)$", name)
    if not m:
        raise ValueError(name)
    return int(m.group(1))


def discover_geometry_roots(data_root: Path) -> List[Tuple[str, Path]]:
    data_root = data_root.expanduser().resolve()
    if not data_root.exists():
        raise FileNotFoundError(f"data root does not exist: {data_root}")

    if list(data_root.glob("velocity*")):
        return [(data_root.name, data_root)]

    roots = []
    for child in sorted(p for p in data_root.iterdir() if p.is_dir()):
        if list(child.glob("velocity*")):
            roots.append((child.name, child.resolve()))
    if roots:
        return roots

    raise FileNotFoundError(
        f"Could not find geometry folders containing velocity* under {data_root}"
    )


def discover_requested_runs(
    data_root: Path,
    requested_tds: Sequence[int],
    vtk_time_scale: float,
) -> Dict[str, Dict[int, RunRecord]]:
    requested_raw = {int(round(td * vtk_time_scale)): int(td) for td in requested_tds}
    out: Dict[str, Dict[int, RunRecord]] = {}

    roots = discover_geometry_roots(data_root)
    print("[INFO] Geometry roots:")
    for g, p in roots:
        print(f"  {g}: {p}")

    for geometry, root in roots:
        for velocity_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for case_dir in sorted(p for p in velocity_dir.iterdir() if p.is_dir()):
                try:
                    pe, da = parse_pe_da(case_dir.name)
                except ValueError:
                    continue
                vtk_dir = case_dir / "VTK"
                if not vtk_dir.is_dir():
                    continue

                key = f"{geometry}|{velocity_dir.name}|{case_dir.name}"
                td_map: Dict[int, RunRecord] = {}
                for run_dir in vtk_dir.iterdir():
                    if not run_dir.is_dir():
                        continue
                    try:
                        raw = parse_raw_timestep(run_dir.name)
                    except ValueError:
                        continue
                    if raw not in requested_raw:
                        continue
                    surface = run_dir / "boundary" / "reactive_surface.vtp"
                    internal = run_dir / "internal.vtu"
                    if not surface.exists() or not internal.exists():
                        continue
                    td = requested_raw[raw]
                    td_map[td] = RunRecord(
                        geometry=geometry,
                        velocity=velocity_dir.name,
                        case_name=case_dir.name,
                        trajectory_key=key,
                        raw_timestep=raw,
                        run_dir=run_dir,
                        surface_vtp=surface,
                        internal_vtu=internal,
                        pe=pe,
                        da=da,
                    )
                if td_map:
                    out[key] = td_map
    return out


# =============================================================================
# VTK extraction / fixed-grid resampling
# =============================================================================


def import_pyvista():
    try:
        import pyvista as pv  # type: ignore
    except Exception as exc:
        raise ImportError(
            "pyvista/vtk are required. In the rt_surrogate environment install pyvista vtk."
        ) from exc
    return pv


def as_single_mesh(obj: Any) -> Any:
    pv = import_pyvista()
    if isinstance(obj, pv.MultiBlock):
        blocks = [b for b in obj if b is not None and getattr(b, "n_points", 0) > 0]
        if not blocks:
            raise ValueError("Empty MultiBlock")
        return blocks[0].merge(blocks[1:]) if len(blocks) > 1 else blocks[0]
    return obj


def read_mesh(path: Path) -> Any:
    pv = import_pyvista()
    return as_single_mesh(pv.read(str(path)))


def surface_points(path: Path) -> np.ndarray:
    m = read_mesh(path)
    pts = np.asarray(m.points, dtype=np.float64)
    if pts.size == 0:
        raise ValueError(f"No points in {path}")
    return pts


def periodic_bin_resample(
    theta: np.ndarray,
    values: np.ndarray,
    n_theta: int,
    reduce: str = "max",
) -> np.ndarray:
    """Bin arbitrary perimeter samples to a fixed angular grid and fill empty bins periodically."""
    theta = np.mod(theta, 2.0 * np.pi)
    values = np.asarray(values, dtype=np.float64)
    bins = np.floor(theta / (2.0 * np.pi) * n_theta).astype(int)
    bins = np.clip(bins, 0, n_theta - 1)

    out = np.full(n_theta, np.nan, dtype=np.float64)
    for b in range(n_theta):
        vals = values[bins == b]
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        if reduce == "mean":
            out[b] = np.mean(vals)
        elif reduce == "median":
            out[b] = np.median(vals)
        elif reduce == "min":
            out[b] = np.min(vals)
        else:
            out[b] = np.max(vals)

    if np.all(~np.isfinite(out)):
        raise ValueError("No finite values after angular resampling")

    idx = np.arange(n_theta)
    good = np.isfinite(out)
    if np.sum(good) == 1:
        out[:] = out[good][0]
        return out

    gi, gv = idx[good], out[good]
    ei = np.concatenate([gi - n_theta, gi, gi + n_theta])
    ev = np.concatenate([gv, gv, gv])
    order = np.argsort(ei)
    out[~good] = np.interp(idx[~good], ei[order], ev[order])
    return out


def radius_from_surface(path: Path, center_xy: np.ndarray, n_theta: int) -> np.ndarray:
    pts = surface_points(path)
    xy = pts[:, :2] - center_xy[None, :]
    theta = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2.0 * np.pi)
    r = np.sqrt(np.sum(xy ** 2, axis=1))
    return periodic_bin_resample(theta, r, n_theta=n_theta, reduce="max").astype(np.float32)


def scalarize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return arr.astype(np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0].astype(np.float64)
    raise ValueError(f"Expected scalar array; got shape {arr.shape}")


def vectorize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected vector array with >=2 components; got shape {arr.shape}")
    return arr.astype(np.float64)


def coverage_from_surface(
    path: Path,
    center_xy: np.ndarray,
    n_theta: int,
    candidates: Sequence[str],
) -> Tuple[np.ndarray, bool, str]:
    """Extract physical surface coverage/chi onto the fixed angular grid."""
    mesh = read_mesh(path)

    pmap = {str(k).lower(): str(k) for k in mesh.point_data.keys()}
    arr = None
    source = "fallback_ones"

    for c in candidates:
        if c.lower() in pmap:
            arr = scalarize(np.asarray(mesh.point_data[pmap[c.lower()]]))
            source = f"point:{pmap[c.lower()]}"
            break

    if arr is None:
        cmap = {str(k).lower(): str(k) for k in mesh.cell_data.keys()}
        for c in candidates:
            if c.lower() in cmap:
                name = cmap[c.lower()]
                pm = mesh.cell_data_to_point_data(pass_cell_data=False)
                pmap2 = {str(k).lower(): str(k) for k in pm.point_data.keys()}
                if name.lower() in pmap2:
                    mesh = pm
                    arr = scalarize(np.asarray(mesh.point_data[pmap2[name.lower()]]))
                    source = f"cell_to_point:{name}"
                    break

    if arr is None or len(arr) != mesh.n_points:
        return np.ones(n_theta, dtype=np.float32), False, "fallback_ones"

    pts = np.asarray(mesh.points, dtype=np.float64)
    xy = pts[:, :2] - center_xy[None, :]
    theta = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2.0 * np.pi)
    cov = periodic_bin_resample(theta, arr, n_theta=n_theta, reduce="mean")
    cov = np.clip(np.where(np.isfinite(cov), cov, 1.0), 0.0, 1.0).astype(np.float32)
    return cov, True, source


def _cell_field(mesh: Any, candidates: Sequence[str]) -> Tuple[Optional[np.ndarray], Optional[str]]:
    cmap = {str(k).lower(): str(k) for k in mesh.cell_data.keys()}
    for c in candidates:
        if c.lower() in cmap:
            name = cmap[c.lower()]
            return np.asarray(mesh.cell_data[name]), f"cell:{name}"

    pmap = {str(k).lower(): str(k) for k in mesh.point_data.keys()}
    for c in candidates:
        if c.lower() in pmap:
            name = pmap[c.lower()]
            converted = mesh.point_data_to_cell_data(pass_point_data=True)
            cmap2 = {str(k).lower(): str(k) for k in converted.cell_data.keys()}
            if name.lower() in cmap2:
                return np.asarray(converted.cell_data[cmap2[name.lower()]]), f"point_to_cell:{name}"
    return None, None


def solver_vn_from_surface(
    path: Path,
    center_xy: np.ndarray,
    scale_r0: float,
    n_theta: int,
    vtk_time_scale: float,
    motion_names: Sequence[str],
) -> Tuple[np.ndarray, bool, str]:
    """Extract solver interface normal velocity from reactive_surface cellMotionU.

    The V2 raw-topology diagnostic showed:
        geometry-derived normal velocity per td ~= 1000 * (cellMotionU . n)
    for raw-time-scale=1000.

    We therefore convert solver motion to normalized-radius units per td:
        vn_norm_per_td = (cellMotionU . n) * vtk_time_scale / scale_r0.
    """
    mesh = read_mesh(path)
    motion_arr, source = _cell_field(mesh, motion_names)
    if motion_arr is None:
        return np.zeros(n_theta, dtype=np.float32), False, "missing_motion"

    motion = vectorize(motion_arr)

    try:
        with_normals = mesh.compute_normals(
            cell_normals=True,
            point_normals=False,
            consistent_normals=False,
            auto_orient_normals=False,
            inplace=False,
        )
        normals = np.asarray(with_normals.cell_data["Normals"], dtype=np.float64)
    except Exception as exc:
        return np.zeros(n_theta, dtype=np.float32), False, f"normal_error:{exc}"

    centers = np.asarray(mesh.cell_centers().points, dtype=np.float64)
    if len(centers) != len(motion) or len(normals) != len(motion):
        return np.zeros(n_theta, dtype=np.float32), False, "cell_count_mismatch"

    nxy = normals[:, :2].copy()
    nmag = np.linalg.norm(nxy, axis=1)
    good = nmag > 1e-10
    nxy[good] /= nmag[good, None]
    nxy[~good] = np.nan

    radial = centers[:, :2] - center_xy[None, :]
    flip = np.sum(nxy * radial, axis=1) < 0.0
    nxy[flip] *= -1.0

    vn = motion[:, 0] * nxy[:, 0] + motion[:, 1] * nxy[:, 1]
    theta = np.mod(
        np.arctan2(centers[:, 1] - center_xy[1], centers[:, 0] - center_xy[0]),
        2.0 * np.pi,
    )
    finite = np.isfinite(vn) & np.isfinite(theta)
    if np.sum(finite) < max(8, n_theta // 8):
        return np.zeros(n_theta, dtype=np.float32), False, "insufficient_motion_cells"

    vn_ang = periodic_bin_resample(theta[finite], vn[finite], n_theta=n_theta, reduce="mean")
    vn_norm_td = vn_ang * float(vtk_time_scale) / max(float(scale_r0), 1e-12)
    return vn_norm_td.astype(np.float32), True, str(source or "cellMotionU")


def fill_invalid_nearest_2d(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Nearest-valid extension for computational concentration only."""
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(values)
    if np.all(valid):
        return values.copy()
    if not np.any(valid):
        raise ValueError("No valid pixels available for nearest extension")
    try:
        from scipy.ndimage import distance_transform_edt
    except Exception as exc:
        raise ImportError("scipy is required for nearest-valid concentration filling") from exc

    _, inds = distance_transform_edt(~valid, return_indices=True)
    return values[tuple(inds)]


def _find_point_name(mesh: Any, candidates: Sequence[str], vector: bool = False) -> str:
    pmap = {str(k).lower(): str(k) for k in mesh.point_data.keys()}
    for c in candidates:
        if c.lower() in pmap:
            name = pmap[c.lower()]
            arr = np.asarray(mesh.point_data[name])
            _ = vectorize(arr) if vector else scalarize(arr)
            return name
    raise ValueError(
        f"Could not find {'vector' if vector else 'scalar'} field {list(candidates)}; "
        f"point arrays={list(mesh.point_data.keys())}"
    )


def sample_internal_fields_to_fixed_grid(
    internal_vtu: Path,
    center_xy: np.ndarray,
    scale_r0: float,
    grid_size: int,
    grid_extent: float,
    c_names: Sequence[str],
    u_names: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Resample physical C and U onto the shared fixed local grid.

    C is nearest-valid extended for computational continuity.
    U is set to zero outside the physical fluid sample mask, consistent with
    no-slip solid regions and avoiding artificial velocity extension through the grain.
    """
    pv = import_pyvista()
    mesh = read_mesh(internal_vtu)

    # Make cell fields available as point fields while preserving existing point fields.
    meshp = mesh.cell_data_to_point_data(pass_cell_data=True)
    c_name = _find_point_name(meshp, c_names, vector=False)
    u_name = _find_point_name(meshp, u_names, vector=True)

    z_mid = 0.5 * (float(meshp.bounds[4]) + float(meshp.bounds[5]))
    q = np.linspace(-grid_extent, grid_extent, grid_size, dtype=np.float64)
    Xn, Yn = np.meshgrid(q, q, indexing="xy")
    X = center_xy[0] + scale_r0 * Xn
    Y = center_xy[1] + scale_r0 * Yn
    Z = np.full_like(X, z_mid)
    probe_points = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    sampled = pv.PolyData(probe_points).sample(
        meshp, pass_cell_data=False, pass_point_data=True
    )

    pmap = {str(k).lower(): str(k) for k in sampled.point_data.keys()}
    if c_name.lower() not in pmap or u_name.lower() not in pmap:
        raise ValueError(
            f"Required fields missing after sampling {internal_vtu}; "
            f"available={list(sampled.point_data.keys())}"
        )

    c = scalarize(np.asarray(sampled.point_data[pmap[c_name.lower()]])).reshape(grid_size, grid_size)
    u = vectorize(np.asarray(sampled.point_data[pmap[u_name.lower()]])).reshape(grid_size, grid_size, -1)

    if "vtkValidPointMask" in sampled.point_data:
        valid = np.asarray(sampled.point_data["vtkValidPointMask"]).reshape(grid_size, grid_size).astype(bool)
    else:
        valid = np.isfinite(c) & np.isfinite(u[..., 0]) & np.isfinite(u[..., 1])

    finite_valid = valid & np.isfinite(c) & np.isfinite(u[..., 0]) & np.isfinite(u[..., 1])
    if not np.any(finite_valid):
        raise ValueError(f"No valid C/U pixels sampled from {internal_vtu}")

    c_filled = fill_invalid_nearest_2d(c, finite_valid).astype(np.float32)

    u_xy = np.zeros((2, grid_size, grid_size), dtype=np.float32)
    u_xy[0, finite_valid] = u[..., 0][finite_valid].astype(np.float32)
    u_xy[1, finite_valid] = u[..., 1][finite_valid].astype(np.float32)

    stats = {
        "cmin": float(np.min(c[finite_valid])),
        "cmax": float(np.max(c[finite_valid])),
        "umax": float(np.max(np.sqrt(u[..., 0][finite_valid] ** 2 + u[..., 1][finite_valid] ** 2))),
    }
    return c_filled, u_xy, finite_valid.astype(np.uint8), stats


# =============================================================================
# Cache construction
# =============================================================================


def make_requested_tds(
    td_train_max: int,
    eval_max_td: int,
    state_stride_td: int,
    pair_gap_td: int,
) -> List[int]:
    train = list(range(0, td_train_max + 1, state_stride_td))
    eval_tds = list(range(0, eval_max_td + 1, pair_gap_td))
    return sorted(set(train + eval_tds))


def cache_signature(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "td_train_max": int(args.td_train_max),
        "eval_max_td": int(args.eval_max_td),
        "state_stride_td": int(args.state_stride_td),
        "pair_gap_td": int(args.pair_gap_td),
        "vtk_time_scale": float(args.vtk_time_scale),
        "n_theta": int(args.n_theta),
        "grid_size": int(args.grid_size),
        "grid_extent": float(args.grid_extent),
        "c_names": list(args.c_names),
        "u_names": list(args.u_names),
        "coverage_names": list(args.coverage_names),
        "motion_names": list(args.motion_names),
        "preprocessing_version": "v52_flow_C_coverage_solver_vn_dt20_2026_09_29",
    }


def build_or_reuse_cache(args: argparse.Namespace) -> Path:
    out_dir = ensure_dir(Path(args.out_dir))
    cache_dir = ensure_dir(Path(args.cache_dir)) if args.cache_dir else ensure_dir(out_dir / "cache")
    meta_file = cache_dir / "cache_meta.json"
    sig = cache_signature(args)

    if meta_file.exists() and not args.rebuild_cache:
        try:
            old = json.loads(meta_file.read_text())
            if old.get("signature") == sig and list(cache_dir.glob("traj_*.npz")):
                print(f"[INFO] Reusing compatible V5.2 physical-field cache: {cache_dir}")
                return cache_dir
            print("[INFO] Compatible physical-field cache signature changed; rebuilding.")
        except Exception:
            pass

    for p in cache_dir.glob("traj_*.npz"):
        p.unlink()

    requested_tds = make_requested_tds(
        args.td_train_max,
        args.eval_max_td,
        args.state_stride_td,
        args.pair_gap_td,
    )
    runs = discover_requested_runs(Path(args.data_root), requested_tds, args.vtk_time_scale)
    if not runs:
        raise RuntimeError("No trajectories found.")

    index_rows: List[Dict[str, Any]] = []
    traj_count = 0
    skipped = 0

    for _, (key, td_map) in enumerate(sorted(runs.items())):
        if 0 not in td_map:
            print(f"[WARN] Skip {key}: td=0 missing")
            skipped += 1
            continue

        rec0 = td_map[0]
        try:
            p0 = surface_points(rec0.surface_vtp)
            center = np.mean(p0[:, :2], axis=0)
            r0_phys = radius_from_surface(rec0.surface_vtp, center, args.n_theta)
            scale_r0 = float(np.mean(r0_phys))
            if not np.isfinite(scale_r0) or scale_r0 <= 0:
                raise ValueError("invalid mean r0")
            r0 = (r0_phys / scale_r0).astype(np.float32)
        except Exception as exc:
            print(f"[WARN] Skip {key}: initial geometry error: {exc}")
            skipped += 1
            continue

        tds_ok: List[int] = []
        r_all: List[np.ndarray] = []
        c_all: List[np.ndarray] = []
        u_all: List[np.ndarray] = []
        m_all: List[np.ndarray] = []
        cov_all: List[np.ndarray] = []
        cov_valid_all: List[int] = []
        vn_all: List[np.ndarray] = []
        vn_valid_all: List[int] = []
        cmin_all: List[float] = []
        cmax_all: List[float] = []
        umax_all: List[float] = []
        cov_sources: List[str] = []
        vn_sources: List[str] = []

        for td in requested_tds:
            rec = td_map.get(td)
            if rec is None:
                continue
            try:
                r_phys = radius_from_surface(rec.surface_vtp, center, args.n_theta)
                r_norm = (r_phys / scale_r0).astype(np.float32)

                c_grid, u_grid, valid, st = sample_internal_fields_to_fixed_grid(
                    rec.internal_vtu,
                    center_xy=center,
                    scale_r0=scale_r0,
                    grid_size=args.grid_size,
                    grid_extent=args.grid_extent,
                    c_names=args.c_names,
                    u_names=args.u_names,
                )

                cov, cov_ok, cov_source = coverage_from_surface(
                    rec.surface_vtp,
                    center,
                    args.n_theta,
                    args.coverage_names,
                )

                vn_solver, vn_ok, vn_source = solver_vn_from_surface(
                    rec.surface_vtp,
                    center_xy=center,
                    scale_r0=scale_r0,
                    n_theta=args.n_theta,
                    vtk_time_scale=args.vtk_time_scale,
                    motion_names=args.motion_names,
                )
            except Exception as exc:
                print(f"[WARN] {key} td={td}: {exc}")
                continue

            tds_ok.append(td)
            r_all.append(r_norm)
            c_all.append(c_grid)
            u_all.append(u_grid)
            m_all.append(valid)
            cov_all.append(cov)
            cov_valid_all.append(int(cov_ok))
            vn_all.append(vn_solver)
            vn_valid_all.append(int(vn_ok))
            cmin_all.append(st["cmin"])
            cmax_all.append(st["cmax"])
            umax_all.append(st["umax"])
            cov_sources.append(cov_source)
            vn_sources.append(vn_source)

        td_set = set(tds_ok)
        has_train_sequence = any(
            all((s + k * args.pair_gap_td) in td_set for k in range(args.rollout_steps + 1))
            for s in range(
                0,
                args.td_train_max - args.rollout_steps * args.pair_gap_td + 1,
                args.state_stride_td,
            )
        )
        if not has_train_sequence:
            print(
                f"[WARN] Skip {key}: insufficient cached states for a "
                f"{args.rollout_steps}-step training sequence"
            )
            skipped += 1
            continue

        cache_path = (
            cache_dir
            / f"traj_{traj_count:04d}_{safe_name(rec0.geometry)}_{safe_name(rec0.case_name)}.npz"
        )
        np.savez_compressed(
            cache_path,
            tds=np.asarray(tds_ok, dtype=np.int32),
            r=np.stack(r_all).astype(np.float32),
            c=np.stack(c_all).astype(np.float32),
            u=np.stack(u_all).astype(np.float32),
            valid=np.stack(m_all).astype(np.uint8),
            coverage=np.stack(cov_all).astype(np.float32),
            coverage_valid=np.asarray(cov_valid_all, dtype=np.uint8),
            vn_solver=np.stack(vn_all).astype(np.float32),
            vn_valid=np.asarray(vn_valid_all, dtype=np.uint8),
            r0=r0.astype(np.float32),
            center=center.astype(np.float64),
            scale_r0=np.asarray(scale_r0, dtype=np.float64),
            pe=np.asarray(rec0.pe, dtype=np.float64),
            da=np.asarray(rec0.da, dtype=np.float64),
            geometry=np.asarray(rec0.geometry),
            velocity=np.asarray(rec0.velocity),
            case_name=np.asarray(rec0.case_name),
            trajectory_key=np.asarray(key),
            cmin=np.asarray(cmin_all, dtype=np.float32),
            cmax=np.asarray(cmax_all, dtype=np.float32),
            umax=np.asarray(umax_all, dtype=np.float32),
        )

        index_rows.append(
            {
                "cache_file": cache_path.name,
                "trajectory_key": key,
                "geometry": rec0.geometry,
                "case_name": rec0.case_name,
                "pe": rec0.pe,
                "da": rec0.da,
                "n_states": len(tds_ok),
                "min_td": min(tds_ok),
                "max_td": max(tds_ok),
                "raw_c_min": float(np.nanmin(cmin_all)),
                "raw_c_max": float(np.nanmax(cmax_all)),
                "raw_u_max": float(np.nanmax(umax_all)),
                "coverage_states_available": int(np.sum(cov_valid_all)),
                "solver_vn_states_available": int(np.sum(vn_valid_all)),
                "coverage_sources": ";".join(sorted(set(cov_sources))),
                "vn_sources": ";".join(sorted(set(vn_sources))),
            }
        )

        traj_count += 1
        print(
            f"[CACHE] {traj_count:03d} {key} | states={len(tds_ok)} | "
            f"td={min(tds_ok)}..{max(tds_ok)} | "
            f"cov={sum(cov_valid_all)}/{len(cov_valid_all)} | "
            f"vn={sum(vn_valid_all)}/{len(vn_valid_all)}"
        )

    meta = {
        "signature": sig,
        "n_trajectories": traj_count,
        "skipped": skipped,
        "requested_tds": requested_tds,
        "coverage_states_available": int(
            sum(r.get("coverage_states_available", 0) for r in index_rows)
        ),
        "solver_vn_states_available": int(
            sum(r.get("solver_vn_states_available", 0) for r in index_rows)
        ),
    }
    meta_file.write_text(json.dumps(meta, indent=2))
    write_csv(cache_dir / "cache_index.csv", index_rows)

    print(f"[INFO] Physical-field cache complete: {traj_count} trajectories, skipped={skipped}")
    print(
        f"[INFO] Solver-vn available states: {meta['solver_vn_states_available']} | "
        f"coverage states: {meta['coverage_states_available']}"
    )
    return cache_dir


# =============================================================================
# In-memory trajectory store and dataset
# =============================================================================


@dataclass
class TrajectoryData:
    path: Path
    tds: np.ndarray
    r: np.ndarray
    c: np.ndarray
    u: np.ndarray
    valid: np.ndarray
    coverage: np.ndarray
    coverage_valid: np.ndarray
    vn_solver: np.ndarray
    vn_valid: np.ndarray
    r0: np.ndarray
    scale_r0: float
    pe: float
    da: float
    geometry: str
    velocity: str
    case_name: str
    trajectory_key: str
    td_to_idx: Dict[int, int]


def load_trajectories(cache_dir: Path) -> List[TrajectoryData]:
    trajectories: List[TrajectoryData] = []
    for path in sorted(cache_dir.glob("traj_*.npz")):
        z = np.load(path, allow_pickle=False)
        tds = z["tds"].astype(np.int32)
        trajectories.append(
            TrajectoryData(
                path=path,
                tds=tds,
                r=z["r"].astype(np.float32),
                c=z["c"].astype(np.float32),
                u=z["u"].astype(np.float32),
                valid=z["valid"].astype(np.uint8),
                coverage=z["coverage"].astype(np.float32),
                coverage_valid=z["coverage_valid"].astype(np.uint8),
                vn_solver=z["vn_solver"].astype(np.float32),
                vn_valid=z["vn_valid"].astype(np.uint8),
                r0=z["r0"].astype(np.float32),
                scale_r0=float(z["scale_r0"]),
                pe=float(z["pe"]),
                da=float(z["da"]),
                geometry=str(z["geometry"].item()),
                velocity=str(z["velocity"].item()),
                case_name=str(z["case_name"].item()),
                trajectory_key=str(z["trajectory_key"].item()),
                td_to_idx={int(td): i for i, td in enumerate(tds.tolist())},
            )
        )

    if not trajectories:
        raise RuntimeError(f"No compatible V5.2/V6 trajectory cache files in {cache_dir}")
    return trajectories


class RolloutSequenceDataset(Dataset):
    def __init__(
        self,
        trajectories: List[TrajectoryData],
        td_train_max: int,
        pair_gap_td: int,
        state_stride_td: int,
        rollout_steps: int,
    ):
        self.trajectories = trajectories
        self.pair_gap_td = int(pair_gap_td)
        self.rollout_steps = int(rollout_steps)
        self.samples: List[Tuple[int, int]] = []

        max_start = td_train_max - rollout_steps * pair_gap_td
        if max_start < 0:
            raise ValueError("rollout_steps*pair_gap_td exceeds td_train_max")

        for ti, tr in enumerate(trajectories):
            for start in range(0, max_start + 1, state_stride_td):
                needed = [start + k * pair_gap_td for k in range(rollout_steps + 1)]
                if all(td in tr.td_to_idx for td in needed):
                    self.samples.append((ti, start))

        if not self.samples:
            raise RuntimeError("No valid V6 rollout sequences found.")

        print(
            f"[INFO] V6 rollout sequences: {len(self.samples)} | "
            f"trajectories={len(trajectories)}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        ti, start = self.samples[index]
        tr = self.trajectories[ti]
        tds = [start + k * self.pair_gap_td for k in range(self.rollout_steps + 1)]
        inds = [tr.td_to_idx[td] for td in tds]

        return {
            "r": torch.from_numpy(tr.r[inds]),
            "c": torch.from_numpy(tr.c[inds]),
            "u": torch.from_numpy(tr.u[inds]),
            "valid": torch.from_numpy(tr.valid[inds].astype(np.float32)),
            "coverage": torch.from_numpy(tr.coverage[inds]),
            "coverage_valid": torch.from_numpy(
                tr.coverage_valid[inds].astype(np.float32)
            ),
            "vn_solver": torch.from_numpy(tr.vn_solver[inds]),
            "vn_valid": torch.from_numpy(tr.vn_valid[inds].astype(np.float32)),
            "r0": torch.from_numpy(tr.r0),
            "pe": torch.tensor(tr.pe, dtype=torch.float32),
            "da": torch.tensor(tr.da, dtype=torch.float32),
            "scale_r0": torch.tensor(tr.scale_r0, dtype=torch.float32),
            "start_td": torch.tensor(start, dtype=torch.float32),
            "traj_idx": torch.tensor(ti, dtype=torch.long),
        }


# =============================================================================
# FNO / local-operator building blocks
# =============================================================================


class PeriodicLocalBlock1d(nn.Module):
    """Periodic local-neighborhood residual block; no whole-boundary Fourier mixing."""
    def __init__(self, width: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.pad = dilation * (kernel_size // 2)
        self.conv = nn.Conv1d(
            width, width, kernel_size, dilation=dilation, padding=0
        )
        self.pw = nn.Conv1d(width, width, 1)
        self.norm = nn.GroupNorm(1, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.pad(x, (self.pad, self.pad), mode="circular")
        z = self.conv(z) + self.pw(x)
        return x + F.gelu(self.norm(z))


class BoundaryCompetitionOperator(nn.Module):
    """V6 boundary-wide interface operator.

    V5.x used only periodic local convolutions. That was sufficient to identify
    the broad upstream sector but systematically distributed growth across too
    many neighboring peaks. V6 keeps local physics extraction, then uses global
    self-attention over the entire periodic boundary so each asperity can compare
    its transport/reaction state with every competing asperity.

    IMPORTANT: this operator never uses reactive_surface.vtp C. All C features
    come from the trusted internal.vtu concentration field after fixed-grid
    resampling.
    """
    def __init__(
        self,
        local_channels: int,
        global_dim: int = 4,
        width: int = 96,
        local_blocks: int = 2,
        kernel_size: int = 5,
        attention_layers: int = 3,
        attention_heads: int = 8,
        attention_dropout: float = 0.0,
        global_scale: float = 0.50,
        vn_rate_scale: float = 1.0e-3,
        coverage_rate_scale: float = 1.0e-2,
    ):
        super().__init__()
        if width % attention_heads != 0:
            raise ValueError(
                f"growth width ({width}) must be divisible by attention heads "
                f"({attention_heads})"
            )
        self.global_scale = float(global_scale)
        self.vn_rate_scale = float(vn_rate_scale)
        self.coverage_rate_scale = float(coverage_rate_scale)

        self.lift = nn.Conv1d(local_channels, width, 1)
        self.global_mlp = nn.Sequential(
            nn.Linear(global_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
        )

        dilation_cycle = [1, 2, 4, 8]
        self.local_pre = nn.ModuleList([
            PeriodicLocalBlock1d(
                width,
                kernel_size=kernel_size,
                dilation=dilation_cycle[i % len(dilation_cycle)],
            )
            for i in range(local_blocks)
        ])

        enc_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=attention_heads,
            dim_feedforward=4 * width,
            dropout=attention_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.boundary_attention = nn.TransformerEncoder(
            enc_layer,
            num_layers=attention_layers,
            enable_nested_tensor=False,
        )

        # Mean+max boundary summary explicitly broadcasts winner/competition
        # context back to every point after attention.
        self.summary_mlp = nn.Sequential(
            nn.Linear(2 * width, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.post_norm = nn.GroupNorm(1, width)
        self.local_post = PeriodicLocalBlock1d(
            width, kernel_size=kernel_size, dilation=1
        )

        self.vn_head = nn.Sequential(
            nn.Conv1d(width, width, 1),
            nn.GELU(),
            nn.Conv1d(width, 1, 1),
        )
        self.coverage_head = nn.Sequential(
            nn.Conv1d(width, width, 1),
            nn.GELU(),
            nn.Conv1d(width, 1, 1),
        )

    def forward(
        self,
        x_local: torch.Tensor,
        x_global: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.lift(x_local)
        z = z + self.global_scale * self.global_mlp(x_global)[:, :, None]
        for block in self.local_pre:
            z = block(z)

        # [B,C,N] -> [B,N,C] for global boundary competition.
        za = self.boundary_attention(z.transpose(1, 2)).transpose(1, 2)
        z = 0.5 * z + 0.5 * za

        zmean = torch.mean(z, dim=-1)
        zmax = torch.amax(z, dim=-1)
        summary = self.summary_mlp(torch.cat([zmean, zmax], dim=1))[:, :, None]
        z = self.post_norm(z + summary)
        z = self.local_post(z)

        vn_rate = self.vn_rate_scale * torch.tanh(
            self.vn_head(z).squeeze(1)
        )
        coverage_rate = self.coverage_rate_scale * torch.tanh(
            self.coverage_head(z).squeeze(1)
        )
        return vn_rate, coverage_rate


class SpectralConv2d(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, modes1: int, modes2: int
    ):
        super().__init__()
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        scale = 1.0 / max(in_channels * out_channels, 1)
        self.w1 = nn.Parameter(
            scale
            * torch.randn(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                dtype=torch.cfloat,
            )
        )
        self.w2 = nn.Parameter(
            scale
            * torch.randn(
                in_channels,
                out_channels,
                self.modes1,
                self.modes2,
                dtype=torch.cfloat,
            )
        )

    @staticmethod
    def compl_mul2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", a, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        xf = torch.fft.rfft2(x)
        out = torch.zeros(
            b,
            self.w1.shape[1],
            h,
            w // 2 + 1,
            device=x.device,
            dtype=torch.cfloat,
        )
        m1 = min(self.modes1, h // 2, self.w1.shape[2])
        m2 = min(self.modes2, w // 2 + 1, self.w1.shape[3])
        out[:, :, :m1, :m2] = self.compl_mul2d(
            xf[:, :, :m1, :m2], self.w1[:, :, :m1, :m2]
        )
        out[:, :, -m1:, :m2] = self.compl_mul2d(
            xf[:, :, -m1:, :m2], self.w2[:, :, :m1, :m2]
        )
        return torch.fft.irfft2(out, s=(h, w))


class FNOBlock2d(nn.Module):
    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spec = SpectralConv2d(width, width, modes1, modes2)
        self.pw = nn.Conv2d(width, width, 1)
        self.norm = nn.GroupNorm(1, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(self.spec(x) + self.pw(x))
        return x + F.gelu(y)


class FNO2dOperator(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        width: int,
        modes: int,
        blocks: int,
    ):
        super().__init__()
        self.lift = nn.Conv2d(in_channels, width, 1)
        self.blocks = nn.ModuleList(
            [FNOBlock2d(width, modes, modes) for _ in range(blocks)]
        )
        self.head = nn.Sequential(
            nn.Conv2d(width, width, 1),
            nn.GELU(),
            nn.Conv2d(width, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.lift(x)
        for block in self.blocks:
            z = block(z)
        return self.head(z)


# =============================================================================
# Coupled V6 model
# =============================================================================


def periodic_grad_torch(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (
        torch.roll(x, -1, dims=-1) - torch.roll(x, 1, dims=-1)
    )


def corr_coeff_batch(
    pred: torch.Tensor,
    true: torch.Tensor,
    scale: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean per-sample Pearson correlation with numerically safe scaling.

    V5 used eps=1e-6 directly in variance space. For solver vn (~1e-5 to
    1e-4), that epsilon dominated the true variance and made the reported
    "correlation" loss stay near 1. V6 first scales the signal to O(1)
    and uses a much smaller epsilon.
    """
    sc = max(float(scale), 1e-12)
    p = pred / sc
    t = true / sc
    p = p - p.mean(dim=-1, keepdim=True)
    t = t - t.mean(dim=-1, keepdim=True)
    pvar = torch.mean(p * p, dim=-1)
    tvar = torch.mean(t * t, dim=-1)
    denom = torch.sqrt(torch.clamp(pvar * tvar, min=eps * eps))
    c = torch.mean(p * t, dim=-1) / denom
    valid = (tvar > eps).float()
    if torch.sum(valid) < 0.5:
        return pred.new_tensor(0.0)
    c = torch.clamp(c, -1.0, 1.0)
    return torch.sum(c * valid) / (torch.sum(valid) + eps)


def corr_loss_batch(
    pred: torch.Tensor,
    true: torch.Tensor,
    scale: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    return 1.0 - corr_coeff_batch(pred, true, scale=scale, eps=eps)


class CoupledRolloutModel(nn.Module):
    """V6: geometry -> flow -> boundary competition + transport -> next C.

    Physical role separation:
      * Pe conditions the 2-D flow operator.
      * U(x,y) and current C carry local transport information.
      * Da and Da/Pe condition local reaction/interface dynamics.
      * Growth target is the solver-exported normal interface velocity.
      * The model predicts velocity, never a final morphology directly.
    """

    def __init__(
        self,
        n_theta: int,
        grid_size: int,
        grid_extent: float,
        td_train_max: float,
        c_offsets: Sequence[float],
        growth_width: int,
        growth_blocks: int,
        growth_kernel: int,
        growth_attention_layers: int,
        growth_attention_heads: int,
        growth_attention_dropout: float,
        growth_global_scale: float,
        vn_rate_scale: float,
        coverage_rate_scale: float,
        flow_width: int,
        flow_modes: int,
        flow_blocks: int,
        flow_output_max: float,
        c_width: int,
        c_modes: int,
        c_blocks: int,
        c_output_max: float = 1.60,
        c_delta_scale: float = 0.25,
        max_normal_step: float = 0.15,
        min_normal_step: float = -0.08,
    ):
        super().__init__()
        self.n_theta = int(n_theta)
        self.grid_size = int(grid_size)
        self.grid_extent = float(grid_extent)
        self.td_train_max = float(td_train_max)
        self.c_offsets = [float(x) for x in c_offsets]
        if len(self.c_offsets) != 3:
            raise ValueError("V6 expects exactly three physical internal-C offsets")

        self.c_output_max = float(c_output_max)
        self.c_delta_scale = float(c_delta_scale)
        self.flow_output_max = float(flow_output_max)
        self.max_normal_step = float(max_normal_step)
        self.min_normal_step = float(min_normal_step)
        self.vn_rate_scale = float(vn_rate_scale)
        self.coverage_rate_scale = float(coverage_rate_scale)

        theta = torch.linspace(
            0.0, 2.0 * math.pi, self.n_theta + 1
        )[:-1]
        self.register_buffer("theta", theta)
        self.register_buffer("cos_theta", torch.cos(theta)[None, :])
        self.register_buffer("sin_theta", torch.sin(theta)[None, :])

        q = torch.linspace(
            -self.grid_extent, self.grid_extent, self.grid_size
        )
        Y, X = torch.meshgrid(q, q, indexing="ij")
        rho = torch.sqrt(X * X + Y * Y)
        ang = torch.remainder(torch.atan2(Y, X), 2.0 * math.pi)

        self.register_buffer("grid_x", X[None])
        self.register_buffer("grid_y", Y[None])
        self.register_buffer("grid_rho", rho[None])
        self.register_buffer("grid_angle", ang[None])
        self.register_buffer("grid_cos", torch.cos(ang)[None])
        self.register_buffer("grid_sin", torch.sin(ang)[None])

        # Flow branch: geometry/SDF + Pe -> Ux, Uy.
        # Channels: fluid, smooth_sdf, x, y, log10(Pe)
        self.flow_model = FNO2dOperator(
            in_channels=5,
            out_channels=2,
            width=flow_width,
            modes=flow_modes,
            blocks=flow_blocks,
        )

        # V6 boundary-growth channels (all C/U from trusted internal.vtu grid):
        # C1,C2,C3,dCdn,dCds                                  5
        # (Un,Ut,|U|) at each of 3 close outward offsets       9
        # offset-fluid-validity                                3
        # curvature,nx,ny,tx,ty                                5
        # coverage,dcoverage/ds                                2
        # thickness,dthickness/ds                              2
        # x,y,cos(theta),sin(theta)                            4
        # boundary-relative competition features               6
        # Total                                                36
        self.growth = BoundaryCompetitionOperator(
            local_channels=36,
            global_dim=4,  # logPe, logDa, log(Da/Pe), dt_norm
            width=growth_width,
            local_blocks=growth_blocks,
            kernel_size=growth_kernel,
            attention_layers=growth_attention_layers,
            attention_heads=growth_attention_heads,
            attention_dropout=growth_attention_dropout,
            global_scale=growth_global_scale,
            vn_rate_scale=vn_rate_scale,
            coverage_rate_scale=coverage_rate_scale,
        )

        # Transport branch input channels:
        # Ccurrent                                               1
        # Ucurrent x/y/speed                                     3
        # Unext x/y/speed                                        3
        # fluid current/next                                     2
        # smooth SDF current/next                                2
        # x/y                                                    2
        # logPe/logDa/log(Da/Pe)/dt                              4
        # coverage current/next narrow-band maps                 2
        # Total                                                  19
        self.c_model = FNO2dOperator(
            in_channels=19,
            out_channels=1,
            width=c_width,
            modes=c_modes,
            blocks=c_blocks,
        )

    # ------------------------------------------------------------------
    # Regime features
    # ------------------------------------------------------------------

    def regime_features(
        self, pe: torch.Tensor, da: torch.Tensor, dt_td: float
    ) -> torch.Tensor:
        logpe = torch.log10(torch.clamp(pe, min=1e-12))
        logda = torch.log10(torch.clamp(da, min=1e-12))
        logdape = logda - logpe
        dtn = torch.full_like(
            pe, float(dt_td) / max(self.td_train_max, 1.0)
        )
        return torch.stack([logpe, logda, logdape, dtn], dim=1)

    def growth_global_features(
        self, pe: torch.Tensor, da: torch.Tensor, dt_td: float
    ) -> torch.Tensor:
        # V6 keeps Pe explicit for the boundary-competition operator. U still
        # carries local transport, while direct Pe/Da conditioning identifies
        # the global regime in which winner-selection becomes strong.
        return self.regime_features(pe, da, dt_td)

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def interpolate_boundary_to_grid(
        self, v: torch.Tensor
    ) -> torch.Tensor:
        b, n = v.shape
        idxf = self.grid_angle * (float(n) / (2.0 * math.pi))
        i0 = torch.floor(idxf).long() % n
        i1 = (i0 + 1) % n
        w = idxf - torch.floor(idxf)

        i0b = i0.expand(b, -1, -1).reshape(b, -1)
        i1b = i1.expand(b, -1, -1).reshape(b, -1)
        v0 = torch.gather(v, 1, i0b).reshape(
            b, self.grid_size, self.grid_size
        )
        v1 = torch.gather(v, 1, i1b).reshape(
            b, self.grid_size, self.grid_size
        )
        return (1.0 - w) * v0 + w * v1

    def sdf_from_r(self, r: torch.Tensor) -> torch.Tensor:
        return self.grid_rho - self.interpolate_boundary_to_grid(r)

    def smooth_sdf(self, sdf: torch.Tensor) -> torch.Tensor:
        return torch.tanh(sdf / 0.15)

    def boundary_geometry(
        self, r: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        x = r * self.cos_theta
        y = r * self.sin_theta

        dx = periodic_grad_torch(x)
        dy = periodic_grad_torch(y)
        ddx = (
            torch.roll(x, -1, -1) - 2.0 * x + torch.roll(x, 1, -1)
        )
        ddy = (
            torch.roll(y, -1, -1) - 2.0 * y + torch.roll(y, 1, -1)
        )

        speed = torch.sqrt(dx * dx + dy * dy + 1e-8)
        tx = dx / speed
        ty = dy / speed

        # For counter-clockwise ordering, right normal is outward.
        nx = ty
        ny = -tx

        radial_dot = nx * x + ny * y
        flip = torch.where(radial_dot < 0.0, -torch.ones_like(nx), torch.ones_like(nx))
        nx = nx * flip
        ny = ny * flip

        curvature = (dx * ddy - dy * ddx) / torch.clamp(
            speed ** 3, min=1e-6
        )

        xp = torch.roll(x, 1, -1)
        yp = torch.roll(y, 1, -1)
        xn = torch.roll(x, -1, -1)
        yn = torch.roll(y, -1, -1)
        ds_prev = torch.sqrt((x - xp) ** 2 + (y - yp) ** 2 + 1e-8)
        ds_next = torch.sqrt((xn - x) ** 2 + (yn - y) ** 2 + 1e-8)
        ds = 0.5 * (ds_prev + ds_next)

        return x, y, tx, ty, nx, ny, curvature, ds

    def _periodic_reparameterize(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        b, _ = x.shape
        phi = torch.atan2(y, x)
        rad = torch.sqrt(x * x + y * y + 1e-10)
        outs: List[torch.Tensor] = []
        target = self.theta
        two_pi = 2.0 * math.pi

        for bi in range(b):
            ph = phi[bi]
            rr = rad[bi]
            d = ph[1:] - ph[:-1]
            jump = torch.where(
                d < -math.pi,
                torch.ones_like(d),
                torch.where(
                    d > math.pi, -torch.ones_like(d), torch.zeros_like(d)
                ),
            )
            corr = torch.cat(
                [
                    torch.zeros(
                        1, device=ph.device, dtype=ph.dtype
                    ),
                    torch.cumsum(jump, dim=0),
                ]
            ) * two_pi
            phu = ph + corr

            ext_phi = torch.cat(
                [phu - two_pi, phu, phu + two_pi], dim=0
            )
            ext_r = torch.cat([rr, rr, rr], dim=0)
            order = torch.argsort(ext_phi.detach())
            ps = ext_phi[order]
            rs = ext_r[order]

            idx1 = torch.searchsorted(
                ps.detach(), target
            ).clamp(1, ps.numel() - 1)
            idx0 = idx1 - 1

            p0 = ps[idx0]
            p1 = ps[idx1]
            r0v = rs[idx0]
            r1v = rs[idx1]
            w = (target - p0) / torch.clamp(p1 - p0, min=1e-6)
            outs.append((1.0 - w) * r0v + w * r1v)

        return torch.stack(outs, dim=0)

    def normal_update(
        self,
        r: torch.Tensor,
        normal_disp: torch.Tensor,
        r_floor: torch.Tensor,
    ) -> torch.Tensor:
        x, y, _, _, nx, ny, _, _ = self.boundary_geometry(r)
        xn = x + normal_disp * nx
        yn = y + normal_disp * ny
        rn = self._periodic_reparameterize(xn, yn)

        # V6: no hard r>=r0 floor. The cached simulation contains
        # physically/numerically valid local r-r0 < 0 values. A tiny positive
        # safety floor prevents invalid polar radii without suppressing valleys.
        return torch.clamp(rn, min=1.0e-4)

    def target_normal_displacement(
        self, r_current: torch.Tensor, r_target: torch.Tensor
    ) -> torch.Tensor:
        x, y, _, _, nx, ny, _, _ = self.boundary_geometry(r_current)
        xt = r_target * self.cos_theta
        yt = r_target * self.sin_theta
        return (xt - x) * nx + (yt - y) * ny

    # ------------------------------------------------------------------
    # Flow operator
    # ------------------------------------------------------------------

    def flow_input(
        self, r: torch.Tensor, pe: torch.Tensor
    ) -> torch.Tensor:
        b = r.shape[0]
        sdf = self.sdf_from_r(r)
        fluid = (sdf > 0.0).float()
        logpe = torch.log10(torch.clamp(pe, min=1e-12))
        lp = logpe[:, None, None].expand(
            b, self.grid_size, self.grid_size
        )

        return torch.stack(
            [
                fluid,
                self.smooth_sdf(sdf),
                self.grid_x.expand(b, -1, -1) / self.grid_extent,
                self.grid_y.expand(b, -1, -1) / self.grid_extent,
                lp,
            ],
            dim=1,
        )

    def predict_flow(
        self, r: torch.Tensor, pe: torch.Tensor
    ) -> torch.Tensor:
        sdf = self.sdf_from_r(r)
        fluid = (sdf > 0.0).float()
        raw = self.flow_model(self.flow_input(r, pe))
        u = self.flow_output_max * torch.tanh(raw)
        return u * fluid[:, None]

    # ------------------------------------------------------------------
    # Boundary sampling
    # ------------------------------------------------------------------

    def extend_c_inside_solid(
        self, c_grid: torch.Tensor, r: torch.Tensor
    ) -> torch.Tensor:
        b = c_grid.shape[0]
        sdf = self.sdf_from_r(r)
        rb = self.interpolate_boundary_to_grid(r)
        rho_sample = rb + float(self.c_offsets[0])

        xs = rho_sample * self.grid_cos.expand(b, -1, -1)
        ys = rho_sample * self.grid_sin.expand(b, -1, -1)
        grid = torch.stack(
            [
                torch.clamp(
                    xs / self.grid_extent, -1.0, 1.0
                ),
                torch.clamp(
                    ys / self.grid_extent, -1.0, 1.0
                ),
            ],
            dim=-1,
        )

        sampled = F.grid_sample(
            c_grid[:, None],
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0]
        return torch.where(sdf <= 0.0, sampled, c_grid)

    def _sample_scalar_offsets(
        self,
        grid_scalar: torch.Tensor,
        r: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        x, y, _, _, nx, ny, _, ds = self.boundary_geometry(r)
        vals: List[torch.Tensor] = []
        img = grid_scalar[:, None]

        for off in self.c_offsets:
            xs = x + off * nx
            ys = y + off * ny
            grid = torch.stack(
                [
                    torch.clamp(
                        xs / self.grid_extent, -1.0, 1.0
                    ),
                    torch.clamp(
                        ys / self.grid_extent, -1.0, 1.0
                    ),
                ],
                dim=-1,
            )[:, None]
            vals.append(
                F.grid_sample(
                    img,
                    grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                )[:, 0, 0]
            )
        return vals, ds

    def boundary_radius_at_xy(
        self,
        r: torch.Tensor,
        xq: torch.Tensor,
        yq: torch.Tensor,
    ) -> torch.Tensor:
        """Periodic linear interpolation of r(theta) at arbitrary query points."""
        n = r.shape[-1]
        phi = torch.remainder(torch.atan2(yq, xq), 2.0 * math.pi)
        idxf = phi * (float(n) / (2.0 * math.pi))
        i0 = torch.floor(idxf).long() % n
        i1 = (i0 + 1) % n
        w = idxf - torch.floor(idxf)
        r0q = torch.gather(r, 1, i0)
        r1q = torch.gather(r, 1, i1)
        return (1.0 - w) * r0q + w * r1q

    def offset_fluid_validity(self, r: torch.Tensor) -> List[torch.Tensor]:
        """Geometry-based validity of each outward normal sampling point.

        Values are soft in [0,1]. They distinguish genuine stagnation/low-U
        from a sample that geometrically re-enters the solid near sharp peaks.
        """
        x, y, _, _, nx, ny, _, _ = self.boundary_geometry(r)
        out: List[torch.Tensor] = []
        for off in self.c_offsets:
            xs = x + off * nx
            ys = y + off * ny
            rq = self.boundary_radius_at_xy(r, xs, ys)
            rho = torch.sqrt(xs * xs + ys * ys + 1e-10)
            sdfq = rho - rq
            out.append(torch.sigmoid(sdfq / 0.01))
        return out

    @staticmethod
    def boundary_relative(v: torch.Tensor) -> torch.Tensor:
        mu = torch.mean(v, dim=-1, keepdim=True)
        sd = torch.sqrt(torch.mean((v - mu) ** 2, dim=-1, keepdim=True) + 1e-6)
        return (v - mu) / sd

    def sample_c_at_boundary_offsets(
        self, c_grid: torch.Tensor, r: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        vals, ds = self._sample_scalar_offsets(c_grid, r)
        dcdn = (vals[2] - vals[0]) / max(
            self.c_offsets[2] - self.c_offsets[0], 1e-6
        )
        dcds = periodic_grad_torch(vals[0]) / torch.clamp(
            ds, min=1e-4
        )
        return vals[0], vals[1], vals[2], dcdn, dcds

    def sample_flow_at_boundary_offsets(
        self, u_grid: torch.Tensor, r: torch.Tensor
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        x, y, _, _, nx, ny, _, _ = self.boundary_geometry(r)
        ux_img = u_grid[:, 0:1]
        uy_img = u_grid[:, 1:2]
        out = []

        for off in self.c_offsets:
            xs = x + off * nx
            ys = y + off * ny
            grid = torch.stack(
                [
                    torch.clamp(
                        xs / self.grid_extent, -1.0, 1.0
                    ),
                    torch.clamp(
                        ys / self.grid_extent, -1.0, 1.0
                    ),
                ],
                dim=-1,
            )[:, None]

            ux = F.grid_sample(
                ux_img,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[:, 0, 0]
            uy = F.grid_sample(
                uy_img,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[:, 0, 0]

            # Local normal/tangent are from current surface.
            _, _, tx, ty, nx2, ny2, _, _ = self.boundary_geometry(r)
            un = ux * nx2 + uy * ny2
            ut = ux * tx + uy * ty
            speed = torch.sqrt(ux * ux + uy * uy + 1e-8)
            out.append((un, ut, speed))

        return out

    def local_growth_features(
        self,
        r: torch.Tensor,
        r0: torch.Tensor,
        c_grid: torch.Tensor,
        u_grid: torch.Tensor,
        coverage: torch.Tensor,
    ) -> torch.Tensor:
        x, y, tx, ty, nx, ny, curvature, ds = self.boundary_geometry(r)
        c1, c2, c3, dcdn, dcds = self.sample_c_at_boundary_offsets(
            c_grid, r
        )
        us = self.sample_flow_at_boundary_offsets(u_grid, r)
        validity = self.offset_fluid_validity(r)

        h = r - r0
        dhds = periodic_grad_torch(h) / torch.clamp(ds, min=1e-4)
        dcovds = periodic_grad_torch(coverage) / torch.clamp(ds, min=1e-4)
        kappa_feat = torch.tanh(curvature / 5.0)

        # Explicit boundary-relative features give attention a stable notion of
        # "winner vs neighbors/rest of grain" without encoding geometry ID.
        speed1 = us[0][2]
        rel = [
            self.boundary_relative(c1),
            self.boundary_relative(dcdn),
            self.boundary_relative(speed1),
            self.boundary_relative(h),
            self.boundary_relative(kappa_feat),
            self.boundary_relative(coverage),
        ]

        channels: List[torch.Tensor] = [c1, c2, c3, dcdn, dcds]
        for un, ut, sp in us:
            channels.extend([un, ut, sp])
        channels.extend(validity)
        channels.extend([
            kappa_feat,
            nx, ny, tx, ty,
            coverage, dcovds,
            h, dhds,
            x, y,
            self.cos_theta.expand_as(r),
            self.sin_theta.expand_as(r),
        ])
        channels.extend(rel)
        return torch.stack(channels, dim=1)

    def predict_interface_velocity(
        self,
        r: torch.Tensor,
        c_grid: torch.Tensor,
        coverage: torch.Tensor,
        r0: torch.Tensor,
        pe: torch.Tensor,
        da: torch.Tensor,
        dt_td: float,
        flow_override: Optional[torch.Tensor] = None,
        coverage_active: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if coverage_active is None:
            coverage_active = torch.ones(
                coverage.shape[0],
                1,
                device=coverage.device,
                dtype=coverage.dtype,
            )
        coverage_active = coverage_active.reshape(-1, 1).to(
            coverage.dtype
        )

        coverage_work = (
            coverage_active * coverage
            + (1.0 - coverage_active) * torch.ones_like(coverage)
        )
        c_work = self.extend_c_inside_solid(c_grid, r)
        u_work = (
            flow_override
            if flow_override is not None
            else self.predict_flow(r, pe)
        )

        local = self.local_growth_features(
            r, r0, c_work, u_work, coverage_work
        )
        gg = self.growth_global_features(pe, da, dt_td)
        vn_rate, coverage_rate = self.growth(local, gg)
        return vn_rate, coverage_rate, u_work

    # ------------------------------------------------------------------
    # C transport
    # ------------------------------------------------------------------

    def coverage_to_grid(
        self, coverage: torch.Tensor, r: torch.Tensor
    ) -> torch.Tensor:
        sdf = self.sdf_from_r(r)
        cov_ang = self.interpolate_boundary_to_grid(coverage)
        band = torch.exp(-torch.abs(sdf) / 0.20)
        return cov_ang * band

    def concentration_input(
        self,
        c_current: torch.Tensor,
        r_current: torch.Tensor,
        r_next: torch.Tensor,
        u_current: torch.Tensor,
        u_next: torch.Tensor,
        coverage_current: torch.Tensor,
        coverage_next: torch.Tensor,
        pe: torch.Tensor,
        da: torch.Tensor,
        dt_td: float,
    ) -> torch.Tensor:
        b = c_current.shape[0]
        sdf_cur = self.sdf_from_r(r_current)
        sdf_next = self.sdf_from_r(r_next)
        fluid_cur = (sdf_cur > 0.0).float()
        fluid_next = (sdf_next > 0.0).float()

        speed_cur = torch.sqrt(
            u_current[:, 0] ** 2 + u_current[:, 1] ** 2 + 1e-8
        )
        speed_next = torch.sqrt(
            u_next[:, 0] ** 2 + u_next[:, 1] ** 2 + 1e-8
        )

        g = self.regime_features(pe, da, dt_td)
        globals_2d = [
            g[:, j, None, None].expand(
                b, self.grid_size, self.grid_size
            )
            for j in range(4)
        ]

        cov_cur_grid = self.coverage_to_grid(
            coverage_current, r_current
        )
        cov_next_grid = self.coverage_to_grid(
            coverage_next, r_next
        )

        return torch.stack(
            [
                c_current,
                u_current[:, 0],
                u_current[:, 1],
                speed_cur,
                u_next[:, 0],
                u_next[:, 1],
                speed_next,
                fluid_cur,
                fluid_next,
                self.smooth_sdf(sdf_cur),
                self.smooth_sdf(sdf_next),
                self.grid_x.expand(b, -1, -1)
                / self.grid_extent,
                self.grid_y.expand(b, -1, -1)
                / self.grid_extent,
                globals_2d[0],
                globals_2d[1],
                globals_2d[2],
                globals_2d[3],
                cov_cur_grid,
                cov_next_grid,
            ],
            dim=1,
        )

    # ------------------------------------------------------------------
    # Shape metrics
    # ------------------------------------------------------------------

    def area_from_r(self, r: torch.Tensor) -> torch.Tensor:
        dtheta = 2.0 * math.pi / float(self.n_theta)
        return 0.5 * dtheta * torch.sum(r * r, dim=-1)

    def perimeter_from_r(self, r: torch.Tensor) -> torch.Tensor:
        x = r * self.cos_theta
        y = r * self.sin_theta
        return torch.sum(
            torch.sqrt(
                (torch.roll(x, -1, -1) - x) ** 2
                + (torch.roll(y, -1, -1) - y) ** 2
                + 1e-8
            ),
            dim=-1,
        )

    def curvature_from_r(self, r: torch.Tensor) -> torch.Tensor:
        return self.boundary_geometry(r)[6]

    # ------------------------------------------------------------------
    # One coupled step
    # ------------------------------------------------------------------

    def step(
        self,
        r_current: torch.Tensor,
        c_current: torch.Tensor,
        coverage_current: torch.Tensor,
        r0: torch.Tensor,
        pe: torch.Tensor,
        da: torch.Tensor,
        dt_td: float,
        coverage_active: Optional[torch.Tensor] = None,
        u_current_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if coverage_active is None:
            coverage_active = torch.ones(
                coverage_current.shape[0],
                1,
                device=coverage_current.device,
                dtype=coverage_current.dtype,
            )
        coverage_active = coverage_active.reshape(-1, 1).to(
            coverage_current.dtype
        )

        coverage_work = (
            coverage_active * coverage_current
            + (1.0 - coverage_active)
            * torch.ones_like(coverage_current)
        )

        c_work = self.extend_c_inside_solid(
            c_current, r_current
        )

        # 1) Pe + geometry -> local flow around current grain.
        # During a purely autonomous rollout the previous step already produced
        # u_next for exactly this geometry, so V6 can reuse it and avoid one
        # redundant 2-D flow-FNO call per step.
        u_current = (
            u_current_override
            if u_current_override is not None
            else self.predict_flow(r_current, pe)
        )

        # 2) Current transport/reaction state -> interface normal velocity.
        vn_rate, coverage_rate, _ = self.predict_interface_velocity(
            r_current,
            c_work,
            coverage_work,
            r0,
            pe,
            da,
            dt_td,
            flow_override=u_current,
            coverage_active=coverage_active,
        )

        normal_disp = torch.clamp(
            vn_rate * float(dt_td),
            min=self.min_normal_step,
            max=self.max_normal_step,
        )
        r_next = self.normal_update(
            r_current, normal_disp, r0
        )

        coverage_next_pred = torch.clamp(
            coverage_work + coverage_rate * float(dt_td),
            0.0,
            1.0,
        )
        coverage_next = (
            coverage_active * coverage_next_pred
            + (1.0 - coverage_active)
            * torch.ones_like(coverage_next_pred)
        )

        # 3) Recompute flow for the evolved obstacle.
        u_next = self.predict_flow(r_next, pe)

        # 4) U + reaction regime + geometry transition -> next C.
        cin = self.concentration_input(
            c_work,
            r_current,
            r_next,
            u_current,
            u_next,
            coverage_work,
            coverage_next,
            pe,
            da,
            dt_td,
        )
        dc = self.c_delta_scale * torch.tanh(
            self.c_model(cin)[:, 0]
        )
        c_next_raw = torch.clamp(
            c_work + dc, min=0.0, max=self.c_output_max
        )
        c_next = self.extend_c_inside_solid(
            c_next_raw, r_next
        )

        sdf_next = self.sdf_from_r(r_next)
        return {
            "r_next": r_next,
            "h_next": r_next - r0,
            "c_next": c_next,
            "coverage_next": coverage_next,
            "vn_rate": vn_rate,
            "coverage_rate": coverage_rate,
            "normal_disp": normal_disp,
            "u_current": u_current,
            "u_next": u_next,
            "sdf_next": sdf_next,
            "fluid_next": (sdf_next > 0.0).float(),
        }


# =============================================================================
# Losses and rollout training
# =============================================================================


def masked_l1(
    pred: torch.Tensor,
    true: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    w = mask.float()
    return torch.sum(torch.abs(pred - true) * w) / (
        torch.sum(w) + eps
    )


def masked_vector_l1(
    pred: torch.Tensor,
    true: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    # pred/true: [B,C,H,W], mask: [B,H,W]
    w = mask[:, None].float()
    return torch.sum(torch.abs(pred - true) * w) / (
        torch.sum(w) * pred.shape[1] + eps
    )


def spatial_gradients_2d(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Centered x/y gradients with replicated non-periodic boundaries."""
    xp = F.pad(x[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    dx = 0.5 * (xp[:, 1:-1, 2:] - xp[:, 1:-1, :-2])
    dy = 0.5 * (xp[:, 2:, 1:-1] - xp[:, :-2, 1:-1])
    return dx, dy


def laplacian_2d(x: torch.Tensor) -> torch.Tensor:
    xp = F.pad(x[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    return (
        xp[:, 1:-1, 2:] + xp[:, 1:-1, :-2]
        + xp[:, 2:, 1:-1] + xp[:, :-2, 1:-1]
        - 4.0 * x
    )


def _maybe_perturb_state(
    r: torch.Tensor,
    c: torch.Tensor,
    coverage: torch.Tensor,
    r0: torch.Tensor,
    prob: float,
    shape_std: float,
    c_std: float,
    coverage_std: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if prob <= 0.0:
        return r, c, coverage

    b, _ = r.shape
    use = (
        torch.rand(b, 1, device=r.device) < prob
    ).float()

    rn = torch.randn_like(r)
    rn = F.avg_pool1d(
        F.pad(rn[:, None], (4, 4), mode="circular"),
        9,
        stride=1,
    )[:, 0]
    rn = rn / (rn.std(dim=-1, keepdim=True) + 1e-6)

    # V6: do not impose r >= r0. Cached truth contains small but real
    # excursions below the initial radial profile. Keep only a numerical
    # positivity floor on radius.
    r2 = torch.clamp(
        r + use * shape_std * rn,
        min=1.0e-4,
    )
    c2 = torch.clamp(
        c
        + use[:, :, None]
        * c_std
        * torch.randn_like(c),
        min=0.0,
    )
    cov2 = torch.clamp(
        coverage
        + use
        * coverage_std
        * torch.randn_like(coverage),
        0.0,
        1.0,
    )
    return r2, c2, cov2


def rollout_loss(
    model: CoupledRolloutModel,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    pair_gap_td: int,
    teacher_prob: float,
    w_shape: float,
    w_shape_corr: float,
    w_solver_vn: float,
    w_solver_vn_corr: float,
    w_vn_winner: float,
    w_vn_contrast: float,
    w_disp: float,
    w_curvature: float,
    w_area: float,
    w_perimeter: float,
    w_coverage: float,
    w_coverage_rate: float,
    w_flow: float,
    w_flow_boundary: float,
    w_c_all: float,
    w_c_near: float,
    w_c_boundary: float,
    w_c_grad: float,
    w_c_lap: float,
    near_band: float,
    flow_supervision_every: int,
    step_loss_weights: Sequence[float],
    augment: bool,
    state_noise_prob: float,
    shape_noise_std: float,
    c_noise_std: float,
    coverage_noise_std: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    r_true_seq = batch["r"].to(device, non_blocking=True)
    c_true_seq = batch["c"].to(device, non_blocking=True)
    u_true_seq = batch["u"].to(device, non_blocking=True)
    valid_seq = batch["valid"].to(device, non_blocking=True)
    cov_true_seq = batch["coverage"].to(device, non_blocking=True)
    cov_valid_seq = batch["coverage_valid"].to(device, non_blocking=True)
    vn_true_seq = batch["vn_solver"].to(device, non_blocking=True)
    vn_valid_seq = batch["vn_valid"].to(device, non_blocking=True)

    r0 = batch["r0"].to(device, non_blocking=True)
    pe = batch["pe"].to(device, non_blocking=True)
    da = batch["da"].to(device, non_blocking=True)

    kmax = r_true_seq.shape[1] - 1
    r_state = r_true_seq[:, 0]
    c_state = c_true_seq[:, 0]
    cov_state = cov_true_seq[:, 0]

    weights = list(float(x) for x in step_loss_weights)
    if len(weights) != kmax:
        raise ValueError(
            f"step_loss_weights has {len(weights)} entries but rollout has {kmax} steps"
        )

    total = r_state.new_tensor(0.0)
    keys = [
        "shape_l1", "shape_corr_loss", "shape_corr",
        "solver_vn", "solver_vn_corr_loss", "solver_vn_corr",
        "vn_winner", "vn_contrast",
        "disp", "curvature", "area", "perimeter",
        "coverage", "coverage_rate", "flow", "flow_boundary",
        "c_all", "c_near", "c_boundary", "c_grad", "c_lap",
    ]
    sums = {k: 0.0 for k in keys}

    for k in range(kmax):
        if k > 0 and teacher_prob > 0.0:
            b = r_state.shape[0]
            use_true = (torch.rand(b, 1, device=device) < teacher_prob).float()
            r_state = use_true * r_true_seq[:, k] + (1.0 - use_true) * r_state
            c_state = (
                use_true[:, :, None] * c_true_seq[:, k]
                + (1.0 - use_true[:, :, None]) * c_state
            )
            cov_state = use_true * cov_true_seq[:, k] + (1.0 - use_true) * cov_state

        if augment:
            r_state, c_state, cov_state = _maybe_perturb_state(
                r_state, c_state, cov_state, r0,
                state_noise_prob, shape_noise_std, c_noise_std, coverage_noise_std,
            )

        # A. Physics supervision on TRUE current state.
        r_phys = r_true_seq[:, k]
        c_phys = c_true_seq[:, k]
        u_phys = u_true_seq[:, k]
        cov_phys = cov_true_seq[:, k]
        cov_active_phys = cov_valid_seq[:, k].reshape(-1, 1)

        vn_aux, coverage_rate_aux, _ = model.predict_interface_velocity(
            r_phys, c_phys, cov_phys, r0, pe, da, pair_gap_td,
            flow_override=u_phys,
            coverage_active=cov_active_phys,
        )
        vn_tgt = vn_true_seq[:, k]
        vn_state_valid = vn_valid_seq[:, k].reshape(-1, 1)

        vn_abs_per_sample = torch.mean(torch.abs(vn_aux - vn_tgt), dim=-1) / max(
            model.vn_rate_scale, 1e-8
        )
        l_solver_vn = torch.sum(vn_abs_per_sample * vn_state_valid[:, 0]) / (
            torch.sum(vn_state_valid) + 1e-8
        )

        if torch.sum(vn_state_valid) > 0.5:
            keep = vn_state_valid[:, 0] > 0.5
            solver_vn_corr = corr_coeff_batch(
                vn_aux[keep], vn_tgt[keep], scale=model.vn_rate_scale
            )
            l_solver_vn_corr = 1.0 - solver_vn_corr
        else:
            solver_vn_corr = r_state.new_tensor(0.0)
            l_solver_vn_corr = r_state.new_tensor(0.0)

        # V6 winner-aware supervision: average pointwise MAE can otherwise
        # improve by fitting many ordinary points while under-growing the few
        # dominant lobes that control morphology at high Pe/Da.
        if torch.sum(vn_state_valid) > 0.5:
            keep = vn_state_valid[:, 0] > 0.5
            vp = vn_aux[keep]
            vt = vn_tgt[keep]
            ktop = max(1, int(round(0.10 * vt.shape[-1])))
            top_idx = torch.topk(vt, ktop, dim=-1, largest=True).indices
            vp_top = torch.gather(vp, 1, top_idx)
            vt_top = torch.gather(vt, 1, top_idx)
            l_vn_winner = torch.mean(torch.abs(vp_top - vt_top)) / max(
                model.vn_rate_scale, 1e-8
            )

            p95 = torch.quantile(vp, 0.95, dim=-1)
            p50 = torch.quantile(vp, 0.50, dim=-1)
            t95 = torch.quantile(vt, 0.95, dim=-1)
            t50 = torch.quantile(vt, 0.50, dim=-1)
            l_vn_contrast = torch.mean(
                torch.abs((p95 - p50) - (t95 - t50))
            ) / max(model.vn_rate_scale, 1e-8)
        else:
            l_vn_winner = r_state.new_tensor(0.0)
            l_vn_contrast = r_state.new_tensor(0.0)

        dn_true = model.target_normal_displacement(
            r_true_seq[:, k], r_true_seq[:, k + 1]
        )
        l_disp = torch.mean(torch.abs(vn_aux * float(pair_gap_td) - dn_true))

        # Direct coverage-rate supervision from cached physical coverage.
        cov_pair_valid = (
            cov_valid_seq[:, k] * cov_valid_seq[:, k + 1]
        ).reshape(-1)
        cov_rate_tgt = (cov_true_seq[:, k + 1] - cov_phys) / float(pair_gap_td)
        cov_rate_err = torch.mean(
            torch.abs(coverage_rate_aux - cov_rate_tgt), dim=-1
        ) / max(model.coverage_rate_scale, 1e-8)
        l_coverage_rate = torch.sum(cov_rate_err * cov_pair_valid) / (
            torch.sum(cov_pair_valid) + 1e-8
        )
        if torch.sum(cov_pair_valid) < 0.5:
            l_coverage_rate = r_state.new_tensor(0.0)

        # Flow supervision at multiple true rollout states, including the near-boundary
        # components that actually drive the local growth operator.
        if k % max(int(flow_supervision_every), 1) == 0:
            u_aux = model.predict_flow(r_phys, pe)
            sdf_phys = model.sdf_from_r(r_phys)
            fluid_phys = (sdf_phys > 0.0).float()
            flow_mask = valid_seq[:, k] * fluid_phys
            l_flow = masked_vector_l1(u_aux, u_phys, flow_mask)

            pus = model.sample_flow_at_boundary_offsets(u_aux, r_phys)
            tus = model.sample_flow_at_boundary_offsets(u_phys, r_phys)
            bf_terms = []
            for (pun, put, psp), (tun, tut, tsp) in zip(pus, tus):
                bf_terms.extend([
                    torch.mean(torch.abs(pun - tun)),
                    torch.mean(torch.abs(put - tut)),
                    torch.mean(torch.abs(psp - tsp)),
                ])
            l_flow_boundary = torch.stack(bf_terms).mean()
        else:
            l_flow = r_state.new_tensor(0.0)
            l_flow_boundary = r_state.new_tensor(0.0)

        # B. Scheduled-sampling coupled rollout.
        cov_active = cov_valid_seq[:, k].reshape(-1, 1)
        out = model.step(
            r_state, c_state, cov_state, r0, pe, da, pair_gap_td,
            coverage_active=cov_active,
        )

        r_next = out["r_next"]
        h_next = out["h_next"]
        c_next = out["c_next"]
        cov_next = out["coverage_next"]

        r_tgt = r_true_seq[:, k + 1]
        h_tgt = r_tgt - r0
        c_tgt = c_true_seq[:, k + 1]
        valid_tgt = valid_seq[:, k + 1]
        cov_tgt = cov_true_seq[:, k + 1]
        cov_valid_tgt = cov_valid_seq[:, k + 1]

        l_shape = torch.mean(torch.abs(r_next - r_tgt))
        shape_corr = corr_coeff_batch(h_next, h_tgt, scale=1.0)
        l_shape_corr = 1.0 - shape_corr

        # Keep curvature input squashed, but do NOT saturate the curvature loss.
        # asinh is gentle for sharp corners and remains sensitive at high curvature.
        kp = torch.asinh(model.curvature_from_r(r_next) / 5.0)
        kt = torch.asinh(model.curvature_from_r(r_tgt) / 5.0)
        l_curvature = F.smooth_l1_loss(kp, kt)

        ap = model.area_from_r(r_next)
        at = model.area_from_r(r_tgt)
        pp = model.perimeter_from_r(r_next)
        pt = model.perimeter_from_r(r_tgt)
        l_area = torch.mean(torch.abs(ap - at) / (torch.abs(at) + 1e-6))
        l_perimeter = torch.mean(torch.abs(pp - pt) / (torch.abs(pt) + 1e-6))

        cov_per_sample = torch.mean(torch.abs(cov_next - cov_tgt), dim=-1)
        l_coverage = torch.sum(cov_per_sample * cov_valid_tgt) / (
            torch.sum(cov_valid_tgt) + 1e-8
        )
        if torch.sum(cov_valid_tgt) < 0.5:
            l_coverage = r_state.new_tensor(0.0)

        sdf_true = model.sdf_from_r(r_tgt)
        true_fluid = (sdf_true > 0.0).float()
        field_mask = valid_tgt * true_fluid
        near_mask = field_mask * (
            (sdf_true > 0.0) & (sdf_true < near_band)
        ).float()

        l_c_all = masked_l1(c_next, c_tgt, field_mask)
        l_c_near = masked_l1(c_next, c_tgt, near_mask)

        pc1, pc2, pc3, _, _ = model.sample_c_at_boundary_offsets(c_next, r_tgt)
        tc1, tc2, tc3, _, _ = model.sample_c_at_boundary_offsets(c_tgt, r_tgt)
        l_c_boundary = (
            torch.mean(torch.abs(pc1 - tc1))
            + torch.mean(torch.abs(pc2 - tc2))
            + torch.mean(torch.abs(pc3 - tc3))
        ) / 3.0

        # Spatial-structure losses reduce accumulated FNO speckle/noise without
        # post-hoc smoothing away the physical high-Pe boundary layer.
        pdx, pdy = spatial_gradients_2d(c_next)
        tdx, tdy = spatial_gradients_2d(c_tgt)
        l_c_grad = 0.5 * (
            masked_l1(pdx, tdx, field_mask)
            + masked_l1(pdy, tdy, field_mask)
        )
        plap = laplacian_2d(c_next)
        tlap = laplacian_2d(c_tgt)
        l_c_lap = masked_l1(plap, tlap, field_mask)

        step_loss = (
            w_shape * l_shape
            + w_shape_corr * l_shape_corr
            + w_solver_vn * l_solver_vn
            + w_solver_vn_corr * l_solver_vn_corr
            + w_vn_winner * l_vn_winner
            + w_vn_contrast * l_vn_contrast
            + w_disp * l_disp
            + w_curvature * l_curvature
            + w_area * l_area
            + w_perimeter * l_perimeter
            + w_coverage * l_coverage
            + w_coverage_rate * l_coverage_rate
            + w_flow * l_flow
            + w_flow_boundary * l_flow_boundary
            + w_c_all * l_c_all
            + w_c_near * l_c_near
            + w_c_boundary * l_c_boundary
            + w_c_grad * l_c_grad
            + w_c_lap * l_c_lap
        )
        total = total + weights[k] * step_loss

        vals = {
            "shape_l1": l_shape,
            "shape_corr_loss": l_shape_corr,
            "shape_corr": shape_corr,
            "solver_vn": l_solver_vn,
            "solver_vn_corr_loss": l_solver_vn_corr,
            "solver_vn_corr": solver_vn_corr,
            "vn_winner": l_vn_winner,
            "vn_contrast": l_vn_contrast,
            "disp": l_disp,
            "curvature": l_curvature,
            "area": l_area,
            "perimeter": l_perimeter,
            "coverage": l_coverage,
            "coverage_rate": l_coverage_rate,
            "flow": l_flow,
            "flow_boundary": l_flow_boundary,
            "c_all": l_c_all,
            "c_near": l_c_near,
            "c_boundary": l_c_boundary,
            "c_grad": l_c_grad,
            "c_lap": l_c_lap,
        }
        for key, val in vals.items():
            sums[key] += float(val.detach().cpu())

        r_state = r_next
        c_state = c_next
        cov_state = cov_next

    total = total / max(sum(weights), 1e-8)
    return total, {k: v / kmax for k, v in sums.items()}


def teacher_probability(
    epoch: int,
    epochs: int,
    start: float,
    end: float,
    decay_fraction: float,
) -> float:
    decay_epochs = max(
        1, int(epochs * decay_fraction)
    )
    if epoch >= decay_epochs:
        return float(end)
    a = epoch / max(decay_epochs - 1, 1)
    return float(start + a * (end - start))


def select_long_val_trajectories(
    trajectories: List[TrajectoryData], max_cases: int
) -> List[TrajectoryData]:
    if max_cases <= 0 or len(trajectories) <= max_cases:
        return list(trajectories)
    # Deterministic spread across geometry / Pe / Da rather than taking the first N.
    ordered = sorted(
        trajectories,
        key=lambda tr: (str(tr.geometry), float(tr.pe), float(tr.da), tr.case_name),
    )
    idx = np.linspace(0, len(ordered) - 1, max_cases, dtype=int)
    return [ordered[int(i)] for i in idx]


def long_autonomous_validation(
    model: CoupledRolloutModel,
    trajectories: List[TrajectoryData],
    device: torch.device,
    pair_gap_td: int,
    steps_to_report: Sequence[int],
) -> Dict[str, float]:
    model.eval()
    report = sorted(set(int(x) for x in steps_to_report if int(x) > 0))
    if not report:
        return {}
    max_steps = max(report)
    shape_vals = {k: [] for k in report}
    c_vals = {k: [] for k in report}

    with torch.inference_mode():
        for tr in trajectories:
            needed_final = max_steps * int(pair_gap_td)
            if 0 not in tr.td_to_idx or needed_final not in tr.td_to_idx:
                continue
            i0 = tr.td_to_idx[0]
            r_state = torch.from_numpy(tr.r[i0][None]).to(device)
            c_state = torch.from_numpy(tr.c[i0][None]).to(device)
            cov_state = torch.from_numpy(tr.coverage[i0][None]).to(device)
            r0 = torch.from_numpy(tr.r0[None]).to(device)
            pe = torch.tensor([tr.pe], dtype=torch.float32, device=device)
            da = torch.tensor([tr.da], dtype=torch.float32, device=device)
            cov_active = torch.tensor(
                [[1.0 if np.any(tr.coverage_valid > 0) else 0.0]],
                dtype=torch.float32, device=device,
            )
            u_state = None

            for step in range(1, max_steps + 1):
                out = model.step(
                    r_state, c_state, cov_state, r0, pe, da, pair_gap_td,
                    coverage_active=cov_active,
                    u_current_override=u_state,
                )
                r_state = out["r_next"]
                c_state = out["c_next"]
                cov_state = out["coverage_next"]
                u_state = out["u_next"]

                if step not in shape_vals:
                    continue
                td = step * int(pair_gap_td)
                if td not in tr.td_to_idx:
                    continue
                idx = tr.td_to_idx[td]
                rt = torch.from_numpy(tr.r[idx][None]).to(device)
                ct = torch.from_numpy(tr.c[idx][None]).to(device)
                valid = torch.from_numpy(tr.valid[idx][None].astype(np.float32)).to(device)
                sdf = model.sdf_from_r(rt)
                mask = valid * (sdf > 0.0).float()
                shape_vals[step].append(
                    float(torch.mean(torch.abs(r_state - rt)).cpu())
                )
                c_vals[step].append(
                    float(masked_l1(c_state, ct, mask).cpu())
                )

    out: Dict[str, float] = {}
    for step in report:
        out[f"long_r_mae_s{step}"] = mean_or_nan(shape_vals[step])
        out[f"long_c_mae_s{step}"] = mean_or_nan(c_vals[step])
    return out


def train_model(
    args: argparse.Namespace,
    model: CoupledRolloutModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    checkpoint_path: Path,
    long_val_trajectories: Optional[List[TrajectoryData]] = None,
) -> List[Dict[str, Any]]:
    # Standard AdamW is intentional: the FNO spectral layers contain complex64
    # parameters, which are incompatible with fused=True on this PyTorch build.
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    print("[PERF] Using standard AdamW (required by complex FNO parameters)")
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=args.lr_patience, min_lr=args.min_lr
    )

    aux_keys = [
        "shape_l1", "shape_corr_loss", "shape_corr",
        "solver_vn", "solver_vn_corr_loss", "solver_vn_corr",
        "disp", "curvature", "area", "perimeter",
        "coverage", "coverage_rate", "flow", "flow_boundary",
        "c_all", "c_near", "c_boundary", "c_grad", "c_lap",
    ]

    history: List[Dict[str, Any]] = []
    best_val = float("inf")
    bad_val_checks = 0
    last_val_loss = float("nan")
    last_val_aux = {k: float("nan") for k in aux_keys}

    def one_pass(loader: DataLoader, training: bool, teacher_prob_value: float):
        model.train(training)
        loss_sum = 0.0
        n = 0
        aux_sum = {k: 0.0 for k in aux_keys}
        context = torch.enable_grad() if training else torch.inference_mode()
        with context:
            for batch in loader:
                if training:
                    opt.zero_grad(set_to_none=True)
                loss, aux = rollout_loss(
                    model, batch, device, args.pair_gap_td, teacher_prob_value,
                    args.w_shape, args.w_shape_corr,
                    args.w_solver_vn, args.w_solver_vn_corr,
                    args.w_vn_winner, args.w_vn_contrast,
                    args.w_disp, args.w_curvature, args.w_area, args.w_perimeter,
                    args.w_coverage, args.w_coverage_rate,
                    args.w_flow, args.w_flow_boundary,
                    args.w_c_all, args.w_c_near, args.w_c_boundary,
                    args.w_c_grad, args.w_c_lap,
                    args.near_band, args.flow_supervision_every,
                    args.step_loss_weights,
                    training,
                    args.state_noise_prob if training else 0.0,
                    args.shape_noise_std if training else 0.0,
                    args.c_noise_std if training else 0.0,
                    args.coverage_noise_std if training else 0.0,
                )
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    opt.step()
                loss_sum += float(loss.detach().cpu())
                n += 1
                for key in aux_keys:
                    aux_sum[key] += aux[key]
        return (
            loss_sum / max(n, 1),
            {k: v / max(n, 1) for k, v in aux_sum.items()},
        )

    for epoch in range(1, args.epochs + 1):
        tp = teacher_probability(
            epoch - 1, args.epochs,
            args.teacher_start, args.teacher_end, args.teacher_decay_fraction,
        )
        tr_loss, tr_aux = one_pass(train_loader, True, tp)

        do_val = epoch == 1 or epoch % args.val_every == 0 or epoch == args.epochs
        long_metrics: Dict[str, float] = {}
        if do_val:
            va_loss, va_aux = one_pass(val_loader, False, 0.0)
            last_val_loss, last_val_aux = va_loss, va_aux
            sched.step(va_loss)

            if (
                long_val_trajectories
                and args.long_val_every > 0
                and (epoch == 1 or epoch % args.long_val_every == 0 or epoch == args.epochs)
            ):
                long_metrics = long_autonomous_validation(
                    model,
                    long_val_trajectories,
                    device,
                    args.pair_gap_td,
                    args.long_val_steps,
                )

            if va_loss < best_val - args.min_delta:
                best_val = va_loss
                bad_val_checks = 0
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "args": vars(args),
                        "best_val": best_val,
                        "model_config": {
                            "n_theta": args.n_theta,
                            "grid_size": args.grid_size,
                            "grid_extent": args.grid_extent,
                            "td_train_max": args.td_train_max,
                            "c_offsets": args.c_offsets,
                            "growth_width": args.growth_width,
                            "growth_blocks": args.growth_blocks,
                            "growth_kernel": args.growth_kernel,
                            "growth_attention_layers": args.growth_attention_layers,
                            "growth_attention_heads": args.growth_attention_heads,
                            "growth_attention_dropout": args.growth_attention_dropout,
                            "growth_global_scale": args.growth_global_scale,
                            "vn_rate_scale": args.vn_rate_scale,
                            "coverage_rate_scale": args.coverage_rate_scale,
                            "flow_width": args.flow_width,
                            "flow_modes": args.flow_modes,
                            "flow_blocks": args.flow_blocks,
                            "flow_output_max": args.flow_output_max,
                            "c_width": args.c_width,
                            "c_modes": args.c_modes,
                            "c_blocks": args.c_blocks,
                            "c_output_max": args.c_output_max,
                            "c_delta_scale": args.c_delta_scale,
                            "max_normal_step": args.max_normal_step,
                            "min_normal_step": args.min_normal_step,
                        },
                    },
                    checkpoint_path,
                )
            else:
                bad_val_checks += 1

        lr = float(opt.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "teacher_prob": tp,
            "lr": lr,
            "train_loss": tr_loss,
            "val_loss": last_val_loss if do_val else float("nan"),
            **{f"train_{k}": v for k, v in tr_aux.items()},
            **{f"val_{k}": (last_val_aux[k] if do_val else float("nan")) for k in aux_keys},
            **long_metrics,
        }
        history.append(row)

        if epoch == 1 or epoch % args.print_every == 0 or do_val:
            msg = (
                f"Epoch {epoch:03d} | teacher={tp:.3f} | lr={lr:.2e} | "
                f"train={tr_loss:.6f}"
            )
            if do_val:
                msg += (
                    f" | val={last_val_loss:.6f}"
                    f" | shape={last_val_aux['shape_l1']:.5f}"
                    f" | vn={last_val_aux['solver_vn']:.5f}"
                    f" | vn_corr={last_val_aux['solver_vn_corr']:.5f}"
                    f" | flow={last_val_aux['flow']:.5f}"
                    f" | flow_bnd={last_val_aux['flow_boundary']:.5f}"
                    f" | C={last_val_aux['c_all']:.5f}"
                    f" | Cgrad={last_val_aux['c_grad']:.5f}"
                    f" | cov={last_val_aux['coverage']:.5f}"
                )
            if long_metrics:
                msg += " | " + " ".join(
                    f"{k}={v:.5f}" for k, v in sorted(long_metrics.items())
                )
            print(msg)

        if do_val and bad_val_checks >= args.patience:
            print(
                f"[INFO] Early stopping at epoch {epoch}; "
                f"best val={best_val:.6f} after {bad_val_checks} validation checks without improvement"
            )
            break

    print(f"[INFO] Best validation loss: {best_val:.6f}")
    return history


# =============================================================================
# Evaluation metrics / autonomous rollout
# =============================================================================


def corrcoef_safe_np(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def evaluate_autonomous_rollout(
    args: argparse.Namespace,
    model: CoupledRolloutModel,
    trajectories: List[TrajectoryData],
    device: torch.device,
) -> List[Dict[str, Any]]:
    model.eval()
    rows: List[Dict[str, Any]] = []
    eval_tds = list(range(0, args.eval_max_td + 1, args.pair_gap_td))

    for ti, tr in enumerate(trajectories):
        if 0 not in tr.td_to_idx:
            continue
        i0 = tr.td_to_idx[0]
        r0_np = tr.r0.astype(np.float32)
        r_state = torch.from_numpy(tr.r[i0][None]).to(device)
        c_state = torch.from_numpy(tr.c[i0][None]).to(device)
        cov_state = torch.from_numpy(tr.coverage[i0][None]).to(device)
        r0 = torch.from_numpy(r0_np[None]).to(device)
        pe = torch.tensor([tr.pe], dtype=torch.float32, device=device)
        da = torch.tensor([tr.da], dtype=torch.float32, device=device)
        cov_active = torch.tensor([[1.0 if np.any(tr.coverage_valid > 0) else 0.0]], dtype=torch.float32, device=device)

        # td=0 metric (exact initial state) only if desired; mainly evaluate future steps.
        u_state = None
        for td_next in eval_tds[1:]:
            with torch.inference_mode():
                out = model.step(
                    r_state, c_state, cov_state, r0, pe, da, args.pair_gap_td,
                    coverage_active=cov_active,
                    u_current_override=u_state,
                )
            r_state = out["r_next"]
            c_state = out["c_next"]
            cov_state = out["coverage_next"]
            u_state = out["u_next"]

            if td_next not in tr.td_to_idx:
                continue
            idx = tr.td_to_idx[td_next]
            r_true = tr.r[idx]
            c_true = tr.c[idx]
            valid = tr.valid[idx].astype(bool)
            r_pred = r_state.detach().cpu().numpy()[0]
            c_pred = c_state.detach().cpu().numpy()[0]
            h_true = r_true - r0_np
            h_pred = r_pred - r0_np

            # True fluid mask from geometry (radial approximation) combined with VTK valid mask.
            r_true_t = torch.from_numpy(r_true[None]).to(device)
            with torch.no_grad():
                sdf_true = model.sdf_from_r(r_true_t).cpu().numpy()[0]
            cmask = valid & (sdf_true > 0.0)
            cp = c_pred[cmask]
            ct = c_true[cmask]

            r_mae_norm = float(np.mean(np.abs(r_pred - r_true)))
            r_mae_phys = r_mae_norm * tr.scale_r0
            h_mae = float(np.mean(np.abs(h_pred - h_true)))
            h_rel = float(h_mae / (np.mean(np.abs(h_true)) + 1e-8))
            h_corr = corrcoef_safe_np(h_pred, h_true)
            c_mae = float(np.mean(np.abs(cp - ct))) if cp.size else float("nan")
            c_rmse = float(np.sqrt(np.mean((cp - ct) ** 2))) if cp.size else float("nan")
            c_corr = corrcoef_safe_np(cp, ct) if cp.size else float("nan")
            cov_true = tr.coverage[idx]
            cov_pred = cov_state.detach().cpu().numpy()[0]
            cov_ok = bool(tr.coverage_valid[idx])
            coverage_mae = float(np.mean(np.abs(cov_pred - cov_true))) if cov_ok else float("nan")
            coverage_corr = corrcoef_safe_np(cov_pred, cov_true) if cov_ok else float("nan")

            rows.append({
                "trajectory_key": tr.trajectory_key,
                "geometry": tr.geometry,
                "velocity": tr.velocity,
                "case_name": tr.case_name,
                "pe": tr.pe,
                "da": tr.da,
                "td": td_next,
                "is_extrapolation": td_next > args.td_train_max,
                "r_mae_norm": r_mae_norm,
                "r_mae_phys": r_mae_phys,
                "h_mae_norm": h_mae,
                "h_rel_err": h_rel,
                "h_corr": h_corr,
                "c_mae": c_mae,
                "c_rmse": c_rmse,
                "c_corr": c_corr,
                "c_mean_true": float(np.mean(ct)) if ct.size else float("nan"),
                "c_mean_pred": float(np.mean(cp)) if cp.size else float("nan"),
                "c_std_true": float(np.std(ct)) if ct.size else float("nan"),
                "c_std_pred": float(np.std(cp)) if cp.size else float("nan"),
                "coverage_mae": coverage_mae,
                "coverage_corr": coverage_corr,
            })

        if (ti + 1) % 10 == 0:
            print(f"[EVAL] {ti+1}/{len(trajectories)} trajectories")

    return rows


def summarize_evaluation(args: argparse.Namespace, rows: List[Dict[str, Any]], out_dir: Path) -> None:
    write_csv(out_dir / "rollout_metrics.csv", rows)
    if not rows:
        print("[WARN] No evaluation rows; requested future truth may be missing.")
        return

    by_td = []
    for td in sorted(set(int(r["td"]) for r in rows)):
        rs = [r for r in rows if int(r["td"]) == td]
        by_td.append({
            "td": td,
            "n": len(rs),
            "mean_r_mae_norm": mean_or_nan([r["r_mae_norm"] for r in rs]),
            "mean_h_rel_err": mean_or_nan([r["h_rel_err"] for r in rs]),
            "mean_h_corr": mean_or_nan([r["h_corr"] for r in rs]),
            "mean_c_mae": mean_or_nan([r["c_mae"] for r in rs]),
            "mean_c_corr": mean_or_nan([r["c_corr"] for r in rs]),
            "mean_coverage_mae": mean_or_nan([r["coverage_mae"] for r in rs]),
            "mean_coverage_corr": mean_or_nan([r["coverage_corr"] for r in rs]),
            "mean_c_mean_true": mean_or_nan([r["c_mean_true"] for r in rs]),
            "mean_c_mean_pred": mean_or_nan([r["c_mean_pred"] for r in rs]),
        })
    write_csv(out_dir / "summary_by_td.csv", by_td)

    final_td = max(int(r["td"]) for r in rows)
    final_rows = [r for r in rows if int(r["td"]) == final_td]
    by_geom = []
    for g in sorted(set(str(r["geometry"]) for r in final_rows)):
        rs = [r for r in final_rows if str(r["geometry"]) == g]
        by_geom.append({
            "geometry": g,
            "td": final_td,
            "n": len(rs),
            "mean_r_mae_norm": mean_or_nan([r["r_mae_norm"] for r in rs]),
            "mean_h_rel_err": mean_or_nan([r["h_rel_err"] for r in rs]),
            "mean_h_corr": mean_or_nan([r["h_corr"] for r in rs]),
            "mean_c_mae": mean_or_nan([r["c_mae"] for r in rs]),
            "mean_c_corr": mean_or_nan([r["c_corr"] for r in rs]),
        })
    write_csv(out_dir / "summary_final_by_geometry.csv", by_geom)

    lines = [
        "Coupled concentration-field + boundary-rollout evaluation",
        f"train max td: {args.td_train_max}",
        f"requested eval max td: {args.eval_max_td}",
        f"largest td with truth/evaluation rows: {final_td}",
        f"final rows: {len(final_rows)}",
        "",
        f"mean final r_mae_norm: {mean_or_nan([r['r_mae_norm'] for r in final_rows]):.6g}",
        f"mean final h_rel_err (%): {100*mean_or_nan([r['h_rel_err'] for r in final_rows]):.3f}",
        f"mean final h_corr: {mean_or_nan([r['h_corr'] for r in final_rows]):.4f}",
        f"mean final c_mae: {mean_or_nan([r['c_mae'] for r in final_rows]):.6g}",
        f"mean final c_corr: {mean_or_nan([r['c_corr'] for r in final_rows]):.4f}",
        "",
        "Per geometry at final td:",
    ]
    for x in by_geom:
        lines.append(
            f"  {x['geometry']}: n={x['n']}, r_mae={x['mean_r_mae_norm']:.5f}, "
            f"h_rel={100*x['mean_h_rel_err']:.2f}%, h_corr={x['mean_h_corr']:.3f}, "
            f"c_mae={x['mean_c_mae']:.5f}, c_corr={x['mean_c_corr']:.3f}"
        )
    text = "\n".join(lines)
    print(text)
    (out_dir / "evaluation_summary.txt").write_text(text + "\n")


# =============================================================================
# Model loading
# =============================================================================


def create_model_from_args(args: argparse.Namespace) -> CoupledRolloutModel:
    return CoupledRolloutModel(
        n_theta=args.n_theta,
        grid_size=args.grid_size,
        grid_extent=args.grid_extent,
        td_train_max=args.td_train_max,
        c_offsets=args.c_offsets,
        growth_width=args.growth_width,
        growth_blocks=args.growth_blocks,
        growth_kernel=args.growth_kernel,
        growth_attention_layers=args.growth_attention_layers,
        growth_attention_heads=args.growth_attention_heads,
        growth_attention_dropout=args.growth_attention_dropout,
        growth_global_scale=args.growth_global_scale,
        vn_rate_scale=args.vn_rate_scale,
        coverage_rate_scale=args.coverage_rate_scale,
        flow_width=args.flow_width,
        flow_modes=args.flow_modes,
        flow_blocks=args.flow_blocks,
        flow_output_max=args.flow_output_max,
        c_width=args.c_width,
        c_modes=args.c_modes,
        c_blocks=args.c_blocks,
        c_output_max=args.c_output_max,
        c_delta_scale=args.c_delta_scale,
        max_normal_step=args.max_normal_step,
        min_normal_step=args.min_normal_step,
    )


def load_checkpoint_model(
    checkpoint: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> CoupledRolloutModel:
    ckpt = torch.load(checkpoint, map_location=device)
    cfg = ckpt.get("model_config", {})

    model = CoupledRolloutModel(
        n_theta=int(cfg.get("n_theta", args.n_theta)),
        grid_size=int(cfg.get("grid_size", args.grid_size)),
        grid_extent=float(cfg.get("grid_extent", args.grid_extent)),
        td_train_max=float(cfg.get("td_train_max", args.td_train_max)),
        c_offsets=cfg.get("c_offsets", args.c_offsets),
        growth_width=int(cfg.get("growth_width", args.growth_width)),
        growth_blocks=int(cfg.get("growth_blocks", args.growth_blocks)),
        growth_kernel=int(cfg.get("growth_kernel", args.growth_kernel)),
        growth_attention_layers=int(cfg.get("growth_attention_layers", args.growth_attention_layers)),
        growth_attention_heads=int(cfg.get("growth_attention_heads", args.growth_attention_heads)),
        growth_attention_dropout=float(cfg.get("growth_attention_dropout", args.growth_attention_dropout)),
        growth_global_scale=float(
            cfg.get("growth_global_scale", args.growth_global_scale)
        ),
        vn_rate_scale=float(cfg.get("vn_rate_scale", args.vn_rate_scale)),
        coverage_rate_scale=float(
            cfg.get("coverage_rate_scale", args.coverage_rate_scale)
        ),
        flow_width=int(cfg.get("flow_width", args.flow_width)),
        flow_modes=int(cfg.get("flow_modes", args.flow_modes)),
        flow_blocks=int(cfg.get("flow_blocks", args.flow_blocks)),
        flow_output_max=float(
            cfg.get("flow_output_max", args.flow_output_max)
        ),
        c_width=int(cfg.get("c_width", args.c_width)),
        c_modes=int(cfg.get("c_modes", args.c_modes)),
        c_blocks=int(cfg.get("c_blocks", args.c_blocks)),
        c_output_max=float(
            cfg.get("c_output_max", args.c_output_max)
        ),
        c_delta_scale=float(
            cfg.get("c_delta_scale", args.c_delta_scale)
        ),
        max_normal_step=float(
            cfg.get("max_normal_step", args.max_normal_step)
        ),
        min_normal_step=float(
            cfg.get("min_normal_step", args.min_normal_step)
        ),
    ).to(device)

    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    print(
        f"[INFO] Loaded V6 checkpoint {checkpoint} | "
        f"best_val={ckpt.get('best_val', 'n/a')}"
    )
    return model


# =============================================================================
# Main
# =============================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()

    p.add_argument("--data-root", required=True, type=str)
    p.add_argument("--out-dir", required=True, type=str)
    p.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help=(
            "Shared V5.2 physical-field cache. V6 intentionally reuses it: "
            "internal C/U, coverage, geometry, solver-vn. No surface C is used."
        ),
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)

    # Time extrapolation: training cutoff and future evaluation horizon.
    p.add_argument("--td-train-max", type=int, default=3000)
    p.add_argument("--eval-max-td", type=int, default=4000)

    # V6 keeps the validated 20-td coupled integration step.
    p.add_argument(
        "--pair-gap-td",
        type=int,
        default=20,
        help="Coupled integration step in paper td units. V6 default is 20 td.",
    )
    p.add_argument(
        "--state-stride-td",
        type=int,
        default=100,
        help=(
            "Training sequence-start stride. Cache still contains all eval states "
            "at pair-gap spacing."
        ),
    )
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--vtk-time-scale", type=float, default=1000.0)

    # Fixed representations.
    p.add_argument("--n-theta", type=int, default=256)
    p.add_argument("--grid-size", type=int, default=200)
    p.add_argument("--grid-extent", type=float, default=3.75)
    p.add_argument(
        "--c-offsets",
        nargs=3,
        type=float,
        default=[0.01, 0.02, 0.04],
    )

    # VTK field names.
    p.add_argument(
        "--c-names",
        nargs="+",
        default=["C", "c", "concentration", "Concentration"],
    )
    p.add_argument(
        "--u-names",
        nargs="+",
        default=["U", "u", "velocity", "Velocity"],
    )
    p.add_argument(
        "--coverage-names",
        nargs="+",
        default=["coverage", "Coverage", "chi", "Chi"],
    )
    p.add_argument(
        "--motion-names",
        nargs="+",
        default=[
            "cellMotionU",
            "CellMotionU",
            "meshVelocity",
            "mesh_velocity",
        ],
    )
    p.add_argument(
        "--disable-coverage",
        action="store_true",
        help="Ablation only: replace physical coverage by one.",
    )

    # Flow operator.
    p.add_argument("--flow-width", type=int, default=24)
    p.add_argument("--flow-modes", type=int, default=10)
    p.add_argument("--flow-blocks", type=int, default=3)
    p.add_argument("--flow-output-max", type=float, default=2.0)

    # Local interface operator.
    p.add_argument("--growth-width", type=int, default=96)
    p.add_argument("--growth-blocks", type=int, default=2)
    p.add_argument("--growth-kernel", type=int, default=5)
    p.add_argument("--growth-attention-layers", type=int, default=3)
    p.add_argument("--growth-attention-heads", type=int, default=8)
    p.add_argument("--growth-attention-dropout", type=float, default=0.0)
    p.add_argument("--growth-global-scale", type=float, default=0.50)
    p.add_argument(
        "--vn-rate-scale",
        type=float,
        default=1.0e-3,
        help=(
            "Maximum tanh-scaled normalized interface velocity per td. "
            "Solver vn target is cellMotionU.n * vtk_time_scale / mean_r0."
        ),
    )
    p.add_argument(
        "--coverage-rate-scale",
        type=float,
        default=1.0e-2,
    )
    p.add_argument("--max-normal-step", type=float, default=0.15)
    p.add_argument("--min-normal-step", type=float, default=-0.08)

    # Concentration transport operator.
    p.add_argument("--c-width", type=int, default=32)
    p.add_argument("--c-modes", type=int, default=12)
    p.add_argument("--c-blocks", type=int, default=4)
    p.add_argument("--c-output-max", type=float, default=1.60)
    p.add_argument("--c-delta-scale", type=float, default=0.25)

    # Optimization.
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--lr-patience", type=int, default=2)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min-delta", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--print-every", type=int, default=5)
    p.add_argument("--val-every", type=int, default=10, help="Run full validation every N epochs.")
    p.add_argument("--long-val-every", type=int, default=20, help="Run long autonomous drift monitor every N epochs.")
    p.add_argument("--long-val-steps", nargs="+", type=int, default=[50, 100, 200])
    p.add_argument("--long-val-max-cases", type=int, default=4)
    p.add_argument("--train-sample-fraction", type=float, default=0.55, help="Random fraction of training starts used each epoch; resampled every epoch.")
    p.add_argument("--prefetch-factor", type=int, default=4)

    p.add_argument("--teacher-start", type=float, default=0.90)
    p.add_argument("--teacher-end", type=float, default=0.05)
    p.add_argument("--teacher-decay-fraction", type=float, default=0.75)

    # Losses. Shape losses are no longer the only source of growth supervision.
    # The central V6 target remains solver-exported local normal interface velocity.
    p.add_argument("--w-shape", type=float, default=1.00)
    p.add_argument("--w-shape-corr", type=float, default=0.10)
    p.add_argument("--w-solver-vn", type=float, default=1.50)
    p.add_argument("--w-solver-vn-corr", type=float, default=0.10)
    p.add_argument("--w-vn-winner", type=float, default=0.30)
    p.add_argument("--w-vn-contrast", type=float, default=0.15)
    p.add_argument("--w-disp", type=float, default=0.15)
    p.add_argument("--w-curvature", type=float, default=0.05)
    p.add_argument("--w-area", type=float, default=0.05)
    p.add_argument("--w-perimeter", type=float, default=0.03)
    p.add_argument("--w-coverage", type=float, default=0.25)
    p.add_argument("--w-coverage-rate", type=float, default=0.25)
    p.add_argument("--w-flow", type=float, default=0.75)
    p.add_argument("--w-flow-boundary", type=float, default=0.60)
    p.add_argument("--flow-supervision-every", type=int, default=1)
    p.add_argument("--w-c-all", type=float, default=0.35)
    p.add_argument("--w-c-near", type=float, default=0.90)
    p.add_argument("--w-c-boundary", type=float, default=0.90)
    p.add_argument("--w-c-grad", type=float, default=0.15)
    p.add_argument("--w-c-lap", type=float, default=0.03)
    p.add_argument("--near-band", type=float, default=0.15)

    p.add_argument(
        "--step-loss-weights",
        nargs="+",
        type=float,
        default=[
            1.00, 1.03, 1.06, 1.10,
            1.15, 1.20, 1.27, 1.35,
            1.45, 1.55, 1.67, 1.80,
            1.95, 2.10, 2.30, 2.50,
        ],
    )

    # Off-manifold recovery.
    p.add_argument("--state-noise-prob", type=float, default=0.35)
    p.add_argument("--shape-noise-std", type=float, default=0.002)
    p.add_argument("--c-noise-std", type=float, default=0.002)
    p.add_argument("--coverage-noise-std", type=float, default=0.01)

    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--checkpoint", type=str, default=None)
    return p



def evaluate_from_true_start(
    args: argparse.Namespace,
    model: CoupledRolloutModel,
    trajectories: List[TrajectoryData],
    device: torch.device,
    start_td: int,
) -> List[Dict[str, Any]]:
    """Isolated temporal extrapolation.

    The coupled state (r, physical internal C, coverage) is initialized from
    the TRUE simulator state at start_td.  The model then rolls autonomously
    with no truth injection until eval_max_td.
    """
    model.eval()
    rows: List[Dict[str, Any]] = []
    start_td = int(start_td)

    if start_td >= int(args.eval_max_td):
        raise ValueError("start_td must be smaller than eval_max_td")
    if start_td % int(args.pair_gap_td) != 0:
        raise ValueError("start_td must align with pair_gap_td")

    eval_tds = list(
        range(
            start_td + int(args.pair_gap_td),
            int(args.eval_max_td) + 1,
            int(args.pair_gap_td),
        )
    )

    for ti, tr in enumerate(trajectories):
        if start_td not in tr.td_to_idx:
            continue

        i0 = tr.td_to_idx[start_td]
        r0_np = tr.r0.astype(np.float32)

        # Initialize the ENTIRE coupled physical state consistently at td=3000.
        r_state = torch.from_numpy(tr.r[i0][None]).to(device)
        c_state = torch.from_numpy(tr.c[i0][None]).to(device)
        cov_state = torch.from_numpy(tr.coverage[i0][None]).to(device)
        r0 = torch.from_numpy(r0_np[None]).to(device)

        pe = torch.tensor(
            [tr.pe], dtype=torch.float32, device=device
        )
        da = torch.tensor(
            [tr.da], dtype=torch.float32, device=device
        )
        cov_active = torch.tensor(
            [[1.0 if np.any(tr.coverage_valid > 0) else 0.0]],
            dtype=torch.float32,
            device=device,
        )

        # Compute the flow consistent with the true start geometry once.
        # Later steps reuse predicted updated flow exactly as in autonomous V6.
        u_state = None

        for td_next in eval_tds:
            with torch.inference_mode():
                out = model.step(
                    r_state,
                    c_state,
                    cov_state,
                    r0,
                    pe,
                    da,
                    args.pair_gap_td,
                    coverage_active=cov_active,
                    u_current_override=u_state,
                )

            r_state = out["r_next"]
            c_state = out["c_next"]
            cov_state = out["coverage_next"]
            u_state = out["u_next"]

            if td_next not in tr.td_to_idx:
                continue

            idx = tr.td_to_idx[td_next]
            r_true = tr.r[idx]
            c_true = tr.c[idx]
            valid = tr.valid[idx].astype(bool)

            r_pred = r_state.detach().cpu().numpy()[0]
            c_pred = c_state.detach().cpu().numpy()[0]

            h_true = r_true - r0_np
            h_pred = r_pred - r0_np

            r_true_t = torch.from_numpy(
                r_true[None]
            ).to(device)
            with torch.no_grad():
                sdf_true = (
                    model.sdf_from_r(r_true_t)
                    .cpu()
                    .numpy()[0]
                )

            cmask = valid & (sdf_true > 0.0)
            cp = c_pred[cmask]
            ct = c_true[cmask]

            r_mae_norm = float(
                np.mean(np.abs(r_pred - r_true))
            )
            r_mae_phys = (
                r_mae_norm * tr.scale_r0
            )
            h_mae = float(
                np.mean(np.abs(h_pred - h_true))
            )
            h_rel = float(
                h_mae
                / (np.mean(np.abs(h_true)) + 1e-8)
            )
            h_corr = corrcoef_safe_np(
                h_pred, h_true
            )

            c_mae = (
                float(np.mean(np.abs(cp - ct)))
                if cp.size
                else float("nan")
            )
            c_rmse = (
                float(
                    np.sqrt(
                        np.mean((cp - ct) ** 2)
                    )
                )
                if cp.size
                else float("nan")
            )
            c_corr = (
                corrcoef_safe_np(cp, ct)
                if cp.size
                else float("nan")
            )

            cov_true = tr.coverage[idx]
            cov_pred = (
                cov_state.detach().cpu().numpy()[0]
            )
            cov_ok = bool(
                tr.coverage_valid[idx]
            )
            coverage_mae = (
                float(
                    np.mean(
                        np.abs(
                            cov_pred - cov_true
                        )
                    )
                )
                if cov_ok
                else float("nan")
            )
            coverage_corr = (
                corrcoef_safe_np(
                    cov_pred, cov_true
                )
                if cov_ok
                else float("nan")
            )

            rows.append(
                {
                    "trajectory_key": tr.trajectory_key,
                    "geometry": tr.geometry,
                    "velocity": tr.velocity,
                    "case_name": tr.case_name,
                    "pe": tr.pe,
                    "da": tr.da,
                    "start_td": start_td,
                    "td": td_next,
                    "forecast_horizon_td": (
                        td_next - start_td
                    ),
                    "is_extrapolation": True,
                    "r_mae_norm": r_mae_norm,
                    "r_mae_phys": r_mae_phys,
                    "h_mae_norm": h_mae,
                    "h_rel_err": h_rel,
                    "h_corr": h_corr,
                    "c_mae": c_mae,
                    "c_rmse": c_rmse,
                    "c_corr": c_corr,
                    "c_mean_true": (
                        float(np.mean(ct))
                        if ct.size
                        else float("nan")
                    ),
                    "c_mean_pred": (
                        float(np.mean(cp))
                        if cp.size
                        else float("nan")
                    ),
                    "c_std_true": (
                        float(np.std(ct))
                        if ct.size
                        else float("nan")
                    ),
                    "c_std_pred": (
                        float(np.std(cp))
                        if cp.size
                        else float("nan")
                    ),
                    "coverage_mae": coverage_mae,
                    "coverage_corr": coverage_corr,
                }
            )

        if (ti + 1) % 10 == 0:
            print(
                f"[FUTURE EVAL] {ti+1}/"
                f"{len(trajectories)} trajectories"
            )

    return rows


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    out_dir = ensure_dir(Path(args.out_dir))
    device = torch.device(
        args.device
        if args.device != "cuda" or torch.cuda.is_available()
        else "cpu"
    )

    if len(args.step_loss_weights) != int(args.rollout_steps):
        raise ValueError(
            "--step-loss-weights must have exactly --rollout-steps values; "
            f"got {len(args.step_loss_weights)} vs {args.rollout_steps}"
        )

    if int(args.eval_max_td) <= int(args.td_train_max):
        raise ValueError(
            "Time extrapolation requires --eval-max-td > --td-train-max."
        )

    if int(args.td_train_max) != 3000:
        print(
            f"[WARN] This experiment was designed for td_train_max=3000; "
            f"received {args.td_train_max}."
        )

    if args.rebuild_cache:
        raise ValueError(
            "Do not rebuild/overwrite the shared V5.2 cache for this experiment. "
            "The existing cache already contains td=0..4000 with validated preprocessing."
        )

    if not args.cache_dir:
        raise ValueError(
            "--cache-dir is required. Use the existing V5.2 shared cache."
        )

    cache_dir = Path(args.cache_dir)
    if not cache_dir.exists():
        raise FileNotFoundError(
            f"cache directory not found: {cache_dir}"
        )

    print(f"[INFO] Device: {device}")
    print("[INFO] V6 TIME EXTRAPOLATION")
    print(
        f"[INFO] Training/validation truth: td=0..{args.td_train_max} ONLY"
    )
    print(
        f"[INFO] Future test interval: td>{args.td_train_max}..{args.eval_max_td}"
    )
    print(
        "[INFO] All 5 geometries and all 15 Pe/Da conditions are used in training."
    )
    print(
        "[INFO] reactive_surface.vtp C is NEVER used. "
        "Internal.vtu C is the authoritative concentration field."
    )
    print(
        f"[INFO] Coupled step={args.pair_gap_td} td | "
        f"training rollout horizon="
        f"{args.pair_gap_td * args.rollout_steps} td"
    )

    # IMPORTANT: reuse the already validated td=0..4000 cache.
    # Merely loading future truth into memory does NOT expose it to training:
    # RolloutSequenceDataset below is explicitly capped at td_train_max=3000.
    all_trajectories = load_trajectories(cache_dir)
    print(
        f"[INFO] Loaded {len(all_trajectories)} cached trajectories"
    )

    if args.disable_coverage:
        for tr in all_trajectories:
            tr.coverage[:] = 1.0
            tr.coverage_valid[:] = 0
        print("[INFO] Coverage disabled by flag.")

    geometries = sorted(
        {str(tr.geometry) for tr in all_trajectories}
    )
    pairs = sorted(
        {
            (float(tr.pe), float(tr.da))
            for tr in all_trajectories
        }
    )

    print(
        f"[INFO] Geometries={geometries} | "
        f"Pe/Da conditions={len(pairs)} | "
        f"trajectories={len(all_trajectories)}"
    )

    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else out_dir
        / "best_coupled_rollout_v6_time_extrapolation_td3000.pt"
    )

    if args.eval_only:
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"checkpoint not found: {checkpoint_path}"
            )
        model = load_checkpoint_model(
            checkpoint_path, args, device
        )
    else:
        # Training sequences are strictly capped at td <= 3000.
        ds = RolloutSequenceDataset(
            all_trajectories,
            td_train_max=args.td_train_max,
            pair_gap_td=args.pair_gap_td,
            state_stride_td=args.state_stride_td,
            rollout_steps=args.rollout_steps,
        )

        if not (0.0 < args.val_fraction < 0.5):
            raise ValueError(
                "--val-fraction must be between 0 and 0.5"
            )

        # Stratify train/validation starts inside EACH trajectory.
        # Both subsets remain entirely inside td<=3000.
        by_traj: Dict[int, List[int]] = {}
        for i, (ti, _) in enumerate(ds.samples):
            by_traj.setdefault(
                int(ti), []
            ).append(i)

        train_idx: List[int] = []
        val_idx: List[int] = []
        rng = random.Random(args.seed + 3000)

        for _, inds in sorted(by_traj.items()):
            inds = list(inds)
            rng.shuffle(inds)
            nval = max(
                1,
                int(
                    round(
                        len(inds)
                        * args.val_fraction
                    )
                ),
            )
            val_idx.extend(inds[:nval])
            train_idx.extend(inds[nval:])

        train_idx.sort()
        val_idx.sort()

        train_starts = [
            int(ds.samples[i][1])
            for i in train_idx
        ]
        val_starts = [
            int(ds.samples[i][1])
            for i in val_idx
        ]

        max_train_target = max(
            int(ds.samples[i][1])
            + int(args.rollout_steps)
            * int(args.pair_gap_td)
            for i in train_idx
        )
        max_val_target = max(
            int(ds.samples[i][1])
            + int(args.rollout_steps)
            * int(args.pair_gap_td)
            for i in val_idx
        )

        if max_train_target > int(args.td_train_max):
            raise RuntimeError(
                "Training sequence leaked beyond td_train_max."
            )
        if max_val_target > int(args.td_train_max):
            raise RuntimeError(
                "Validation sequence leaked beyond td_train_max."
            )

        print(
            "[CHECK] No future leakage: "
            f"max train target td={max_train_target}, "
            f"max val target td={max_val_target}, "
            f"cutoff={args.td_train_max}"
        )
        print(
            f"[INFO] Train starts={len(train_idx)} "
            f"({min(train_starts)}..{max(train_starts)}) | "
            f"val starts={len(val_idx)} "
            f"({min(val_starts)}..{max(val_starts)})"
        )

        train_subset = Subset(
            ds, train_idx
        )
        val_subset = Subset(
            ds, val_idx
        )

        if not (
            0.0
            < args.train_sample_fraction
            <= 1.0
        ):
            raise ValueError(
                "--train-sample-fraction must be in (0,1]."
            )

        n_train_epoch = max(
            args.batch_size,
            int(
                round(
                    len(train_subset)
                    * args.train_sample_fraction
                )
            ),
        )

        train_sampler = RandomSampler(
            train_subset,
            replacement=False,
            num_samples=min(
                n_train_epoch,
                len(train_subset),
            ),
        )

        loader_common = dict(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(
                args.num_workers > 0
            ),
        )

        if args.num_workers > 0:
            loader_common["prefetch_factor"] = (
                args.prefetch_factor
            )

        train_loader = DataLoader(
            train_subset,
            sampler=train_sampler,
            drop_last=True,
            **loader_common,
        )
        val_loader = DataLoader(
            val_subset,
            shuffle=False,
            drop_last=False,
            **loader_common,
        )

        model = create_model_from_args(
            args
        ).to(device)
        n_params = sum(
            p.numel()
            for p in model.parameters()
        )
        print(
            f"[INFO] V6 model parameters: "
            f"{n_params:,}"
        )

        split_info = {
            "experiment": "time_extrapolation_v6",
            "model_version": "v6_nonlocal_boundary_competition",
            "training_geometries": geometries,
            "n_pe_da_conditions": len(pairs),
            "n_trajectories": len(all_trajectories),
            "td_train_max": int(
                args.td_train_max
            ),
            "eval_max_td": int(
                args.eval_max_td
            ),
            "future_test_interval": (
                f"({args.td_train_max}, "
                f"{args.eval_max_td}]"
            ),
            "pair_gap_td": int(
                args.pair_gap_td
            ),
            "state_stride_td": int(
                args.state_stride_td
            ),
            "rollout_steps": int(
                args.rollout_steps
            ),
            "cache_dir": str(cache_dir),
            "physical_concentration_source": (
                "internal.vtu C only"
            ),
            "surface_vtp_C_used": False,
            "max_train_target_td": (
                max_train_target
            ),
            "max_validation_target_td": (
                max_val_target
            ),
            "future_truth_used_for_training": False,
            "future_truth_used_for_validation": False,
            "evaluation_protocols": [
                "fully_autonomous_td0_to_td4000",
                "true_td3000_state_then_autonomous_to_td4000",
            ],
            "c_offsets": [
                float(x)
                for x in args.c_offsets
            ],
            "step_loss_weights": [
                float(x)
                for x in args.step_loss_weights
            ],
        }

        (
            out_dir
            / "time_extrapolation_split_v6.json"
        ).write_text(
            json.dumps(
                split_info,
                indent=2,
            )
        )

        # Long-rollout monitor MUST NOT access td>3000 during training.
        max_monitor_steps = int(
            args.td_train_max
            // args.pair_gap_td
        )
        if any(
            int(s) > max_monitor_steps
            for s in args.long_val_steps
        ):
            raise ValueError(
                "--long-val-steps reaches beyond training cutoff. "
                f"Maximum allowed is {max_monitor_steps} steps "
                f"for td_train_max={args.td_train_max}."
            )

        long_val_trajectories = (
            select_long_val_trajectories(
                all_trajectories,
                args.long_val_max_cases,
            )
        )

        history = train_model(
            args,
            model,
            train_loader,
            val_loader,
            device,
            checkpoint_path,
            long_val_trajectories=(
                long_val_trajectories
            ),
        )

        write_csv(
            out_dir
            / "training_history.csv",
            history,
        )

        model = load_checkpoint_model(
            checkpoint_path,
            args,
            device,
        )

    # ---------------------------------------------------------------
    # Evaluation A: full autonomous rollout from td=0 to td=4000.
    # This measures end-to-end deployment behavior and labels td>3000
    # as extrapolation.
    # ---------------------------------------------------------------
    full_dir = ensure_dir(
        out_dir / "eval_autonomous_from_td0"
    )
    print(
        "[EVAL A] Full autonomous rollout: "
        f"td=0 -> {args.eval_max_td}"
    )
    rows_full = evaluate_autonomous_rollout(
        args,
        model,
        all_trajectories,
        device,
    )
    for row in rows_full:
        row["experiment"] = (
            "time_extrapolation_v6"
        )
        row["evaluation_protocol"] = (
            "autonomous_from_td0"
        )
    summarize_evaluation(
        args,
        rows_full,
        full_dir,
    )

    # ---------------------------------------------------------------
    # Evaluation B: isolate the unseen future interval itself.
    # Initialize with TRUE coupled state at exactly td=3000, then no
    # truth injection until td=4000.
    # ---------------------------------------------------------------
    future_dir = ensure_dir(
        out_dir / "eval_true_td3000_to_4000"
    )
    print(
        "[EVAL B] Isolated future rollout: "
        f"TRUE state td={args.td_train_max} -> "
        f"{args.eval_max_td}"
    )
    rows_future = evaluate_from_true_start(
        args,
        model,
        all_trajectories,
        device,
        start_td=args.td_train_max,
    )
    for row in rows_future:
        row["experiment"] = (
            "time_extrapolation_v6"
        )
        row["evaluation_protocol"] = (
            "true_td3000_then_autonomous"
        )

    summarize_evaluation(
        args,
        rows_future,
        future_dir,
    )

    final_td = int(args.eval_max_td)
    full_final = [
        r
        for r in rows_full
        if int(r["td"]) == final_td
    ]
    future_final = [
        r
        for r in rows_future
        if int(r["td"]) == final_td
    ]

    summary_text = "\n".join(
        [
            "V6 TIME EXTRAPOLATION EXPERIMENT",
            "=" * 68,
            (
                f"training/validation truth: "
                f"td=0..{args.td_train_max}"
            ),
            (
                f"unseen future test: "
                f"td>{args.td_train_max}.."
                f"{args.eval_max_td}"
            ),
            (
                f"trajectories: "
                f"{len(all_trajectories)} "
                "(all geometries and Pe/Da)"
            ),
            (
                f"coupled integration step: "
                f"{args.pair_gap_td} td"
            ),
            "future truth used during training/validation: NO",
            "physical C source: internal.vtu only",
            "reactive_surface.vtp C used: NO",
            "",
            "A) FULL AUTONOMOUS td=0 -> 4000",
            (
                f"mean td4000 r_mae_norm: "
                f"{mean_or_nan([r['r_mae_norm'] for r in full_final]):.6g}"
                if full_final
                else "mean td4000 r_mae_norm: n/a"
            ),
            (
                f"mean td4000 h_rel_err (%): "
                f"{100 * mean_or_nan([r['h_rel_err'] for r in full_final]):.3f}"
                if full_final
                else "mean td4000 h_rel_err (%): n/a"
            ),
            (
                f"mean td4000 h_corr: "
                f"{mean_or_nan([r['h_corr'] for r in full_final]):.4f}"
                if full_final
                else "mean td4000 h_corr: n/a"
            ),
            (
                f"mean td4000 c_corr: "
                f"{mean_or_nan([r['c_corr'] for r in full_final]):.4f}"
                if full_final
                else "mean td4000 c_corr: n/a"
            ),
            "",
            "B) TRUE td=3000 STATE -> AUTONOMOUS td=4000",
            (
                f"mean td4000 r_mae_norm: "
                f"{mean_or_nan([r['r_mae_norm'] for r in future_final]):.6g}"
                if future_final
                else "mean td4000 r_mae_norm: n/a"
            ),
            (
                f"mean td4000 h_rel_err (%): "
                f"{100 * mean_or_nan([r['h_rel_err'] for r in future_final]):.3f}"
                if future_final
                else "mean td4000 h_rel_err (%): n/a"
            ),
            (
                f"mean td4000 h_corr: "
                f"{mean_or_nan([r['h_corr'] for r in future_final]):.4f}"
                if future_final
                else "mean td4000 h_corr: n/a"
            ),
            (
                f"mean td4000 c_corr: "
                f"{mean_or_nan([r['c_corr'] for r in future_final]):.4f}"
                if future_final
                else "mean td4000 c_corr: n/a"
            ),
        ]
    )

    (
        out_dir
        / "time_extrapolation_summary_v6.txt"
    ).write_text(
        summary_text + "\n"
    )

    print(summary_text)
    print(
        f"[DONE] V6 time extrapolation outputs: "
        f"{out_dir}"
    )


if __name__ == "__main__":
    main()
