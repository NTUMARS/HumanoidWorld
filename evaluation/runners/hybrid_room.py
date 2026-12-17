"""Hybrid live cameras: gsplat rasterizes the Gaussian-splat room, OVRTX path-traces only the meshes.

Why: on GPUs without RT cores (A100/H100/B200) OVRTX ray-traces Gaussian splats on a fallback path whose cost grows
with the total splat count (E005, HumanWorld 064, 11.7 M splats: 2.9 s per two-view step on A100). gsplat rasterizes
the same splats in tens of milliseconds. The robot, table and props keep OVRTX's settings and materials.

Per render:
  1. OVRTX renders the meshes on black. For room lighting it uses the scan's emissive mesh when available,
     or a DomeLight textured with a panorama of the splats.
  2. gsplat renders the room (3DGUT, 3x supersampled, box-filtered) and its depth;
  3. Warp ray-casts the meshes at the current body poses: 3x3 primary rays per pixel give the meshes' exact coverage,
     and short hemisphere rays from room pixels give the meshes' ambient occlusion on the room (floor under a table);
  4. composite: OVRTX (premultiplied on black) + (1 - coverage) * room * AO.

Enabled with HB_HYBRID=1. gsplat is loaded from HB_HYBRID_PYLIB when it is not installed in the interpreter.
HB_HYBRID_PROXY_EMISSION scales the proxy's radiance (0.82 fitted on E005 against OVRTX on an RTX 4090).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

import numpy as np

SPLAT_TYPE = 'ParticleField3DGaussianSplat'
SUPERSAMPLE = 3
AO_RAYS, AO_DIST, AO_BOUNCE = 16, 0.5, 0.2
DOME_AO_DIST = 1.0
OCCLUSION_MARGIN_M = 0.05  # a mesh hit this far behind the splat surface is hidden by the room


def _import_gsplat():
    try:
        import gsplat  # noqa: F401
    except ImportError:
        lib = os.environ.get('HB_HYBRID_PYLIB')
        if not lib:
            raise RuntimeError('HB_HYBRID=1 needs gsplat: install it or set HB_HYBRID_PYLIB to a directory holding it')
        sys.path.insert(0, lib)
    from gsplat import rasterization
    return rasterization


def _from_gf(matrix) -> np.ndarray:
    """USD row-vector matrix -> column-vector 4x4."""
    return np.array(matrix, dtype=np.float64).T


def _world_row(prim, cache) -> np.ndarray:
    """Row-vector local-to-world of `prim`. pxr builds without the splat schema do not treat
    ParticleField3DGaussianSplat as Xformable, and XformCache then ignores its own xformOps (the EAI kitchen's
    splats carry a 1.1 m lift and a tilt there), so those ops are composed here by hand."""
    from pxr import Gf, Usd, UsdGeom
    if prim.IsA(UsdGeom.Xformable):
        return np.array(cache.GetLocalToWorldTransform(prim))
    local, reset = Gf.Matrix4d(1.), False
    for name in prim.GetAttribute('xformOpOrder').Get() or []:
        if name == '!resetXformStack!':
            local, reset = Gf.Matrix4d(1.), True
            continue
        local = UsdGeom.XformOp(prim.GetAttribute(name)).GetOpTransform(Usd.TimeCode.Default()) * local
    parent = Gf.Matrix4d(1.) if reset else cache.GetLocalToWorldTransform(prim.GetParent())
    return np.array(local * parent)


def _quat_mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)


def _matrix_to_quat(r):
    w = np.sqrt(max(0., 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0., 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = np.copysign(np.sqrt(max(0., 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = np.copysign(np.sqrt(max(0., 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    return np.array([w, x, y, z])


def _cylinder(prim):
    from pxr import UsdGeom
    c = UsdGeom.Cylinder(prim)
    r, h, axis = c.GetRadiusAttr().Get(), c.GetHeightAttr().Get(), c.GetAxisAttr().Get()
    n = 24
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([np.cos(a) * r, np.sin(a) * r], 1)
    pts = np.concatenate([np.c_[ring, np.full(n, -h / 2)], np.c_[ring, np.full(n, h / 2)], [[0, 0, -h / 2], [0, 0, h / 2]]])
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    return pts[:, {'X': [2, 0, 1], 'Y': [1, 2, 0], 'Z': [0, 1, 2]}[axis]], np.array(tris)


def _fan_triangles(counts, indices):
    """Triangulate each USD polygon as a fan, preserving face order and winding."""
    if np.all(counts == 3):
        return indices.reshape(-1, 3)
    triangles_per_face = np.maximum(counts - 2, 0)
    face = np.repeat(np.arange(len(counts)), triangles_per_face)
    starts = np.cumsum(counts) - counts
    first = starts[face]
    face_start = np.cumsum(triangles_per_face) - triangles_per_face
    second = first + np.arange(len(face)) - face_start[face] + 1
    return np.column_stack((indices[first], indices[second], indices[second + 1]))


class HybridRoom:
    """Prepares the OVRTX stage (meshes only) and renders/composites the splat room for one LiveCameras."""

    def __init__(self, stage, cameras, size, chunks):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
        import torch
        import warp as wp

        started = time.perf_counter()
        self.rasterization = _import_gsplat()
        self.torch, self.wp = torch, wp
        self.device = 'cuda'
        self.width, self.height = size
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())

        # ---- splats (world frame) ----
        means, quats, scales, opacities, sh0 = [], [], [], [], []
        for prim in chunks:
            m = _world_row(prim, cache)
            linear = m[:3, :3].T
            scale = np.linalg.norm(linear, axis=0)
            positions = np.array(prim.GetAttribute('positions').Get(), np.float64)
            raw = prim.GetAttribute('orientations').Get()
            local = np.array(raw, np.float64)
            gf = raw[0]
            if not np.allclose(local[0], [gf.GetReal(), *gf.GetImaginary()], atol=1e-6):
                local = local[:, [3, 0, 1, 2]]
            local /= np.linalg.norm(local, axis=1, keepdims=True)
            means.append(positions @ m[:3, :3] + m[3, :3])
            quats.append(_quat_mul(_matrix_to_quat(linear / scale)[None], local))
            scales.append(np.array(prim.GetAttribute('scales').Get(), np.float64) * scale)
            opacities.append(np.array(prim.GetAttribute('opacities').Get(), np.float64))
            coeff = np.array(prim.GetAttribute('radiance:sphericalHarmonicsCoefficients').Get(), np.float64)
            sh0.append(coeff.reshape(len(positions), -1, 3)[:, 0])
        to = lambda parts: torch.from_numpy(np.concatenate(parts).astype(np.float32)).to(self.device)
        self.means, self.quats, self.scales = to(means), to(quats), to(scales)
        self.opacities, self.sh0 = to(opacities), to(sh0)[:, None, :]
        self.splat_count = int(self.means.shape[0])

        # ---- meshes (local to their body prim) for coverage and AO ----
        bodies = {path: ('robot', row) for path, row in zip(cameras.robot_paths, cameras.robot_rows)}
        bodies.update({path: ('scene', row) for path, row in zip(cameras.scene_paths, cameras.scene_rows)})
        body_indices = {path: i for i, path in enumerate(bodies)}
        body_list = list(bodies)
        skin_path = getattr(cameras, 'skin_path', None)
        self.skin_vertices = None
        local_pts, world_pts, owner, tris, offset = [], [], [], [], 0
        for prim in stage.Traverse():
            if (not prim.IsA(UsdGeom.Gprim) or prim.GetTypeName() == SPLAT_TYPE
                    or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible'
                    or UsdGeom.Imageable(prim).ComputePurpose() in ('guide', 'proxy')):
                continue
            if prim.GetTypeName() == 'Mesh':
                mesh = UsdGeom.Mesh(prim)
                pts = np.array(mesh.GetPointsAttr().Get() or [], np.float64)
                counts = np.array(mesh.GetFaceVertexCountsAttr().Get() or [], np.int64)
                index = np.array(mesh.GetFaceVertexIndicesAttr().Get() or [], np.int64)
                if not len(pts) or not len(counts):
                    continue
                tri = _fan_triangles(counts, index)
                if not len(tri):
                    continue
            elif prim.GetTypeName() == 'Cylinder':
                pts, tri = _cylinder(prim)
            else:
                continue
            world = _from_gf(cache.GetLocalToWorldTransform(prim))
            body, parent = -1, prim.GetPath()
            while parent != parent.absoluteRootPath:
                if str(parent) in body_indices:
                    body = body_indices[str(parent)]
                    break
                parent = parent.GetParentPath()
            frame = world
            if body >= 0:
                body_prim = stage.GetPrimAtPath(body_list[body])
                frame = np.linalg.inv(_from_gf(cache.GetLocalToWorldTransform(body_prim))) @ world
            if str(prim.GetPath()) == skin_path:
                self.skin_vertices = (offset, len(pts), frame[:3, :3].T, frame[:3, 3])
            local_pts.append(pts @ frame[:3, :3].T + frame[:3, 3])
            world_pts.append(pts @ world[:3, :3].T + world[:3, 3])
            owner.append(np.full(len(pts), body, np.int32))
            tris.append(tri + offset)
            offset += len(pts)
        self.body_rows = [bodies[path] for path in body_list]
        self.local_points = wp.array(np.concatenate(local_pts).astype(np.float32), dtype=wp.vec3, device=self.device)
        self.owner = wp.array(np.concatenate(owner), dtype=wp.int32, device=self.device)
        # the BVH is built over world positions (a BVH built over body-local positions, all near the origin, made every
        # ray test most triangles after the refit: 35-40 s per frame on A100)
        self.points = wp.array(np.concatenate(world_pts).astype(np.float32), dtype=wp.vec3, device=self.device)
        triangles = np.concatenate(tris).astype(np.int32)
        indices = wp.array(triangles.ravel(), dtype=wp.int32, device=self.device)
        self.mesh = wp.Mesh(points=self.points, indices=indices)
        self.triangle_count = len(triangles)
        self.refits, self.rebuild_every = 0, int(os.environ.get('HB_HYBRID_REBUILD_EVERY', '50'))
        self.use_ao = os.environ.get('HB_HYBRID_AO', '1') != '0'
        self.ao_dist = AO_DIST

        # ---- camera intrinsics (USD pinhole) ----
        self.intrinsics = []  # (fx, fy, cx, cy) in pixels at the output size, as gsplat_render.py
        for path in cameras.camera_paths:
            cam = UsdGeom.Camera(stage.GetPrimAtPath(path))
            f, ha, va = cam.GetFocalLengthAttr().Get(), cam.GetHorizontalApertureAttr().Get(), cam.GetVerticalApertureAttr().Get()
            ho, vo = cam.GetHorizontalApertureOffsetAttr().Get() or 0., cam.GetVerticalApertureOffsetAttr().Get() or 0.
            fx = f / ha * self.width
            fy = f / va * self.height if va else fx
            self.intrinsics.append((fx, fy, self.width / 2 + ho / ha * self.width, self.height / 2 - (vo / va * self.height if va else 0.)))

        # ---- the OVRTX stage: meshes only, black background, hidden lighting proxy ----
        proxy = self._proxy_asset(chunks[0])
        for prim in chunks:
            prim.SetActive(False)
        if proxy is not None:
            scan = chunks[0].GetParent()
            while scan.GetName() != 'Scan' and scan.GetParent() and not scan.GetParent().IsPseudoRoot():
                scan = scan.GetParent()
            if scan.GetName() != 'Scan':  # no scan frame: the chunks' grandparent
                scan = chunks[0].GetParent().GetParent()
            holder = stage.DefinePrim(scan.GetPath().AppendPath('Visual/HybridLightingProxy'), 'Xform')
            holder.GetReferences().AddReference(str(proxy))
            scale = float(os.environ.get('HB_HYBRID_PROXY_EMISSION', '0.82'))
            for prim in Usd.PrimRange(holder):
                if prim.IsA(UsdShade.Shader) and UsdShade.Shader(prim).GetIdAttr().Get() == 'UsdPreviewSurface':
                    preview = UsdShade.Shader(prim)
                    reader = next((UsdShade.Shader(c) for c in prim.GetParent().GetChildren()
                                   if UsdShade.Shader(c) and UsdShade.Shader(c).GetIdAttr().Get() == 'UsdPrimvarReader_float3'), None)
                    diffuse = preview.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f)
                    diffuse.GetAttr().ClearConnections()
                    diffuse.Set(Gf.Vec3f(0, 0, 0))
                    if reader is not None:
                        preview.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(), 'result')
                if prim.IsA(UsdGeom.Mesh):
                    api = UsdGeom.PrimvarsAPI(prim)
                    api.CreatePrimvar('hideForCamera', Sdf.ValueTypeNames.Bool).Set(True)
                    if scale != 1 and api.HasPrimvar('displayColor'):
                        colour = api.GetPrimvar('displayColor')
                        colour.Set(Vt.Vec3fArray.FromNumpy(np.asarray(colour.Get(), np.float32) * scale))
        self.dome = None
        if proxy is None:  # no scan mesh: light the meshes with a DomeLight showing the splat room (gsplat panorama)
            self.dome = self._room_dome(stage, cameras)
            self.ao_dist = DOME_AO_DIST
            lights = []
            for prim in stage.Traverse():
                if prim.GetTypeName() in ('RectLight', 'DiskLight', 'SphereLight'):
                    transform = _from_gf(cache.GetLocalToWorldTransform(prim))
                    axis = -transform[:3, 2]
                    lights.append((transform[:3, 3], axis / np.linalg.norm(axis)))
            if lights:
                positions, directions = np.asarray(lights, dtype=np.float32).transpose(1, 0, 2)
                self.light_positions = wp.array(positions, dtype=wp.vec3, device=self.device)
                self.light_directions = wp.array(directions, dtype=wp.vec3, device=self.device)
            else:
                self.light_positions = self.light_directions = wp.empty(0, dtype=wp.vec3, device=self.device)
        for path in cameras.products:
            product = stage.GetPrimAtPath(path)
            product.CreateAttribute('omni:rtx:background:source:type', Sdf.ValueTypeNames.Int).Set(2)
            product.CreateAttribute('omni:rtx:background:source:color', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0, 0, 0))
        stage.GetRootLayer().Save()
        self.proxy_path = str(holder.GetPath()) if proxy is not None else None
        self.proxy = None if proxy is None else str(proxy)
        self.setup_s = time.perf_counter() - started
        self.timing = dict(room_s=0., coverage_s=0., ao_s=0., composite_s=0., renders=0)
        print(f'[hybrid] {self.splat_count} splats, {self.triangle_count} triangles, proxy {self.proxy}, dome {self.dome}, '
              f'setup {self.setup_s:.1f} s', flush=True)

    def _room_dome(self, stage, cameras):
        """Use a head-camera panorama to approximate light reflected from the room."""
        from pxr import Sdf, UsdGeom, UsdLux
        from PIL import Image
        import torch
        cache = UsdGeom.XformCache()
        eye = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(cameras.camera_paths[0])).ExtractTranslation())
        n, faces = 512, []
        for f, u in (((1, 0, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, 1)),
                     ((0, 0, 1), (1, 0, 0)), ((0, 0, -1), (1, 0, 0))):
            f, u = np.array(f, float), np.array(u, float)
            w2c = np.eye(4)
            w2c[:3, :3] = np.stack([np.cross(f, u), -u, f])
            w2c[:3, 3] = -w2c[:3, :3] @ eye
            faces.append(w2c)
        k = torch.tensor([[n / 2, 0, n / 2], [0, n / 2, n / 2], [0, 0, 1.]], dtype=torch.float32, device=self.device)
        cube = self.rasterization(self.means, self.quats, self.scales, self.opacities, self.sh0,
                                  torch.tensor(np.array(faces), dtype=torch.float32, device=self.device),
                                  k.expand(6, 3, 3).contiguous(), n, n, sh_degree=0, packed=False, near_plane=0.01,
                                  far_plane=1000., with_ut=True, with_eval3d=True)[0].clamp(0, 1).cpu().numpy()
        h, w = 512, 1024
        v, u = np.meshgrid((np.arange(h) + .5) / h, (np.arange(w) + .5) / w, indexing='ij')
        theta, phi = v * np.pi, u * 2 * np.pi
        dirs = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1)
        pano, top = np.zeros((h, w, 3), np.float32), np.abs(dirs).max(-1)
        for i, w2c in enumerate(faces):
            cam = dirs @ w2c[:3, :3].T
            sel = (cam[..., 2] > 0) & (cam[..., 2] >= top - 1e-9)
            x = np.clip((cam[..., 0] / cam[..., 2] * n / 2 + n / 2).astype(int), 0, n - 1)
            y = np.clip((cam[..., 1] / cam[..., 2] * n / 2 + n / 2).astype(int), 0, n - 1)
            pano[sel] = cube[i][y[sel], x[sel]]
        path = Path(stage.GetRootLayer().realPath).parent/'hybrid_room_dome.png'
        Image.fromarray((pano * 255).round().astype(np.uint8)).save(path)
        domes = [p for p in stage.Traverse() if p.GetTypeName() == 'DomeLight']
        dome = domes[0] if domes else UsdLux.DomeLight.Define(stage, '/World/HybridRoomDome').GetPrim()
        for extra in domes[1:]:
            extra.SetActive(False)
        dome.CreateAttribute('inputs:intensity', Sdf.ValueTypeNames.Float).Set(float(os.environ.get('HB_HYBRID_DOME_INTENSITY', '800')))
        dome.CreateAttribute('inputs:texture:file', Sdf.ValueTypeNames.Asset).Set(str(path))
        dome.CreateAttribute('inputs:texture:format', Sdf.ValueTypeNames.Token).Set('latlong')
        dome.CreateAttribute('inputs:color', Sdf.ValueTypeNames.Color3f).Set((1., 1., 1.))
        return str(path)

    @staticmethod
    def _proxy_asset(chunk):
        """The scan's coloured visual mesh next to its splats (HumanWorld scenes: usd/<id>/assets/mesh/mesh.usdc)."""
        override = os.environ.get('HB_HYBRID_PROXY')
        if override:
            return Path(override) if override != 'none' else None
        for spec in chunk.GetPrimStack():
            layer = Path(spec.layer.realPath or '')
            for parent in layer.parents:
                candidate = parent/'assets/mesh/mesh.usdc'
                if parent.name == 'assets' and (parent/'mesh/mesh.usdc').is_file():
                    return parent/'mesh/mesh.usdc'
                if candidate.is_file():
                    return candidate
        print('[hybrid] no scan mesh for lighting: using a room-panorama DomeLight', flush=True)
        return None

    # ------------------------------------------------------------------------------------------------------------
    def _views(self, cam_worlds, width, height):
        torch = self.torch
        flip = np.diag([1., -1., -1., 1.])  # USD camera (-Z forward, +Y up) -> OpenCV
        viewmats, ks = [], []
        s = width / self.width
        for c2w, (fx, fy, cx, cy) in zip(cam_worlds, self.intrinsics):
            r = c2w.copy()
            r[:3, :3] /= np.linalg.norm(r[:3, :3], axis=0, keepdims=True)
            viewmats.append(np.linalg.inv(r @ flip))
            ks.append([[fx * s, 0, cx * s], [0, fy * s, cy * s], [0, 0, 1.]])
        return (torch.tensor(np.array(viewmats), dtype=torch.float32, device=self.device),
                torch.tensor(np.array(ks), dtype=torch.float32, device=self.device))

    def render(self, body_world, cam_worlds, skin=None):
        """body_world: (bodies, 4, 4) column matrices indexed like body_q; cam_worlds: two 4x4 camera-to-world (USD).
        Returns per view (room HxWx3 float 0-255, coverage HxW, ao factor HxW)."""
        torch, wp = self.torch, self.wp
        W, H, S = self.width, self.height, SUPERSAMPLE
        t0 = time.perf_counter()
        viewmats, ks = self._views(cam_worlds, W * S, H * S)
        room = self.rasterization(self.means, self.quats, self.scales, self.opacities, self.sh0, viewmats, ks, W * S, H * S,
                                  sh_degree=0, packed=False, near_plane=0.01, far_plane=1000.,
                                  with_ut=True, with_eval3d=True)[0].clamp(0, 1)
        room = torch.nn.functional.avg_pool2d(room.permute(0, 3, 1, 2), S).permute(0, 2, 3, 1) * 255.
        vm1, k1 = self._views(cam_worlds, W, H)
        depth = self.rasterization(self.means, self.quats, self.scales, self.opacities, self.sh0, vm1, k1, W, H,
                                   sh_degree=0, packed=False, near_plane=0.01, far_plane=1000., render_mode='ED')[0][..., 0]
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        if self.skin_vertices is not None and skin is not None:
            offset, count, rotation, translation = self.skin_vertices
            if skin.shape != (count, 3):
                raise ValueError(f'Expected {count} vertices for the deforming tool, got {skin.shape}')
            points = wp.array((skin @ rotation + translation).astype(np.float32), dtype=wp.vec3, device=self.device)
            wp.copy(self.local_points, points, dest_offset=offset, count=count)
        mats = np.stack([body_world[row] for _, row in self.body_rows] + [np.eye(4)]).astype(np.float32)
        wp.launch(_move_points, dim=self.points.shape[0],
                  inputs=[self.local_points, self.owner, wp.array(mats, dtype=wp.mat44, device=self.device), len(mats) - 1, self.points])
        self.mesh.refit()
        self.refits += 1
        if self.rebuild_every and self.refits % self.rebuild_every == 0:  # bodies drift far from the build pose
            self.mesh = wp.Mesh(points=self.points, indices=self.mesh.indices)
        samples = (len(cam_worlds), H * S, W * S)
        hits = wp.zeros(samples, dtype=float, device=self.device)
        shown = wp.zeros_like(hits)
        cams = wp.array(np.stack(cam_worlds).astype(np.float32), dtype=wp.mat44, device=self.device)
        intr = wp.array(np.array(self.intrinsics, np.float32) * S, dtype=wp.vec4, device=self.device)
        wp.launch(_primary, dim=samples, inputs=[self.mesh.id, cams, intr, wp.from_torch(depth.contiguous()), S,
                                                         OCCLUSION_MARGIN_M, hits, shown])
        hit = torch.nn.functional.avg_pool2d(wp.to_torch(hits)[:, None], S)[:, 0]
        coverage = torch.nn.functional.avg_pool2d(wp.to_torch(shown)[:, None], S)[:, 0]
        # OVRTX drew every mesh (no splats to hide them): keep the visible share of each pixel's mesh colour
        self.mesh_weight = torch.where(hit > 0, coverage / hit.clamp(min=1e-6), torch.zeros_like(hit))
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        factor = torch.ones_like(coverage)
        if self.use_ao:
            for i, c2w in enumerate(cam_worlds):
                transform = torch.as_tensor(c2w, dtype=torch.float32, device=self.device)
                pts, nrm = self._room_geometry(depth[i], k1[i], transform)
                points = wp.from_torch(pts.reshape(-1, 3).contiguous(), dtype=wp.vec3)
                normals = wp.from_torch(nrm.reshape(-1, 3).contiguous(), dtype=wp.vec3)
                occ = wp.empty(H * W, dtype=float, device=self.device)
                wp.launch(_ambient_occlusion, dim=H * W, inputs=[
                    self.mesh.id, points, normals, AO_RAYS, self.ao_dist, 7, occ,
                ])
                ao = _denoise(torch, wp.to_torch(occ).reshape(H, W), pts, nrm)
                if self.dome is None:
                    factor[i] = AO_BOUNCE + (1 - AO_BOUNCE) * ao
                else:
                    direct = wp.empty_like(occ)
                    wp.launch(_direct_occlusion, dim=H * W, inputs=[
                        self.mesh.id, points, normals, self.light_positions, self.light_directions, direct,
                    ])
                    blocked = _denoise(torch, wp.to_torch(direct).reshape(H, W), pts, nrm)
                    # The panorama provides reflection light to OVRTX meshes. Approximate the missing room-side
                    # attenuation using ambient visibility and the fraction of local light blocked by meshes.
                    shade = 0.90 - 0.27 * (1.0 - ao) - 0.22 * blocked
                    factor[i] = torch.where(depth[i] > 0, shade, 1.0)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        self.timing['room_s'] += t1 - t0
        self.timing['coverage_s'] += t2 - t1
        self.timing['ao_s'] += t3 - t2
        self.timing['renders'] += 1
        return room, coverage, factor

    def composite(self, ovrtx_rgb: dict, views, room, coverage, factor) -> dict:
        """OVRTX meshes (premultiplied on black) over the AO-darkened room."""
        torch = self.torch
        t0 = time.perf_counter()
        out = {}
        for i, view in enumerate(views):
            meshes = torch.from_numpy(ovrtx_rgb[view].astype(np.float32)).to(self.device) * self.mesh_weight[i][..., None]
            rgb = meshes + (1 - coverage[i])[..., None] * room[i] * factor[i][..., None]
            out[view] = rgb.clamp(0, 255).round().to(torch.uint8).cpu().numpy()
        self.timing['composite_s'] += time.perf_counter() - t0
        return out

    def _room_geometry(self, depth, k, c2w_usd):
        torch = self.torch
        H, W = depth.shape
        valid = (depth > 0).float()[None, None]  # smoothed depth for normals: splat depth is noisy on flat walls
        blur = lambda x: torch.nn.functional.avg_pool2d(x, 9, 1, 4, count_include_pad=False)
        smooth = (blur(depth[None, None] * valid) / blur(valid).clamp(min=1e-6))[0, 0]
        depth = torch.where(depth > 0, smooth, depth)
        v, u = torch.meshgrid(torch.arange(H, device=self.device) + .5, torch.arange(W, device=self.device) + .5, indexing='ij')
        cam = torch.stack([(u - k[0, 2]) / k[0, 0] * depth, -(v - k[1, 2]) / k[1, 1] * depth, -depth], -1)  # USD camera axes
        rot = c2w_usd[:3, :3] / c2w_usd[:3, :3].norm(dim=0, keepdim=True)
        world = cam @ rot.T + c2w_usd[:3, 3]
        dx, dy = torch.zeros_like(world), torch.zeros_like(world)
        dx[:, 1:-1] = world[:, 2:] - world[:, :-2]
        dy[1:-1] = world[2:] - world[:-2]
        n = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
        n = torch.where(((c2w_usd[:3, 3] - world) * n).sum(-1, keepdim=True) < 0, -n, n)
        return world, n


def _denoise(torch, ao, points, normals, radius=5, sigma_px=3.0, sigma_depth=0.03, normal_power=8.0):
    h, w = ao.shape
    k = 2 * radius + 1
    pad = lambda x: torch.nn.functional.pad(x.permute(2, 0, 1)[None], (radius,) * 4, mode='replicate')
    unfold = lambda x: torch.nn.functional.unfold(pad(x), k).view(x.shape[-1], k * k, h, w)
    a = unfold(ao[..., None])[0]
    pt, nm = unfold(points), unfold(normals)
    yy, xx = torch.meshgrid(torch.arange(-radius, radius + 1, device=ao.device), torch.arange(-radius, radius + 1, device=ao.device), indexing='ij')
    spatial = torch.exp(-(xx ** 2 + yy ** 2).float() / (2 * sigma_px ** 2)).reshape(-1, 1, 1)
    weight = (spatial * torch.exp(-(pt - points.permute(2, 0, 1)[:, None]).norm(dim=0) / sigma_depth)
              * (nm * normals.permute(2, 0, 1)[:, None]).sum(0).clamp(min=0) ** normal_power)
    weight_sum = weight.sum(0)
    return torch.where(weight_sum > 0, (weight * a).sum(0) / weight_sum.clamp(min=1e-6), ao)


def _kernels():
    import warp as wp

    @wp.kernel
    def move_points(local: wp.array(dtype=wp.vec3), owner: wp.array(dtype=wp.int32), mats: wp.array(dtype=wp.mat44),
                    static_index: int, out: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        b = owner[i]
        if b < 0:
            b = static_index
        out[i] = wp.transform_point(mats[b], local[i])

    @wp.kernel
    def primary(mesh: wp.uint64, cams: wp.array(dtype=wp.mat44), intr: wp.array(dtype=wp.vec4), splat_depth: wp.array3d(dtype=float),
                ss: int, margin: float, hits: wp.array3d(dtype=float), shown: wp.array3d(dtype=float)):
        v, y, x = wp.tid()
        c = cams[v]
        k = intr[v]
        d_cam = wp.vec3((float(x) + 0.5 - k[2]) / k[0], -(float(y) + 0.5 - k[3]) / k[1], -1.0)
        origin = wp.vec3(c[0, 3], c[1, 3], c[2, 3])
        d = wp.normalize(wp.transform_vector(c, d_cam))
        q = wp.mesh_query_ray(mesh, origin, d, 1000.0)
        if q.result:
            hits[v, y, x] = 1.0
            z = q.t / wp.length(d_cam)  # camera-axis depth, like gsplat's
            room = splat_depth[v, y / ss, x / ss]
            if room <= 0.0 or z <= room + margin:
                shown[v, y, x] = 1.0

    @wp.kernel
    def ambient_occlusion(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), nrms: wp.array(dtype=wp.vec3), n_rays: int,
                          max_dist: float, seed: int, out: wp.array(dtype=float)):
        i = wp.tid()
        n = nrms[i]
        if wp.length(n) < 0.5:
            out[i] = 1.0
            return
        p = pts[i] + n * 0.004
        a = wp.vec3(1.0, 0.0, 0.0)
        if wp.abs(n[0]) > 0.9:
            a = wp.vec3(0.0, 1.0, 0.0)
        t = wp.normalize(wp.cross(n, a))
        b = wp.cross(n, t)
        state = wp.rand_init(seed, i)
        hits = float(0.0)
        for k in range(n_rays):
            u1 = wp.randf(state)
            u2 = wp.randf(state)
            r = wp.sqrt(u1)
            phi = 6.2831853 * u2
            d = t * (r * wp.cos(phi)) + b * (r * wp.sin(phi)) + n * wp.sqrt(1.0 - u1)
            q = wp.mesh_query_ray(mesh, p, d, max_dist)
            if q.result:
                hits += 1.0
        out[i] = 1.0 - hits / float(n_rays)

    @wp.kernel
    def direct_occlusion(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3),
                         lights: wp.array(dtype=wp.vec3), axes: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
        i = wp.tid()
        n = normals[i]
        out[i] = 0.0
        if wp.length(n) < 0.5:
            return
        origin = points[i] + n * 0.004
        total = float(0)
        blocked = float(0)
        for light in range(lights.shape[0]):
            delta = lights[light] - origin
            distance = wp.length(delta)
            if distance > 0.01:
                direction = delta / distance
                weight = wp.max(wp.dot(n, direction), 0.0) / (distance * distance)
                if weight > 0.0 and wp.dot(-direction, axes[light]) > 0.0:
                    total += weight
                    hit = wp.mesh_query_ray(mesh, origin, direction, distance - 0.01)
                    if hit.result:
                        blocked += weight
        if total > 0.0:
            out[i] = blocked / total

    return move_points, primary, ambient_occlusion, direct_occlusion


_move_points, _primary, _ambient_occlusion, _direct_occlusion = _kernels()


def hybrid_class(base, views, size):
    """`base` (a LiveCameras subclass) with the splat room rasterized and composited under OVRTX's meshes."""

    class Hybrid(base):
        def __init__(self, directory, **init):
            if os.environ.get('HB_HYBRID_DUMP'):  # replay inputs for hybrid_compare.py
                import pickle
                out = Path(os.environ['HB_HYBRID_DUMP'])
                out.mkdir(parents=True, exist_ok=True)
                (out/'init.pkl').write_bytes(pickle.dumps(init))
            super().__init__(directory, **init)

        def setup_stage(self, stage, first):
            super().setup_stage(stage, first)
            from pxr import UsdGeom

            chunks = [prim for prim in stage.Traverse() if prim.GetTypeName() == SPLAT_TYPE]
            custom_exposure = any(
                UsdGeom.Camera(stage.GetPrimAtPath(path)).GetExposureAttr().Get()
                for path in self.camera_paths
            )
            self.hybrid = None
            if not chunks:
                print('[hybrid] stage has no Gaussian splats; using OVRTX', flush=True)
            elif custom_exposure:
                print('[hybrid] using OVRTX to apply the requested exposure to the whole frame', flush=True)
            else:
                self.hybrid = HybridRoom(stage, self, size, chunks)
                self.backend = 'hybrid'

        def _render_images(self, frame):
            if self.hybrid is None:
                return super()._render_images(frame)
            t0 = time.perf_counter()
            meshes = super()._render_images(frame)
            timing = self.hybrid.timing
            timing['ovrtx_s'] = timing.get('ovrtx_s', 0.) + time.perf_counter() - t0
            world = self.pose_matrices(np.asarray(frame['body_q'], float))
            torso = world[self.torso_row]
            cams = [torso @ local for local in self.camera_local]
            room, coverage, factor = self.hybrid.render(world, cams, frame.get('skin'))
            images = self.hybrid.composite(meshes, views, room, coverage, factor)
            if os.environ.get('HB_HYBRID_VERBOSE') == '1':
                t = self.hybrid.timing
                print(f'[hybrid {os.getpid()} {self.directory.name}] frame {self.frames} ovrtx {time.perf_counter() - t0:.3f} s total; '
                      f'cumulative ovrtx {t["ovrtx_s"]:.2f} room {t["room_s"]:.2f} coverage {t["coverage_s"]:.2f} ao {t["ao_s"]:.2f}',
                      flush=True)
            if os.environ.get('HB_HYBRID_DUMP'):
                out = Path(os.environ['HB_HYBRID_DUMP'])
                out.mkdir(parents=True, exist_ok=True)
                if self.frames in (1, 10, 40, 100):
                    import pickle
                    (out/f'frame{self.frames:04d}.pkl').write_bytes(pickle.dumps(frame))
                    np.savez_compressed(out/f'frame{self.frames:04d}.npz', **{f'{v}_meshes': meshes[v] for v in views},
                                        **{f'{v}_final': images[v] for v in views},
                                        **{f'{v}_room': room[i].round().byte().cpu().numpy() for i, v in enumerate(views)},
                                        **{f'{v}_coverage': coverage[i].cpu().numpy() for i, v in enumerate(views)},
                                        **{f'{v}_ao': factor[i].cpu().numpy() for i, v in enumerate(views)},
                                        body_q=np.asarray(frame['body_q'], np.float32))
            return images

        def close(self):
            hybrid = getattr(self, 'hybrid', None)
            if hybrid is not None and hybrid.timing['renders']:
                n = hybrid.timing['renders']
                print('[hybrid] per frame ' + ', '.join(f'{k[:-2]} {1000 * v / n:.1f} ms' for k, v in hybrid.timing.items()
                                                         if k.endswith('_s')), flush=True)
            super().close()

    Hybrid.__name__ = Hybrid.__qualname__ = f'Hybrid{base.__name__}'
    return Hybrid
