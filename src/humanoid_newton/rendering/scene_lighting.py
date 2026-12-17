"""Scene-authored USD area lights, independent of physics and camera ownership."""
import math
import re


CUBEMAP_VIEWS = {
    'px': ((1, 0, 0), (0, 0, 1)), 'nx': ((-1, 0, 0), (0, 0, 1)),
    'py': ((0, 1, 0), (0, 0, 1)), 'ny': ((0, -1, 0), (0, 0, 1)),
    'pz': ((0, 0, 1), (0, -1, 0)), 'nz': ((0, 0, -1), (0, 1, 0)),
}


def author_inserted_splat_shadows(stage, task_layout, root='/World/envs/env_0'):
    """Give isolated task-inserted scans native shadows on the derived stage.

    Unauthored particle fields do not cast shadows in OVRTX. Room radiance and
    explicit asset shadow opinions remain unchanged; source layers are not edited.
    """
    from pxr import Sdf, Usd
    enabled = []
    for instance in (task_layout or {}).get('add_instances', []):
        prim = stage.GetPrimAtPath(f"{root}/objects/{instance['name']}")
        if not prim:
            continue
        for field in Usd.PrimRange(prim):
            if field.GetTypeName() != 'ParticleField3DGaussianSplat':
                continue
            attribute = field.GetAttribute('primvars:doNotCastShadows')
            if not attribute or not attribute.HasAuthoredValueOpinion():
                attribute = field.CreateAttribute('primvars:doNotCastShadows', Sdf.ValueTypeNames.Bool)
                attribute.Set(False)
            if attribute.Get() is False:
                enabled.append(str(field.GetPath()))
    return enabled


def cubemap_to_latlong(faces, height):
    """Resample six square RGB views to a 2:1 map with its pole along world +Z.

    Input/output retain their color space and range. This is an LDR lighting
    estimate when supplied display-referred splat RGB, not measured HDR radiance.
    No missing regions are filled or reconstructed.
    """
    import numpy as np
    if set(faces) != set(CUBEMAP_VIEWS) or type(height) is not int or height < 2:
        raise ValueError('Expected six named cubemap faces and a positive map height')
    shape = np.asarray(faces['px']).shape
    if len(shape) != 3 or shape[0] != shape[1] or shape[2] != 3:
        raise ValueError('Cubemap faces must be square RGB arrays')
    if any(np.asarray(f).shape != shape or not np.isfinite(f).all() for f in faces.values()):
        raise ValueError('Cubemap faces must share a finite RGB shape')
    lon = (np.arange(2*height)+.5)/(2*height)*2*np.pi-np.pi
    lat = np.pi/2-(np.arange(height)+.5)/height*np.pi
    lon, lat = np.meshgrid(lon, lat)
    dirs = np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], axis=-1)
    image = np.zeros((*lat.shape, 3), dtype=np.float32)
    best = np.full(lat.shape, -np.inf)
    for name, (direction, up) in CUBEMAP_VIEWS.items():
        direction, up = np.asarray(direction), np.asarray(up)
        depth = dirs @ direction
        use = (depth > 0) & (depth > best)
        u = dirs @ np.cross(direction, up) / np.maximum(depth, 1e-6)
        v = dirs @ up / np.maximum(depth, 1e-6)
        col = np.clip(((u+1)/2*shape[0]).astype(int), 0, shape[0]-1)
        row = np.clip(((1-v)/2*shape[0]).astype(int), 0, shape[0]-1)
        image[use] = np.asarray(faces[name])[row[use], col[use]]
        best = np.where(use, depth, best)
    return image


def validate_area_lights(lights):
    names = set()
    for light in lights:
        name = light['name']
        if not re.fullmatch(r'[a-z][a-z0-9_]*', name) or name in names:
            raise ValueError(f'Invalid or duplicate light name: {name}')
        names.add(name)
        for key in ('position_m', 'target_m'):
            if len(light[key]) != 3 or not all(math.isfinite(v) for v in light[key]):
                raise ValueError(f'Invalid {key} for light {name}')
        if math.dist(light['position_m'], light['target_m']) < 1e-6:
            raise ValueError(f'Light {name} needs a distinct target')
        for key in ('width_m', 'height_m', 'intensity', 'temperature_k'):
            if not math.isfinite(light[key]) or light[key] <= 0:
                raise ValueError(f'Invalid {key} for light {name}')
        if light.get('shaping') is not None:
            shaping = light['shaping']
            for key in ('cone_angle_deg', 'cone_softness', 'focus'):
                if not math.isfinite(shaping[key]):
                    raise ValueError(f'Invalid shaping {key} for light {name}')
            if (not 0 <= shaping['cone_angle_deg'] <= 180
                    or not 0 <= shaping['cone_softness'] <= 1 or shaping['focus'] < 0):
                raise ValueError(f'Invalid angular shaping for light {name}')


def validate_distant_lights(lights):
    names = set()
    for light in lights:
        name = light.get('name', '')
        if (set(light) != {'name', 'direction', 'intensity', 'angle_deg', 'color_rgb'}
                or not re.fullmatch(r'[a-z][a-z0-9_]*', name) or name in names):
            raise ValueError(f'Invalid distant light: {light}')
        names.add(name)
        if (len(light['direction']) != 3 or not all(math.isfinite(v) for v in light['direction'])
                or math.hypot(*light['direction']) < 1e-6):
            raise ValueError(f'Invalid direction for light {name}')
        if not math.isfinite(light['intensity']) or light['intensity'] <= 0 or not 0 < light['angle_deg'] < 90:
            raise ValueError(f'Invalid intensity or angle for light {name}')
        if len(light['color_rgb']) != 3 or not all(math.isfinite(v) and 0 <= v <= 1 for v in light['color_rgb']):
            raise ValueError(f'Invalid color_rgb for light {name}')


def validate_shadow_catcher(catcher):
    if catcher is None:
        return
    bounds = catcher.get('bounds_xy_m', [])
    if (set(catcher) != {'bounds_xy_m', 'z_m'} or len(bounds) != 4
            or not all(math.isfinite(v) for v in [*bounds, catcher['z_m']])
            or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]):
        raise ValueError(f'Invalid shadow catcher: {catcher}')


def add_distant_lights(stage, root, lights):
    """Sun-like keys. `direction` is the world travel direction (Z up); intensity is normalized by angle."""
    from pxr import Gf, UsdGeom, UsdLux
    validate_distant_lights(lights)
    for config in lights:
        light = UsdLux.DistantLight.Define(stage, root + '/lighting/' + config['name'])
        light.CreateIntensityAttr(config['intensity'])
        light.CreateAngleAttr(config['angle_deg'])
        light.CreateNormalizeAttr(True)
        light.CreateColorAttr(Gf.Vec3f(*config['color_rgb']))
        direction = Gf.Vec3d(*config['direction']).GetNormalized()
        rotation = Gf.Rotation(Gf.Vec3d(0., 0., -1.), direction)   # DistantLight emits along local -Z
        UsdGeom.Xformable(light).AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(rotation.GetQuat()))


def add_shadow_catcher(stage, root, catcher):
    """Display-only matte floor for scanned (splat) rooms, which do not receive mesh shadows.

    OVRTX's default-enabled matte pass composites the shadows this quad receives over the splat
    background, grounding robots and props. It has no physics API and is authored after the Newton
    model is built. Other renderers would draw it as a plain grey quad: enable it only for OVRTX scenes.
    """
    from pxr import Sdf, UsdGeom
    validate_shadow_catcher(catcher)
    if catcher is None:
        return
    x0, y0, x1, y1 = catcher['bounds_xy_m']
    z = catcher['z_m']
    floor = UsdGeom.Mesh.Define(stage, root + '/lighting/shadow_catcher')
    floor.CreatePointsAttr([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateNormalsAttr([(0., 0., 1.)] * 4)
    floor.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    floor.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdGeom.PrimvarsAPI(floor).CreatePrimvar('isMatteObject', Sdf.ValueTypeNames.Bool).Set(True)


def dome_gradient_texture(lower: float):
    """A latlong dome texture (pole +Z): the upper hemisphere white, the lower one at ``lower`` of it; made once per
    value under cache/lighting/. A uniform dome lights a scanned room from below its floor too: a desk then blocks
    that light on the wall above it (task b4: a dark cloud, the wall 109 against 154 beside it), while no dome at
    all leaves whatever the ceiling fixtures do not reach black (the underside of a carried cushion)."""
    import numpy as np
    from PIL import Image
    from humanoid_newton.runtime.project_catalog import REPO_ROOT
    lower = float(lower)
    if not 0. <= lower <= 1.:
        raise ValueError(f'dome lower share must be within [0, 1], got {lower}')
    path = REPO_ROOT/'cache/lighting'/f'dome_lower_{round(lower*1000):04d}.png'
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        image = np.full((64, 128, 3), 255, np.uint8)
        image[32:] = round(255*lower)
        temporary = path.with_suffix(f'.{__import__("os").getpid()}.png')
        Image.fromarray(image).save(temporary)
        temporary.replace(path)
    return path


def add_area_lights(stage, root, lights):
    """RectLights emit down local -Z; position/target use world metres, Z up.

    Intensity uses USD's non-normalized luminance scale, not a claimed lux value.
    Larger emitting surfaces produce softer shadows and broader reflections.
    """
    import numpy as np
    from pxr import Gf, UsdGeom, UsdLux
    validate_area_lights(lights)
    for config in lights:
        light = UsdLux.RectLight.Define(stage, root + '/lighting/' + config['name'])
        light.CreateWidthAttr(config['width_m'])
        light.CreateHeightAttr(config['height_m'])
        light.CreateIntensityAttr(config['intensity'])
        light.CreateNormalizeAttr(False)
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(config['temperature_k'])
        if config.get('shaping') is not None:
            values = config['shaping']
            shaping = UsdLux.ShapingAPI.Apply(light.GetPrim())
            shaping.CreateShapingConeAngleAttr(values['cone_angle_deg'])
            shaping.CreateShapingConeSoftnessAttr(values['cone_softness'])
            shaping.CreateShapingFocusAttr(values['focus'])
        position = np.asarray(config['position_m'], dtype=float)
        backward = position - np.asarray(config['target_m'], dtype=float)
        backward /= np.linalg.norm(backward)
        reference = np.array([0., 1., 0.]) if abs(backward[2]) > .99 else np.array([0., 0., 1.])
        right = np.cross(reference, backward)
        right /= np.linalg.norm(right)
        up = np.cross(backward, right)
        matrix = np.eye(4)
        matrix[:3, :3] = np.array([right, up, backward])
        matrix[3, :3] = position
        UsdGeom.Xformable(light).AddTransformOp().Set(Gf.Matrix4d(matrix.tolist()))
