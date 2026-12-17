"""Small household props with separate visuals and bounded primitive collisions."""
import math
import os
from pathlib import Path


CERAMIC_TUMBLER_VOLUME_RATIO = 0.60
CERAMIC_TUMBLER_LINEAR_SCALE = CERAMIC_TUMBLER_VOLUME_RATIO ** (1.0 / 3.0)
CERAMIC_TUMBLER_MASS_KG = 0.18 * CERAMIC_TUMBLER_VOLUME_RATIO
CERAMIC_TUMBLER_SIZE_M = tuple(
    value * CERAMIC_TUMBLER_LINEAR_SCALE for value in (0.08, 0.08, 0.11)
)
CERAMIC_TUMBLER_HALF_EXTENTS_M = tuple(
    value * CERAMIC_TUMBLER_LINEAR_SCALE for value in (0.041, 0.041, 0.055)
)


def _material(stage, name, color, roughness=.45, root="/World/home"):
    from pxr import Sdf, UsdShade
    material = UsdShade.Material.Define(stage, root + '/materials/' + name)
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('surface'))
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return material


def _box(stage, path, size, position, material=None, collision=False, yaw=0.):
    from pxr import UsdGeom, UsdPhysics, UsdShade
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.)
    cube.AddTranslateOp().Set(position)
    cube.AddRotateZOp().Set(yaw)
    cube.AddScaleOp().Set(size)
    if material:
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    if collision:
        cube.CreatePurposeAttr('guide')
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def _lathe(stage, path, profile, material, segments=32):
    """Closed lathed cross-section; 32 visual segments, never a collision mesh."""
    from pxr import UsdGeom, UsdShade
    points, rings, indices, counts = [], [], [], []
    for radius, z in profile:
        if radius == 0:
            rings.append([len(points)]*segments)
            points.append((0., 0., z))
        else:
            rings.append(list(range(len(points), len(points)+segments)))
            points.extend((radius*math.cos(i*2*math.pi/segments), radius*math.sin(i*2*math.pi/segments), z)
                          for i in range(segments))
    for row in range(len(rings)):
        next_row = (row+1) % len(rings)
        for col in range(segments):
            nxt = (col+1) % segments
            face = list(dict.fromkeys([rings[row][col], rings[row][nxt], rings[next_row][nxt], rings[next_row][col]]))
            if len(face) >= 3:
                indices.extend(face)
                counts.append(len(face))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr('none')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return sum(count-2 for count in counts)


def resolve_prop_positions(offset, positions=None):
    """Resolve default island positions or accept explicitly authored world poses.

    Explicit positions may target any static support surface; the viewer handles
    surface placement. This only authors initial conditions and never edits a
    running rigid body.
    """
    defaults = {'ceramic_tumbler_001': (2.3, 1.5, .92 + CERAMIC_TUMBLER_HALF_EXTENTS_M[2]),
                'water_bottle_001': (2.3, 2.05, 1.04)}
    half = {'ceramic_tumbler_001': CERAMIC_TUMBLER_HALF_EXTENTS_M,
            'water_bottle_001': (.034, .034, .12)}
    explicit = bool(positions)
    positions = {} if positions is None else positions
    if not isinstance(positions, dict) or positions.keys() - defaults.keys():
        raise ValueError('Unknown household prop initial position')
    result = {name: tuple(a+b for a, b in zip(value, offset))
              for name, value in defaults.items()}
    for name, value in positions.items():
        if (not isinstance(value, (tuple, list)) or len(value) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
            raise ValueError('Prop position requires three finite world coordinates')
        result[name] = tuple(value)
    if not explicit:
        # The initial default pose must still fit the calibrated island support dimensions.
        for name, (x, y, z) in result.items():
            hx, hy, hz = half[name]
            if (abs(x-(2.3+offset[0]))+hx > .47-.005
                    or abs(y-(1.9+offset[1]))+hy > .95-.005
                    or abs(z-hz-(.92+offset[2])) > 1e-6):
                raise ValueError('Default prop must rest within the island support')
    a, b = defaults
    if all(abs(result[a][axis]-result[b][axis]) < half[a][axis]+half[b][axis]+.005
           for axis in (0, 1)):
        raise ValueError('Initial household props overlap')
    return result


def add_household_props(stage, root: str, active_zones: set[str],
                        island_offset_m: tuple[float, float, float] = (0., 0., 0.),
                        initial_positions_m=None, initial_yaw_deg=None,
                        accessory_positions_m=None, accessory_yaw_deg=None,
                        exclude_dynamic_names=None) -> list[dict]:
    """Add two dynamic task objects and three static visual accessories.

    Dynamic body origins are at bounding-box centres. Positions are metres,
    Z-up; mass and conservative box-derived inertia are authored in SI units.
    """
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    positions = resolve_prop_positions(island_offset_m, initial_positions_m)
    excluded = set(exclude_dynamic_names or ())
    if excluded - {'water_bottle_001', 'ceramic_tumbler_001'}:
        raise ValueError('Unknown excluded household prop')
    if initial_positions_m and 'kitchen' not in active_zones:
        raise ValueError('Cannot configure kitchen props in an inactive zone')
    initial_yaw_deg = {} if initial_yaw_deg is None else initial_yaw_deg
    accessory_positions_m = {} if accessory_positions_m is None else accessory_positions_m
    accessory_yaw_deg = {} if accessory_yaw_deg is None else accessory_yaw_deg
    prop_names = {'ceramic_tumbler_001', 'water_bottle_001'}
    accessory_names = {'wood_tray_001', 'ceramic_bowl_001', 'book_001'}
    if (not isinstance(initial_yaw_deg, dict) or not isinstance(accessory_positions_m, dict)
            or not isinstance(accessory_yaw_deg, dict)
            or set(initial_yaw_deg) - prop_names or set(accessory_positions_m) - accessory_names
            or set(accessory_yaw_deg) - accessory_names):
        raise ValueError('Unknown household prop or accessory pose')
    if any(not isinstance(value, (tuple, list)) or len(value) != 3
           or any(not math.isfinite(v) for v in value) for value in accessory_positions_m.values()):
        raise ValueError('Accessory position requires three finite coordinates')
    if any(not math.isfinite(value) for value in initial_yaw_deg.values()) or any(
            not math.isfinite(value) for value in accessory_yaw_deg.values()):
        raise ValueError('Household prop rotation must be finite')
    ceramic = _material(stage, 'prop_ceramic', (.8,.76,.65), .24, root=root)
    green = _material(stage, 'prop_bottle', (.10,.24,.18), .3, root=root)
    dark = _material(stage, 'prop_cap', (.035,.035,.04), .55, root=root)
    wood = _material(stage, 'prop_tray', (.36,.23,.13), .6, root=root)
    report = []
    for name, position, size, mass in [
        ('ceramic_tumbler_001',
         (2.3, 1.5, .92 + CERAMIC_TUMBLER_HALF_EXTENTS_M[2]),
         CERAMIC_TUMBLER_SIZE_M, CERAMIC_TUMBLER_MASS_KG),
        ('water_bottle_001', (2.3,2.05,.92+.12), (.068,.068,.24), .35),
    ]:
        if 'kitchen' not in active_zones or name in excluded:
            continue
        position = positions[name]
        path = root + '/props/' + name
        body = UsdGeom.Xform.Define(stage, path)
        body.AddTranslateOp().Set(position)
        body.AddRotateZOp().Set(initial_yaw_deg.get(name, 0.0))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        inertia = UsdPhysics.MassAPI.Apply(body.GetPrim())
        inertia.CreateMassAttr(mass)
        # The water bottle is modelled half full: its mass centre sits 5 cm below the bbox centre, and its base
        # collider spans the body width; with a centred mass on a 5 cm base it tipped over at ~12 deg.
        inertia.CreateCenterOfMassAttr((0., 0., -.05) if name == 'water_bottle_001' else (0., 0., 0.))
        inertia.CreateDiagonalInertiaAttr(Gf.Vec3f(*(mass*(size[(i+1)%3]**2+size[(i+2)%3]**2)/12 for i in range(3))))
        physics_material = UsdShade.Material.Define(stage, path + '/contact_material')
        contact = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
        contact.CreateStaticFrictionAttr(.65)
        contact.CreateDynamicFrictionAttr(.5)
        contact.CreateRestitutionAttr(0.)
        UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(physics_material, materialPurpose='physics')
        if name.startswith('ceramic'):
            scale = CERAMIC_TUMBLER_LINEAR_SCALE
            profile = [(radius * scale, z * scale) for radius, z in
                       [(.04, -.055), (.04, .055), (.034, .055),
                        (.034, -.047), (0., -.047), (0., -.055)]]
            triangles = _lathe(stage, path+'/visual', profile, ceramic)
            _box(stage, path+'/base_collision', tuple(value * scale for value in (.065, .065, .008)),
                 (0., 0., -.051 * scale), collision=True)
            for i in range(12):
                angle=2*math.pi*i/12
                _box(stage, path+f'/wall_collision_{i}',
                    tuple(value * scale for value in (.006, .021, .102)),
                    (.037*scale*math.cos(angle), .037*scale*math.sin(angle), .004*scale),
                    collision=True, yaw=math.degrees(angle))
            shapes = 13
        else:
            triangles = _lathe(stage,path+'/visual',[(0.,-.12),(.03,-.12),(.034,-.11),(.034,.05),(.017,.09),(.017,.115),(0.,.115)],green)
            triangles += _lathe(stage,path+'/cap',[(0.,.11),(.019,.11),(.019,.12),(0.,.12)],dark)
            for name_suffix,radius,height,z in [('body',.033,.16,-.035),('neck',.018,.065,.0825)]:
                cylinder=UsdGeom.Cylinder.Define(stage,path+'/'+name_suffix+'_collision')
                cylinder.CreateRadiusAttr(radius);cylinder.CreateHeightAttr(height)
                cylinder.AddTranslateOp().Set((0.,0.,z))
                cylinder.CreatePurposeAttr('guide')
                UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
            _box(stage,path+'/base_collision',(.06,.06,.01),(0.,0.,-.115),collision=True)
            shapes=3
        report.append(dict(name=name,prim_path=path,interaction='dynamic_rigid_body',mass_kg=mass,
            position_m=position,size_m=size,visual_triangles=triangles,collision_primitives=shapes,collision_mesh_triangles=0,
            grasp_status='geometry candidate; no robot grasp success claim'))
    tray=root+'/decor/wood_tray_001'
    tray_position=accessory_positions_m.get('wood_tray_001', (5.,2.4,.768))
    tray_xform=UsdGeom.Xform.Define(stage,tray)
    tray_xform.AddTranslateOp().Set(Gf.Vec3d(*tray_position))
    tray_xform.AddRotateZOp().Set(accessory_yaw_deg.get('wood_tray_001', 0.0))
    _box(stage,tray+'/base',(.42,.28,.014),(0.,0.,0.),wood)
    for i,(size,pos) in enumerate([((.42,.012,.035),(0.,-.134,.018)),((.42,.012,.035),(0.,.134,.018)),
                                 ((.012,.28,.035),(-.204,0.,.018)),((.012,.28,.035),(.204,0.,.018))]):
        _box(stage,tray+f'/rim_{i}',size,pos,wood)
    bowl=root+'/decor/ceramic_bowl_001'
    bowl_position=accessory_positions_m.get('ceramic_bowl_001', (5.,2.4,.785))
    bowl_xform=UsdGeom.Xform.Define(stage,bowl)
    bowl_xform.AddTranslateOp().Set(Gf.Vec3d(*bowl_position))
    bowl_xform.AddRotateZOp().Set(accessory_yaw_deg.get('ceramic_bowl_001', 0.0))
    _lathe(stage,bowl+'/visual',[(.045,0.),(.09,.075),(.084,.077),(.039,.008),(0.,.008),(0.,0.)],ceramic)
    book=root+'/decor/book_001'
    if 'study' in active_zones:
        source = Path(__file__).resolve().parents[3] / 'assets/objects/objaverse/book_001/book_001.usda'
        if not source.is_file():
            raise FileNotFoundError(f'Home book visual is missing: {source}')
        layer_file = stage.GetRootLayer().realPath
        reference = os.path.relpath(source, Path(layer_file).parent) if layer_file else str(source)
        book_prim = UsdGeom.Xform.Define(stage,book)
        book_prim.GetPrim().GetReferences().AddReference(reference)
        book_prim.AddTranslateOp().Set(Gf.Vec3d(*accessory_positions_m.get('book_001', (5.,8.45,.763))))
        book_prim.AddRotateZOp().Set(accessory_yaw_deg.get('book_001', 0.0))
    for name in ('wood_tray_001','ceramic_bowl_001','book_001'):
        report.append(dict(name=name,prim_path=root+'/decor/'+name,interaction='visual_only',collision_primitives=0))
    for item in list(report):
        if item['interaction'] == 'visual_only':
            zone = 'study' if item['name'] == 'book_001' else 'living_dining'
            if zone not in active_zones:
                stage.RemovePrim(item['prim_path'])
                report.remove(item)
    return report
