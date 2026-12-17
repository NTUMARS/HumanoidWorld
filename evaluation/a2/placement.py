"""Inspect A2 placements against the pinned Kosmo scene, including visual walls."""
from pathlib import Path
import argparse
import json
import numpy as np
from pxr import Sdf, Usd, UsdGeom


def physics_layer(source):
    layer = Sdf.Layer.CreateAnonymous('.usda')
    layer.TransferContent(Sdf.Layer.FindOrOpen(str(source)))
    world = layer.GetPrimAtPath('/World')
    del world.nameChildren['Background']
    for obj in world.nameChildren['Objects'].nameChildren.values():
        if 'Visual' in obj.nameChildren:
            del obj.nameChildren['Visual']
    if layer.GetExternalReferences():
        raise ValueError('Unexpected dependencies in static collider layer')
    return layer


def floor_bounds(stage):
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default','proxy','render','guide'], False, True)
    box = bounds.ComputeWorldBound(stage.GetPrimAtPath('/World/FloorCollider')).ComputeAlignedRange()
    return np.asarray([box.GetMin(), box.GetMax()])


def inspect_scene(source, output, xy=None):
    import cv2
    from scipy import ndimage as ndi
    stage = Usd.Stage.Open(physics_layer(source))
    bounds = floor_bounds(stage)
    origin = bounds[0,:2]
    height = bounds[1,2]
    step = .025
    shape = tuple(np.floor((bounds[1,:2]-origin)[::-1]/step).astype(int))
    xforms = UsdGeom.XformCache()

    def world(prim, attr):
        m = np.array(xforms.GetLocalToWorldTransform(prim))
        return np.asarray(prim.GetAttribute(attr).Get()) @ m[:3,:3] + m[3,:3]

    def grid(points):
        return np.floor((points[...,:2]-origin)/step).astype(np.int32)

    solid = np.zeros(shape, np.uint8)
    meshes = 0
    for q in stage.Traverse():
        if not q.IsA(UsdGeom.Mesh):
            continue
        points = world(q, 'points')
        if points[:,2].min() > height+1.95 or points[:,2].max() < height+.02:
            continue
        # Fill each object's projected convex hull, including gaps under chairs.
        cv2.fillConvexPoly(solid, cv2.convexHull(grid(points)), 1)
        meshes += 1

    layer = Sdf.Layer.CreateAnonymous('.usda')
    layer.TransferContent(Sdf.Layer.FindOrOpen(str(source)))
    bg = layer.GetPrimAtPath('/World/Background')
    del layer.GetPrimAtPath('/World').nameChildren['Objects']
    bg.nameChildren['Source'].referenceList.prependedItems = [Sdf.Reference(str(source.with_name('background.usdz')))]
    visual = Usd.Stage.Open(layer)
    floor = np.zeros(shape, np.int32)
    wall = np.zeros_like(floor)
    for q in visual.Traverse():
        if q.GetTypeName() != 'ParticleField3DGaussianSplat':
            continue
        xyz = world(q, 'positions')
        ix, iy = grid(xyz).T
        z = xyz[:,2]-height
        ok = ((ix>=0)&(iy>=0)&(ix<shape[1])&(iy<shape[0])
              &(np.asarray(q.GetAttribute('opacities').Get()) > .25))
        for image, mask in [(floor, abs(z)<.145), (wall, (z>.16)&(z<1.95))]:
            select = ok & mask
            np.add.at(image, (iy[select],ix[select]), 1)
    if not floor.any() or not wall.any() or not meshes:
        raise ValueError('Missing ground, background, or object geometry')
    blocked = ndi.uniform_filter(wall.astype(float), size=5)*25 >= 10
    obstacle = blocked | solid.astype(bool)
    obstacle[[0,-1],:] = True
    obstacle[:,[0,-1]] = True
    support = ndi.maximum_filter(floor, size=13)>0
    # Desk 1.20 x .75 m, robot and pose variation inside 1.20 x .775 m behind it.
    size = (61,49)
    distance = ndi.distance_transform_edt(~obstacle)*step
    margin = ndi.minimum_filter(distance, size, mode='constant')
    coverage = ndi.uniform_filter(support.astype(float), size, mode='constant')
    score = np.minimum(margin, .75) + 1.5*coverage
    if xy is None:
        y,x = np.unravel_index(np.argmax(score),shape)
        xy = origin + step*(np.array([x,y])+.5) - [0,.375]
    else:
        x,y = grid(np.array(xy)+[0,.375])
    image = np.full((*shape,3),232,np.uint8)
    image[support] = (255,253,246)
    image[blocked] = (89,74,55)
    image[solid>0] = (122,147,175)
    def pt(dx,dy):
        return tuple(grid(np.array(xy)+[dx,dy]))
    cv2.rectangle(image, pt(-.6,-.375),pt(.6,.375),(55,170,245),-1)
    cv2.rectangle(image, pt(-.6,-.375),pt(.6,1.125),(45,90,40),2)
    cv2.circle(image,pt(0,.665),10,(185,99,21),-1)
    cv2.arrowedLine(image,pt(0,.665),pt(0,.32),(255,255,255),2)
    cv2.rectangle(image,pt(.125-.135,.235-.095),pt(.125+.135,.235+.095),(134,75,115),-1)
    cv2.circle(image,pt(-.14,.305),2,(34,30,207),-1)
    info = dict(environment=source.parent.name, table_xy_m=np.round(xy,5).tolist(),
                z_offset_m=-height, object_meshes=meshes, grid_step_m=step,
                clearance_m=round(float(margin[y,x]),4), floor_coverage=round(float(coverage[y,x]),5))
    output.mkdir(exist_ok=True,parents=True)
    prefix = output/source.parent.name[:2]
    cv2.imwrite(str(prefix.with_suffix('.png')),image[::-1])
    prefix.with_suffix('.json').write_text(json.dumps(info, indent=2)+'\n')
    print(json.dumps(info),flush=True)
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,nargs='*')
    parser.add_argument('--locked-root',type=Path,help='Recompute all ten audited footprints')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--xy',type=float,nargs=2)
    args = parser.parse_args()
    if args.locked_root:
        if args.source or args.xy:
            parser.error('Use --locked-root on its own')
        lock = json.loads(Path(__file__).with_name('e_scenes.lock.json').read_text())
        for spec in lock['scenes'].values():
            source = args.locked_root.absolute()/'environments'/spec['environment']/'scene.usdc'
            found = inspect_scene(source, args.output, spec['table_xy_m'])
            if found != spec:
                raise ValueError(f'Footprint no longer agrees with the lock: {source}')
    elif not args.source:
        parser.error('Supply a scene.usdc or --locked-root')
    for source in args.source:
        inspect_scene(source.absolute(), args.output, args.xy)
