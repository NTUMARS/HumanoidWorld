"""Assemble all authored GLBs into one Blender inspection workfile."""
import json
from pathlib import Path

import bpy

GROUP=Path(__file__).resolve().parent
PRODUCTS=json.loads((GROUP/'specs.json').read_text())['products']
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
for n,p in enumerate(PRODUCTS):
    coll=bpy.data.collections.new(p['slug'])
    bpy.context.scene.collection.children.link(coll)
    glb=GROUP.parent/p['slug']/(p['slug']+'.glb')
    bpy.ops.import_scene.gltf(filepath=str(glb))
    origin=((n%5)*2.5,(n//5)*2.5,0)
    for obj in list(bpy.context.selected_objects):
        if obj.name not in coll.objects:
            for old in list(obj.users_collection): old.objects.unlink(obj)
            coll.objects.link(obj)
        obj.location.x+=origin[0]
        obj.location.y+=origin[1]
    print('COMPOSED',p['slug'])
bpy.ops.wm.save_as_mainfile(filepath=str(GROUP/'ikea_sunlight_001.blend'))
