"""Render the authored USD in Blender to check that the PBR texture paths resolve."""
from pathlib import Path
import bpy

ROOT = Path(__file__).resolve().parents[1]
blend = ROOT / 'assets' / 'EKRAR_Official_PBR.blend'
usd = ROOT / 'assets' / 'EKRAR_Official_PBR_Newton.usdc'
bpy.ops.wm.open_mainfile(filepath=str(blend))
for obj in list(bpy.data.objects):
    if obj.name.startswith('EKRAR |'):
        bpy.data.objects.remove(obj, do_unlink=True)
bpy.ops.wm.usd_import(filepath=str(usd), import_materials=True)
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH'
          and not o.name.startswith('Preview floor')]
print('IMPORTED_USD_MESHES=' + repr([(o.name, len(o.data.vertices),
                                      [m.name for m in o.data.materials]) for o in meshes]))
bpy.context.scene.render.filepath = str(ROOT / 'validation' / 'EKRAR_Official_USD_preview.png')
bpy.ops.render.render(write_still=True)
