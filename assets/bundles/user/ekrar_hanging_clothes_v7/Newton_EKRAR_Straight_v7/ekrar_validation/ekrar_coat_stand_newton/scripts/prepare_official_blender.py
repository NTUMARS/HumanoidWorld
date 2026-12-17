"""Make an editable, lit Blender master from IKEA's EKRAR product GLB."""
from pathlib import Path
import json
import math
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'source' / 'official' / 'EKRAR_IKEA_IQP1.glb'
ASSET = ROOT / 'assets' / 'EKRAR_Official_PBR.blend'
PREVIEW = ROOT / 'validation' / 'EKRAR_Official_PBR_preview.png'

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
bpy.ops.import_scene.gltf(filepath=str(SOURCE))
product = [o for o in bpy.context.scene.objects if o.type == 'MESH']
assert len(product) == 1, [(o.name, o.type) for o in bpy.context.scene.objects]
mesh = product[0]
mesh.name = 'EKRAR | IKEA official 3D visual'
mesh.rotation_mode = 'XYZ'
mesh.rotation_euler.z = math.pi
bpy.context.view_layer.update()
pts = [mesh.matrix_world @ Vector(corner) for corner in mesh.bound_box]
lo = Vector(tuple(min(p[i] for p in pts) for i in range(3)))
hi = Vector(tuple(max(p[i] for p in pts) for i in range(3)))
scale = 1.69 / (hi.z - lo.z)
mesh.scale *= scale
bpy.context.view_layer.update()
pts = [mesh.matrix_world @ Vector(corner) for corner in mesh.bound_box]
lo = Vector(tuple(min(p[i] for p in pts) for i in range(3)))
hi = Vector(tuple(max(p[i] for p in pts) for i in range(3)))
mesh.location.z -= lo.z
bpy.context.view_layer.update()
ground = np.array([tuple((mesh.matrix_world @ v.co)[:2])
                   for v in mesh.data.vertices if (mesh.matrix_world @ v.co).z < .03])
centers = np.array([ground[np.argmin(ground[:,0])], ground[np.argmax(ground[:,0])],
                    ground[np.argmax(ground[:,1])]])
for _ in range(30):
    labels = np.argmin(np.linalg.norm(ground[:,None,:]-centers[None,:,:],axis=2),axis=1)
    centers = np.array([ground[labels == i].mean(axis=0) for i in range(3)])
mesh.location.x -= centers[:,0].mean()
mesh.location.y -= centers[:,1].mean()
bpy.context.view_layer.update()

for mat in mesh.data.materials:
    for node in mat.node_tree.nodes if mat.use_nodes else []:
        if node.type == 'TEX_IMAGE' and node.image:
            node.image.pack()

bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -0.001))
floor = bpy.context.object
floor.name = 'Preview floor | not part of product'
floor_mat = bpy.data.materials.new('Preview neutral grey')
floor_mat.diffuse_color = (.27, .28, .29, 1)
floor_mat.use_nodes = True
floor_mat.node_tree.nodes.clear()
bsdf = floor_mat.node_tree.nodes.new('ShaderNodeBsdfPrincipled')
bsdf.inputs['Base Color'].default_value = (.27, .28, .29, 1)
bsdf.inputs['Roughness'].default_value = .82
out = floor_mat.node_tree.nodes.new('ShaderNodeOutputMaterial')
floor_mat.node_tree.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
floor.data.materials.append(floor_mat)

world = bpy.data.worlds.new('Neutral ambient')
world.use_nodes = True
world.node_tree.nodes.clear()
background = world.node_tree.nodes.new('ShaderNodeBackground')
background.inputs['Color'].default_value = (.42, .44, .46, 1)
background.inputs['Strength'].default_value = .35
world_out = world.node_tree.nodes.new('ShaderNodeOutputWorld')
world.node_tree.links.new(background.outputs['Background'], world_out.inputs['Surface'])
bpy.context.scene.world = world

def aim(obj, point):
    obj.rotation_euler = (Vector(point) - obj.location).to_track_quat('-Z', 'Y').to_euler()

for name, loc, power, sx, sy in [
    ('Left softbox', (-1.3, -1.4, 2.5), 540, 1.5, 1.1),
    ('Right softbox', (1.1, 0.7, 2.2), 410, 1.2, 0.8),
    ('Front fill', (0.3, -2.0, 1.5), 150, 1.2, 0.9),
]:
    bpy.ops.object.light_add(type='AREA', location=loc)
    lamp = bpy.context.object
    lamp.name = name
    lamp.data.energy = power
    lamp.data.shape = 'RECTANGLE'
    lamp.data.size = sx
    lamp.data.size_y = sy
    aim(lamp, (0, 0, .85))

bpy.ops.object.camera_add(location=(1.6, -2.3, 1.55))
camera = bpy.context.object
camera.name = 'Product camera'
camera.data.type = 'ORTHO'
camera.data.ortho_scale = 2.12
aim(camera, (0, 0, .84))
bpy.context.scene.camera = camera

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 32
scene.cycles.use_denoising = True
scene.render.resolution_x = 1100
scene.render.resolution_y = 1300
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = str(PREVIEW)
scene.view_settings.view_transform = 'AgX'
scene.view_settings.exposure = -0.5
bpy.ops.wm.save_as_mainfile(filepath=str(ASSET))
bpy.ops.render.render(write_still=True)
print('EKRAR_OFFICIAL_PREPARED=' + json.dumps({
    'source': str(SOURCE), 'blend': str(ASSET), 'preview': str(PREVIEW),
    'scale': scale, 'materials': [m.name for m in mesh.data.materials],
    'bounds': [[min((mesh.matrix_world @ Vector(c))[i] for c in mesh.bound_box),
                max((mesh.matrix_world @ Vector(c))[i] for c in mesh.bound_box)] for i in range(3)],
}))
