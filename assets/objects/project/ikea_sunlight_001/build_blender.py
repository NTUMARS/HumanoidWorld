"""Author low-poly metric IKEA-inspired assets, bitmap textures and previews.

Run from the repository root with Blender 4.5 in background mode. Product photos
are reference only; no IKEA mesh or image is embedded in the generated files.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

GROUP = Path(__file__).resolve().parent
ROOT = GROUP.parents[3]
SPECS = json.loads((GROUP / 'specs.json').read_text())['products']
MATERIALS = {}
sys.path.insert(0, str(GROUP))
from refine_blender import finish_default, refine_asset


def reset():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)


def material(name, rgb, rough=.75, texture=None):
    key = (name, str(texture))
    if key in MATERIALS:
        return MATERIALS[key]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value = (*rgb, 1)
    p.inputs['Roughness'].default_value = rough
    if texture:
        image = bpy.data.images.load(str(texture), check_existing=True)
        t = m.node_tree.nodes.new('ShaderNodeTexImage')
        t.image = image
        m.node_tree.links.new(t.outputs['Color'], p.inputs['Base Color'])
    MATERIALS[key] = m
    return m


def tex(path, rgb, kind):
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == 'wood_canvas' and path.exists():
        # This file is a public-domain Monet reproduction, documented in README.
        return
    side = 1024
    image = bpy.data.images.new(path.stem, width=side, height=side)
    yy, xx = np.mgrid[:side, :side]
    rng = np.random.default_rng(sum(map(ord, path.stem)))
    noise = rng.normal(0, .012, (side, side))
    if kind == 'wood':
        noise += .028 * np.sin(xx * .064 + .8 * np.sin(yy * .014))
        noise += .014 * np.sin(xx * .17 + .4 * np.sin(yy * .039))
    elif kind == 'jute':
        noise += .060 * ((xx // 6) % 2) + .050 * ((yy // 6) % 2)
    elif kind in ('fabric', 'polyester', 'paper_twine', 'bunny_fur', 'dog_fur'):
        noise += .020 * ((xx // 4) % 2) + .020 * ((yy // 4) % 2)
    color = np.clip(np.array(rgb)[None, None, :] + noise[:, :, None], 0, 1)
    if kind == 'six_panel_ball':
        angle=xx/side*2*math.pi
        sector=(((angle+math.pi)%(2*math.pi))/(math.pi/3)).astype(int)
        palette=np.array([(.77,.065,.085),(.21,.59,.75),(.045,.43,.16),
                          (.77,.065,.085),(.21,.59,.75),(.045,.43,.16)])
        color=np.clip(palette[sector]+noise[:,:,None],0,1)
        for cx in (.38,.46,.87,.95):
            for cy in (.27,.50,.73):
                dx=np.minimum(abs(xx/side-cx),1-abs(xx/side-cx))
                spot=((dx/.025)**2+((yy/side-cy)/.038)**2)<1
                color[spot]=(.91,.91,.83)
    if kind == 'floral':
        # Small cream botanical print, painted into the Blender image rather
        # than supplied as extra high-poly flower geometry.
        for cy in range(90,side,220):
            for cx in range(75+(cy//220%2)*90,side,220):
                for a in np.linspace(0,2*math.pi,8,endpoint=False):
                    px=cx+52*math.cos(a); py=cy+52*math.sin(a)
                    u=(xx-px)*math.cos(a)+(yy-py)*math.sin(a)
                    v=-(xx-px)*math.sin(a)+(yy-py)*math.cos(a)
                    petal=(u/36)**2+(v/18)**2<1
                    color[petal]=(.89,.83,.69)
                disk=(xx-cx)**2+(yy-cy)**2<18**2
                color[disk]=(.65,.46,.18)
    image.pixels.foreach_set(np.concatenate((color, np.ones((side,side,1))), axis=2).astype('f').ravel())
    image.filepath_raw = str(path)
    image.file_format = 'PNG'
    image.save()


def box(name, loc, size, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.object
    o.name = name
    o.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    return o


def cyl(name, loc, radius, depth, mat, vertices=8, rotation=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=loc)
    o = bpy.context.object
    o.name = name
    if rotation:
        o.rotation_euler = rotation
    o.data.materials.append(mat)
    return o


def ball(name, loc, radii, mat, segments=10, rings=6):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings, location=loc)
    o = bpy.context.object
    o.name = name
    o.scale = radii
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    for f in o.data.polygons:
        f.use_smooth = True
    return o


def face_mesh(name, verts, faces, mat):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    mesh.materials.append(mat)
    uv = mesh.uv_layers.new()
    vv = np.asarray(verts)
    lo, extent = vv.min(axis=0), np.maximum(np.ptp(vv, axis=0), .001)
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            p = vv[mesh.loops[li].vertex_index]
            uv.data[li].uv = ((p[0]-lo[0])/extent[0], (p[2]-lo[2])/extent[2])
    return ob


def pot(name, radius, height, mat):
    n = 12
    zs = [0, height*.93, height, height*.91]
    rs = [radius*.69, radius, radius, radius*.83]
    verts = [(r*math.cos(2*math.pi*i/n), r*math.sin(2*math.pi*i/n), z)
             for r,z in zip(rs,zs) for i in range(n)]
    faces = []
    for j in range(3):
        for i in range(n):
            a=j*n+i; b=j*n+(i+1)%n
            faces.extend(((a,b,b+n),(a,b+n,a+n)))
    verts.append((0,0,0))
    faces.extend((len(verts)-1,(i+1)%n,i) for i in range(n))
    return face_mesh(name, verts, faces, mat)


def leaf(name, base, tip, width, mat):
    b=np.array(base); t=np.array(tip); mid=(b+t)/2
    side=np.cross(t-b, [0,0,1])
    if np.linalg.norm(side)<1e-6: side=np.array([1.,0,0])
    side=side/np.linalg.norm(side)*width/2
    return face_mesh(name, [tuple(b),tuple(mid+side),tuple(t),tuple(mid-side)],
                     [(0,1,2),(0,2,3),(2,1,0),(3,2,0)], mat)


def bars(name, x, y, z0, z1, radius, mat):
    for sx in (-1,1):
        for sy in (-1,1):
            cyl(name, (sx*x/2, sy*y/2, (z0+z1)/2), radius, z1-z0, mat, 6)


def build(p, m):
    w,d,h=p['nominal_outer_size_m']; r=p['order_row']
    white=material('warm_white',(.85,.84,.79)); dark=material('dark_detail',(.12,.12,.12))
    steel=material('powder_coated_steel',(.77,.77,.72),.38)
    green=material('leaf_green',(.08,.25,.07)); beige=material('warm_beige',(.64,.52,.35))
    if r==4:
        box('table_top',(0,0,h-.018),(w,d,.036),m)
        box('rear_riser',(0,d*.3,h+.06),(w*.67,d*.15,.018),m)
        for x in (-w*.41,w*.41):
            box('telescopic_leg',(x,0,(h-.04)/2),(.055,.07,h-.04),steel)
            box('foot',(x,0,.016),(.10,d*.7,.032),steel)
    elif r==5:
        t=.038
        for i in range(5):
            box('horizontal_panel',(0,0,t/2+i*(h-t)/4),(w,d,t),m)
            box('vertical_panel',(-w/2+t/2+i*(w-t)/4,0,h/2),(t,d,h),m)
    elif r in (6,7):
        t=.012
        body_depth=d-.03
        for x in (-w/2+t/2,w/2-t/2): box('side',(x,0,h/2),(t,body_depth,h),m)
        for z in (t/2,h-t/2): box('shelf',(0,0,z),(w,body_depth,t),m)
        if r==6:
            for z in (h*.25,h*.75):
                box('drawer_front',(0,-body_depth/2-.003,z),(w*.94,.012,h*.46),m)
                ball('knob',(0,-body_depth/2-.010,z),(.012,.012,.012),white,8,5)
        else:
            box('door',(0,-body_depth/2-.005,h/2),(w*.96,.012,h*.94),m)
            ball('knob',(w*.32,-body_depth/2-.010,h/2),(.012,.012,.012),white,8,5)
    elif r==8:
        cyl('spindle',(0,0,.32),.025,.54,steel)
        for i in range(5):
            a=2*math.pi*i/5
            foot=box('star_base',(math.cos(a)*.19,math.sin(a)*.19,.015),(.32,.025,.025),steel)
            foot.rotation_euler[2]=a
        box('woven_seat',(0,0,.53),(w*.72,d*.70,.06),m)
        box('woven_back',(0,d*.26,.80),(w*.72,.05,.46),m)
        for x in (-w*.37,w*.37): box('armrest',(x,-.02,.68),(.028,d*.65,.028),beige)
    elif r==9:
        bars('leg',w*.65,d*.65,0,.20,.022,dark)
        box('seat',(0,-.15,.37),(w*.72,d*.80,.18),m)
        box('back',(0,d*.35,.69),(w*.65,.20,.55),m)
        for x in (-w/2+.075,w/2-.075):
            box('wing',(x,d*.27,.85),(.13,.22,.32),m)
            box('arm',(x,-.10,.53),(.15,d*.65,.20),m)
    elif r==10:
        bars('upright',w*.79,d*.75,.05,h-.05,.011,steel)
        for z in (.16,.35,.54):
            box('tray_floor',(0,0,z),(w,d,.012),m)
            for x in (-w/2+.006,w/2-.006): box('tray_lip',(x,0,z+.038),(.012,d,.07),m)
            for y in (-d/2+.006,d/2-.006): box('tray_lip',(0,y,z+.038),(w,.012,.07),m)
        for x in (-w*.39,w*.39):
            for y in (-d*.37,d*.37): ball('castor',(x,y,.03),(.024,.024,.025),dark,6,4)
    elif r==11:
        for i in range(3):
            a=2*math.pi*i/3
            rod=cyl('tripod',(math.cos(a)*.13,math.sin(a)*.13,h*.5),.012,h*.99,m,6)
            rod.rotation_euler=(.16*math.sin(a),-.16*math.cos(a),0)
        for i in range(4):
            a=2*math.pi*i/4
            hook=box('coat_hook',(math.cos(a)*.1,math.sin(a)*.1,h*.86),(.02,.20,.02),m)
            hook.rotation_euler[2]=a
        ball('top_cap',(0,0,h-.01),(.012,.012,.01),m,6,4)
        for i in range(3):
            a=2*math.pi*i/3
            ball('floor_foot',(.13*math.cos(a),.13*math.sin(a),.01),(.01,.01,.01),m,6,4)
    elif r==12:
        bars('stand',w*.86,d*.86,.01,h*.90,.006,beige)
        box('fabric_bag',(0,0,h*.49),(w,d,h*.77),m)
        box('divider',(0,0,h*.48),(.006,d*.87,h*.75),beige)
        box('carry_handle',(0,0,h-.012),(.022,d*.25,.024),beige)
    elif r==13:
        box('woven_rug',(0,0,h/2),(w,d,h),m)
    elif r in (14,15):
        box('cushion',(0,0,h/2),(w,d,h),m)
    elif r==16:
        cyl('travertine_base',(0,0,.025),.12,.05,beige,16)
        cyl('brass_stem',(0,0,h*.49),.009,h*.93,steel,8)
        cyl('textile_shade',(0,0,h-.12),.21,.22,m,16)
    elif r==17:
        cyl('beige_base',(0,0,.08),.082,.16,beige,16)
        ball('opal_glass_shade',(0,0,.19),(.14,.14,.09),m,16,8)
    elif r==18:
        cyl('e27_thread',(0,0,.017),.013,.034,steel,12)
        cyl('plastic_neck',(0,0,.052),.023,.04,white,12)
        ball('frosted_dome',(0,0,.084),(.03,.03,.028),m,12,7)
    elif r==19:
        box('walnut_effect_frame',(0,0,h/2),(w,d,h),beige)
        # Explicit full-frame UVs preserve the public-domain artwork rather
        # than using the cube's six atlas islands.
        margin=.03; front=-d/2-.0005
        face_mesh('printed_canvas',
                  [(-w/2+margin,front,margin),(w/2-margin,front,margin),
                   (w/2-margin,front,h-margin),(-w/2+margin,front,h-margin)],
                  [(0,1,2),(0,2,3)],m)
    elif r==20:
        t=.004
        box('base',(0,0,t/2),(w,d,t),m)
        for x in (-w/2+t/2,w/2-t/2): box('wall',(x,0,h*.47),(t,d,h*.92),m)
        for y in (-d/2+t/2,d/2-t/2): box('wall',(0,y,h*.47),(w,t,h*.92),m)
        box('lift_off_lid',(0,0,h-.007),(w,d,.014),m)
        box('label_pull',(0,-d/2+.005,h*.65),(w*.30,.01,.022),dark)
    elif r==21:
        ball('soft_saucer',(0,0,.065),(.195,.195,.063),m,14,7)
        cyl('red_rim',(0,0,.051),.20,.006,material('red_fabric_rim',(.68,.08,.12)),16)
        ball('soft_cabin',(0,0,.108),(.09,.09,.052),white,12,7)
        cyl('yellow_zip_ring',(0,0,.105),.115,.008,beige,12)
        ball('blue_window',(0,-.091,.12),(.030,.012,.030),material('blue_window',(.02,.19,.43)),6,4)
    elif r==22:
        sphere=ball('soft_ball',(0,0,.055),(.055,.055,.055),m,14,9)
        sphere.data.materials.append(material('blue_fabric_panel',(.31,.66,.80)))
        sphere.data.materials.append(material('green_fabric_panel',(.09,.52,.22)))
        for face in sphere.data.polygons:
            angle=math.atan2(face.center.y,face.center.x)%(2*math.pi)
            face.material_index=int(angle/(2*math.pi/3))
        for a,c in enumerate((material('red_panel',(.78,.08,.12)),material('blue_panel',(.35,.67,.82)),green)):
            theta=2*math.pi*a/3
            ball('colored_patch',(.05*math.cos(theta),.05*math.sin(theta),.055),(.006,.019,.022),c,8,5)
    elif r==23:
        ball('soft_torso',(0,0,.082),(.040,.037,.075),m,10,6)
        ball('head',(0,-.006,.153),(.037,.035,.035),m,8,5)
        for x in (-.025,.025):
            ball('ear',(x,-.004,.177),(.012,.010,.033),m,6,4)
            ball('foot',(x,-.02,.028),(.017,.02,.023),m,6,4)
        ball('face',(0,-.036,.152),(.008,.004,.005),dark,6,4)
    elif r==24:
        ball('soft_torso',(0,0,.105),(.104,.160,.085),m,10,6)
        ball('head',(0,-.12,.155),(.076,.065,.068),m,8,5)
        for x in (-.085,.085):
            ball('front_paw',(x,-.10,.045),(.029,.052,.042),m,6,4)
            ball('ear',(x*.7,-.13,.17),(.029,.022,.06),beige,6,4)
        ball('nose',(0,-.18,.13),(.022,.016,.016),dark,6,4)
        ball('tail',(0,.15,.12),(.018,.045,.02),m,6,4)
    elif r==25:
        box('apron_panel',(0,0,.004),(w,d,.008),m)
        box('neck_loop',(0,d*.43,.006),(.025,.12,.008),m)
        box('pocket',(0,-d*.10,.01),(w*.36,d*.16,.006),m)
    elif r==26:
        box('robe_torso',(0,0,h*.45),(w*.60,d,h*.90),m)
        for x in (-w*.39,w*.39): box('sleeve',(x,0,h*.65),(w*.22,d,h*.32),m)
        box('collar',(0,-d*.52,h*.90),(w*.37,.02,h*.20),m)
        box('belt',(0,-d*.6,h*.49),(w*.64,.015,.04),m)
    elif r in (27,29,31):
        pot('nursery_pot',.045 if r==27 else (.075 if r==29 else .095),.075 if r==27 else (.13 if r==29 else .16),dark)
        if r==29:
            for i in range(11):
                a=2*math.pi*i/11
                tip=(.07*math.cos(a),.07*math.sin(a),h*(.80+.20*(i%3)/2))
                leaf('snake_plant_leaf',(0,0,.10),tip,.026,m)
        elif r==27:
            for i in range(15):
                a=2*math.pi*i/15
                leaf('rosemary_sprig',(0,0,.08),(.095*math.cos(a),.095*math.sin(a),h*(.78+.22*(i%3)/2)),.009,m)
        else:
            for i in range(11):
                a=2*math.pi*i/11
                cyl('stem',(.03*math.cos(a),.03*math.sin(a),h*.39),.004,h*.52,green,6)
                leaf('monstera_leaf',(.03*math.cos(a),.03*math.sin(a),h*.55),
                     (.345*math.cos(a),.345*math.sin(a),h*(.75+.25*(i%3)/2)),.11,m)
    elif r in (28,30,32): pot('white_ceramic_pot',w/2,h,m)


def triangle_count():
    return sum(sum(len(poly.vertices)-2 for poly in o.data.polygons)
               for o in bpy.context.scene.objects if o.type=='MESH')


def camera_and_lights(p):
    w,d,h=p['nominal_outer_size_m']; span=max(w,d,h)
    target=Vector((0,0,h*.50))
    bpy.ops.object.camera_add(location=(span*1.6,-span*2.2,h*.55+span*1.3))
    camera=bpy.context.object
    direction=target-camera.location
    camera.rotation_euler=direction.to_track_quat('-Z','Y').to_euler()
    camera.data.type='ORTHO'; camera.data.ortho_scale=span*1.65
    bpy.context.scene.camera=camera
    for loc,power,size in [((span,-span,span*3),450,span*2),((-span,-span,span*2),200,span)]:
        bpy.ops.object.light_add(type='AREA', location=loc)
        lamp=bpy.context.object; lamp.data.energy=power*min(1.,span*span); lamp.data.shape='DISK'; lamp.data.size=size
        lamp.rotation_euler=(target-lamp.location).to_track_quat('-Z','Y').to_euler()


def main():
    from sys import argv
    only=None; from_row=4; to_row=32
    if '--' in argv:
        args=argv[argv.index('--')+1:]
        if args:
            if args[0]=='--from-row':
                from_row=int(args[1])
                if len(args)>=4 and args[2]=='--to-row': to_row=int(args[3])
            else: only=args[0]
    bpy.context.scene.render.engine='BLENDER_EEVEE_NEXT'
    bpy.context.scene.render.resolution_x=512
    bpy.context.scene.render.resolution_y=512
    bpy.context.scene.render.resolution_percentage=100
    bpy.context.scene.render.film_transparent=True
    bpy.context.scene.world.color=(.8,.8,.8)
    bpy.context.scene.view_settings.view_transform='AgX'
    bpy.context.scene.view_settings.look='AgX - Medium High Contrast'
    for p in SPECS:
        if not from_row<=p['order_row']<=to_row or (only and p['slug']!=only): continue
        reset()
        folder=GROUP.parent/p['slug']; folder.mkdir(parents=True,exist_ok=True)
        import os
        if (folder/'mesh_stats.json').exists() and not only and not os.getenv('IKEA_REBUILD'):
            continue
        color={4:(.67,.54,.39),5:(.70,.59,.46),6:(.70,.59,.46),7:(.70,.59,.46),
               8:(.70,.59,.43),9:(.75,.70,.61),10:(.88,.88,.85),11:(.91,.91,.87),
               12:(.71,.65,.52),13:(.55,.40,.25),14:(.53,.29,.07),15:(.87,.86,.82),
               16:(.91,.91,.83),17:(.84,.86,.86),18:(.87,.87,.85),19:(.50,.52,.39),
               20:(.84,.84,.81),21:(.52,.54,.59),22:(.72,.18,.22),23:(.65,.61,.55),
               24:(.73,.58,.36),25:(.16,.17,.19),26:(.47,.47,.48),27:(.16,.20,.15),
               28:(.91,.90,.86),29:(.17,.24,.10),30:(.91,.90,.86),31:(.13,.19,.10),
               32:(.91,.90,.86)}[p['order_row']]
        texture=folder/'textures'/'base_color.png'
        kind=({14:'floral',22:'six_panel_ball',23:'bunny_fur',24:'dog_fur'}
              .get(p['order_row'],p['contact_material_class']))
        tex(texture,color,kind)
        primary=material(p['slug']+'_textured',color,.77,texture)
        if not refine_asset(p,primary,folder,box,cyl,ball,face_mesh,pot,leaf,material):
            build(p,primary)
            finish_default(p)
        tris=triangle_count()
        if tris>500:
            print([(o.name,sum(len(f.vertices)-2 for f in o.data.polygons))
                   for o in bpy.context.scene.objects if o.type=='MESH'],flush=True)
            raise RuntimeError(f"{p['slug']}: {tris} triangles exceeds 500")
        bpy.ops.object.select_all(action='DESELECT')
        objects=[o for o in bpy.context.scene.objects if o.type=='MESH']
        for o in objects: o.select_set(True)
        bpy.context.view_layer.objects.active=objects[0]
        bpy.ops.export_scene.gltf(filepath=str(folder/(p['slug']+'.glb')),
                                  export_format='GLB',use_selection=True)
        bpy.ops.wm.usd_export(filepath=str(folder/(p['slug']+'.usdc')),
                              selected_objects_only=True,export_materials=True)
        bpy.ops.object.select_all(action='DESELECT')
        camera_and_lights(p)
        bpy.context.scene.render.filepath=str(folder/'preview.png')
        bpy.ops.render.render(write_still=True)
        (folder/'mesh_stats.json').write_text(json.dumps({'triangles':tris,'mesh_objects':len(objects)},indent=2)+'\n')
        print('BUILT',p['slug'],tris,flush=True)
    reset()
    # The editable multi-asset gallery is assembled separately by
    # compose_blend.py; single-SKU rebuilds must not overwrite it.


if __name__=='__main__': main()
