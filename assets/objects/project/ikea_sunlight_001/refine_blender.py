"""Second-pass metric meshes. Plush exports its exact visible surface for Newton."""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def rod(name, a, b, radius, mat, sides=8):
    a, b = Vector(a), Vector(b)
    d = b - a
    bpy.ops.mesh.primitive_cylinder_add(vertices=sides, radius=radius,
                                        depth=d.length, location=(a+b)/2)
    o = bpy.context.object
    o.name = name
    o.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
    o.data.materials.append(mat)
    for f in o.data.polygons: f.use_smooth = True
    return o


def lathe(name, profile, mat, sides=20, closed_bottom=True):
    verts = [(r*math.cos(2*math.pi*i/sides), r*math.sin(2*math.pi*i/sides), z)
             for r,z in profile for i in range(sides)]
    faces = []
    for j in range(len(profile)-1):
        for i in range(sides):
            a=j*sides+i; b=j*sides+(i+1)%sides
            faces.extend(((a,b,b+sides),(a,b+sides,a+sides)))
    if closed_bottom:
        verts.append((0,0,profile[0][1])); c=len(verts)-1
        faces.extend((c,(i+1)%sides,i) for i in range(sides))
    mesh=bpy.data.meshes.new(name); mesh.from_pydata(verts,[],faces); mesh.update()
    o=bpy.data.objects.new(name,mesh); bpy.context.scene.collection.objects.link(o)
    mesh.materials.append(mat)
    uv=mesh.uv_layers.new()
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            p=mesh.vertices[mesh.loops[li].vertex_index].co
            uv.data[li].uv=((math.atan2(p.y,p.x)/(2*math.pi))%1,p.z/max(profile[-1][1],.001))
        poly.use_smooth=True
    return o


def pillow(name,w,d,h,mat,segments=24):
    # Rounded sewn outline and lofted cloth faces, 20 rim vertices per layer.
    n=segments; verts=[]
    for zscale,scale in [(0,.87),(.22,1),(.78,1),(1,.87)]:
        for i in range(n):
            a=2*math.pi*i/n
            co=math.cos(a); si=math.sin(a)
            q=1/(abs(co)**4+abs(si)**4)**.25
            verts.append((w*.5*scale*co*q,d*.5*scale*si*q,
                          h*zscale+.003*math.sin(3*a)))
    faces=[]
    for j in range(3):
        for i in range(n):
            a=j*n+i; b=j*n+(i+1)%n
            faces.extend(((a,b,b+n),(a,b+n,a+n)))
    verts += [(0,0,0),(0,0,h)]
    faces += [(len(verts)-2,(i+1)%n,i) for i in range(n)]
    faces += [(len(verts)-1,3*n+i,3*n+(i+1)%n) for i in range(n)]
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(verts,[],faces);mesh.update()
    o=bpy.data.objects.new(name,mesh);bpy.context.scene.collection.objects.link(o)
    mesh.materials.append(mat)
    uv=mesh.uv_layers.new()
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            p=mesh.vertices[mesh.loops[li].vertex_index].co
            uv.data[li].uv=(p.x/w+.5,p.y/d+.5)
        poly.use_smooth=True
    return o


def _face_bitmap(path,row,base):
    side=512
    yy,xx=np.mgrid[:side,:side]
    u=xx/side;v=yy/side
    paint=np.broadcast_to(np.asarray(base)[None,None,:],(side,side,3)).copy()
    if row==23:
        marks=[(.25,.53,.050,.060,(.026,.023,.020)),
               (.75,.53,.050,.060,(.026,.023,.020)),
               (.50,.33,.052,.038,(.19,.105,.108))]
    else:
        marks=[(.50,.25,.29,.20,(.86,.77,.63)),
               (.25,.55,.052,.060,(.024,.019,.016)),
               (.75,.55,.052,.060,(.024,.019,.016)),
               (.50,.22,.082,.050,(.025,.020,.019))]
    for cx,cy,rx,ry,color in marks:
        mask=((u-cx)/rx)**2+((v-cy)/ry)**2<1
        paint[mask]=color
    image=bpy.data.images.new(path.stem,width=side,height=side)
    image.pixels.foreach_set(np.concatenate((paint,np.ones((side,side,1))),axis=2).astype('f').ravel())
    image.filepath_raw=str(path);image.file_format='PNG';image.save()


def _plush_surface(p, m, folder, ball, cyl, material):
    row=p['order_row']; w,d,h=p['nominal_outer_size_m']
    beige=material('plush_cream',(.86,.82,.72),.95)
    dark=material('plush_eyes',(.045,.035,.025),.32)
    red=material('plush_red',(.77,.065,.085),.92)
    blue=material('plush_blue',(.06,.27,.56),.92)
    yellow=material('plush_yellow',(.80,.48,.045),.90)
    green=material('plush_green',(.045,.41,.13),.94)
    white=material('plush_white',(.88,.86,.79),.95)
    before=set(bpy.context.scene.objects)
    if row==21:
        ball('saucer', (0,0,.057),(.194,.194,.055),m,24,14)
        ball('cockpit',(0,0,.104),(.097,.097,.052),m,20,12)
    elif row==22:
        ball('six_panel_ball',(0,0,h*.5),(w*.5,d*.5,h*.5),m,24,16)
    elif row==23:
        ball('body',(0,0,.074),(.043,.039,.067),m,16,12)
        ball('head',(0,-.004,.146),(.043,.038,.040),m,16,12)
        for s in (-1,1):
            o=ball('ear',(s*.024,-.003,.181),(.012,.011,.036),m,10,8)
            o.rotation_euler[1]=s*.19
            ball('foot',(s*.027,-.017,.026),(.019,.024,.023),m,10,8)
            ball('arm',(s*.044,-.018,.092),(.014,.015,.032),m,10,8)
    else:
        ball('body',(0,.035,.115),(.110,.154,.090),m,20,14)
        ball('head',(0,-.105,.179),(.077,.077,.066),m,18,12)
        ball('muzzle',(0,-.167,.145),(.054,.043,.034),m,12,8)
        for s in (-1,1):
            ball('ear',(s*.063,-.110,.190),(.027,.026,.052),m,10,8)
            ball('paw_front',(s*.073,-.115,.055),(.033,.055,.046),m,12,8)
            ball('paw_back',(s*.078,.128,.049),(.036,.052,.041),m,12,8)
        rod('tail',(0,.15,.12),(0,.20,.17),.015,m,8)
    parts=[o for o in bpy.context.scene.objects if o not in before and o.type=='MESH']
    bpy.ops.object.select_all(action='DESELECT')
    for o in parts: o.select_set(True)
    bpy.context.view_layer.objects.active=parts[0]
    bpy.ops.object.join()
    ob=bpy.context.object
    ob.name='deformable_visible_surface'
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    ob.data.remesh_voxel_size={21:.0045,22:.0014,23:.0025,24:.004}[row]
    bpy.ops.object.voxel_remesh()
    dec=ob.modifiers.new('preserve silhouette under 500 triangles','DECIMATE')
    dec.ratio=min(1., {21:330,22:360,23:340,24:350}[row]/(2*len(ob.data.polygons)))
    bpy.ops.object.modifier_apply(modifier=dec.name)
    tri=ob.modifiers.new('triangulated simulation boundary','TRIANGULATE')
    bpy.ops.object.modifier_apply(modifier=tri.name)
    # The remeshed object is a single watertight body. Its surface triangles
    # are the actual Blender/USD/GLB visual triangles used by Newton.
    for slot in list(ob.data.materials):
        pass
    ob.data.materials.clear()
    palette=[m,beige,dark,red,blue,yellow,green,white]
    for mat in palette: ob.data.materials.append(mat)
    if row in (23,24):
        face_path=folder/'textures/head_detail.png'
        _face_bitmap(face_path,row,(.65,.61,.55) if row==23 else (.73,.58,.36))
        face_mat=material(p['slug']+'_face_texture',(.7,.6,.5),.93,face_path)
        ob.data.materials.append(face_mat)
    xyz=np.asarray([v.co[:] for v in ob.data.vertices],dtype=np.float32)
    face_ids=[]
    for poly in ob.data.polygons:
        c=poly.center; x,y,z=c
        r=math.hypot(x,y)
        idx=0
        if row==21:
            if r>.171 and z<.081: idx=3
            elif z>.114 and r<.088: idx=7
            elif .083<z<.092 and r<.118: idx=5
            elif y<-.07 and .11<z<.145 and abs(x)<.043: idx=4
        elif row==22:
            a=(math.atan2(y,x)+math.pi)%(2*math.pi)
            idx=[3,4,6,3,4,6][int(a/(math.pi/3))]
            if idx==6 and abs(z-h*.5)>.022 and abs(x)<.035: idx=7
        elif row==23:
            if y<-.028 and .055<z<.138 and abs(x)<.026: idx=7
            if y<-.034 and .135<z<.166 and .016<abs(x)<.035: idx=2
            if y<-.041 and .13<z<.153 and abs(x)<.012: idx=2
        elif row==24:
            if y<-.153 and .129<z<.154 and abs(x)<.024: idx=2
            elif y<-.166 and .164<z<.205 and .038<abs(x)<.062: idx=2
            elif y<-.05 and .12<z<.19 and abs(x)<.047: idx=1
        if row in (23,24): idx=0
        if row==23:
            face_region=y<-.012 and z>.120 and abs(x)<.047
        elif row==24:
            face_region=y<-.082 and z>.119 and abs(x)<.074
        else:
            face_region=False
        poly.material_index=8 if face_region else (0 if row==22 else idx)
        poly.use_smooth=True
        face_ids.append(idx)
    # Stable spherical UVs keep the Blender-authored textile bitmap on the
    # deforming single surface. The joint seams remain physical geometry.
    uv=ob.data.uv_layers.new(name='textile_uv')
    ob.data.uv_layers.active=uv
    uv.active_render=True
    c=xyz.mean(axis=0)
    for poly in ob.data.polygons:
        for li in poly.loop_indices:
            v=xyz[ob.data.loops[li].vertex_index]-c
            a=math.atan2(float(v[1]),float(v[0]))
            b=math.atan2(float(v[2]),max(1e-8,math.hypot(float(v[0]),float(v[1]))))
            if poly.material_index==8:
                if row==23: coord=(float(xyz[ob.data.loops[li].vertex_index][0])+.05)/.10, (float(xyz[ob.data.loops[li].vertex_index][2])-.11)/.09
                else: coord=(float(xyz[ob.data.loops[li].vertex_index][0])+.08)/.16, (float(xyz[ob.data.loops[li].vertex_index][2])-.11)/.14
                uv.data[li].uv=coord
            else:
                uv.data[li].uv=((a/(2*math.pi))%1,b/math.pi+.5)
    faces=np.asarray([list(f.vertices) for f in ob.data.polygons],dtype=np.int32)
    physics=folder/'physics';physics.mkdir(exist_ok=True)
    np.savez_compressed(physics/'visual_surface.npz',points_m=xyz,faces=faces,
                        material_ids=np.asarray(face_ids,dtype=np.int8))
    return ob


def finish_default(p):
    """Round the IKEA panels' manufactured edges without changing dimensions."""
    row=p['order_row']
    if row not in (4,6,7,13): return
    for o in list(bpy.context.scene.objects):
        if o.type!='MESH' or len(o.data.polygons)!=6: continue
        minimum=min(float(x) for x in o.dimensions)
        if minimum<.004: continue
        width=min(.004,max(.0005,minimum*.10))
        bevel=o.modifiers.new('manufactured edge radius','BEVEL')
        bevel.width=width;bevel.segments=1
        bevel.limit_method='NONE'
        bpy.context.view_layer.objects.active=o
        bpy.ops.object.modifier_apply(modifier=bevel.name)
        for face in o.data.polygons: face.use_smooth=True


def refine_asset(p,m,folder,box,cyl,ball,face_mesh,pot,leaf,material):
    row=p['order_row'];w,d,h=p['nominal_outer_size_m']
    steel=material('light_steel',(.77,.76,.70),.33)
    dark=material('charcoal',(.055,.058,.060),.55)
    cream=material('cream',(.83,.77,.65),.87)
    if row in (21,22,23,24):
        _plush_surface(p,m,folder,ball,cyl,material)
    elif row==8:
        # Curved woven seat and back supported by the real star swivel base.
        for i in range(5):
            a=2*math.pi*i/5
            rod('five_star_leg',(0,0,.09),(.30*math.cos(a),.30*math.sin(a),.025),.012,steel,6)
            cyl('caster_wheel',(.30*math.cos(a),.30*math.sin(a),.025),
                .023,.012,dark,6,rotation=(math.pi/2,0,0))
        cyl('gas_lift',(0,0,.29),.022,.45,steel,10)
        pillow('woven_seat',.47,.46,.045,m,6).location=(0,-.04,.54)
        back=pillow('curved_cane_back',.45,.52,.035,m,6)
        back.rotation_euler[0]=math.pi/2-.10;back.location=(0,.25,.62)
        for s in (-1,1):
            rod('arm_rest',(s*.28,-.20,.72),(s*.28,.26,.72),.011,cream,6)
            rod('arm_back',(s*.28,.26,.72),(s*.21,.31,.88),.011,cream,6)
    elif row==9:
        for sx in (-1,1):
            for sy in (-1,1):
                rod('tapered_leg',(sx*.29,sy*.29,.01),(sx*.27,sy*.26,.24),.022,dark,6)
        box('lower_base',(0,0,.31),(.67,.69,.17),m)
        pillow('seat_cushion',.65,.59,.10,m,6).location=(0,-.10,.42)
        back=pillow('tall_buttoned_back',.57,.67,.16,m,6)
        back.rotation_euler[0]=math.pi/2-.10;back.location=(0,.33,.55)
        for sx in (-1,1):
            wing=pillow('wing',.15,.31,.17,m,6)
            wing.rotation_euler[0]=math.pi/2;wing.location=(sx*.32,.29,.76)
            arm=pillow('rolled_arm',.14,.62,.14,m,6)
            arm.location=(sx*.36,-.10,.50)
    elif row==12:
        for sx in (-1,1):
            for sy in (-1,1):
                rod('stand',(sx*w*.47,sy*d*.44,.015),(sx*w*.47,sy*d*.44,h*.95),.006,cream,6)
        # Four folded cloth walls leave the bag open, as in the product image.
        for sx in (-1,1):
            wall=box('linen_side',(sx*w*.48,0,h*.49),(.004,d*.94,h*.78),m)
        for sy in (-1,1):
            box('linen_end',(0,sy*d*.46,h*.49),(w*.95,.004,h*.78),m)
        box('linen_floor',(0,0,h*.11),(w*.95,d*.94,.004),m)
        for sy in (-1,1):
            rod('flexible_looking_carry_loop',(-w*.26,sy*d*.44,h*.86),(0,sy*d*.44,h*.995),.004,cream,6)
            rod('flexible_looking_carry_loop',(0,sy*d*.44,h*.995),(w*.26,sy*d*.44,h*.86),.004,cream,6)
    elif row in (14,15):
        pillow('sewn_cover' if row==14 else 'lofty_cushion',w,d,h,m)
    elif row==16:
        lathe('travertine_disc',[(.115,0),(.12,.01),(.12,.032),(.11,.043)],cream,20)
        rod('brass_stem',(0,0,.04),(0,0,h-.12),.007,steel,10)
        lathe('textile_drum_shade',[(.19,h-.33),(.21,h-.32),(.21,h-.12),(.19,h-.115)],m,24,False)
        lathe('upper_shade_rim',[(.188,h-.117),(.19,h-.115)],cream,20,False)
    elif row==17:
        lathe('beige_ceramic_base',[(.069,0),(.080,.025),(.082,.126),(.071,.17)],cream,20)
        lathe('opal_mushroom_glass',[(.061,.155),(.10,.157),(.133,.180),(.14,.211),
                                    (.132,.247),(.10,.275),(.04,.28),(.001,.28)],m,24,False)
    elif row==18:
        cyl('thread',(0,0,.018),.013,.034,steel,16)
        lathe('plastic_neck',[(.015,.03),(.021,.04),(.023,.058),(.027,.069)],cream,20)
        lathe('opal_globe',[(.025,.065),(.03,.074),(.03,.09),(.025,.102),(.01,.11),(.001,.11)],m,24,False)
    elif row==25:
        outline=[(-w*.50,-d*.50,.004),(w*.50,-d*.50,.004),
                 (w*.50,d*.17,.004),(w*.29,d*.17,.004),
                 (w*.24,d*.50,.004),(-w*.24,d*.50,.004),
                 (-w*.29,d*.17,.004),(-w*.50,d*.17,.004)]
        apron=face_mesh('tailored_apron',outline,[(0,1,2),(0,2,3),(0,3,4),
                                                  (0,4,5),(0,5,6),(0,6,7)],m)
        solid=apron.modifiers.new('real cloth thickness','SOLIDIFY')
        solid.thickness=.006
        bpy.context.view_layer.objects.active=apron
        bpy.ops.object.modifier_apply(modifier=solid.name)
        box('front_pocket',(0,-d*.12,.008),(w*.40,d*.22,.004),m)
        for sx in (-1,1):
            rod('side_tie',(sx*w*.47,d*.17,.006),(sx*w*.66,d*.08,.006),.003,dark,6)
        rod('neck_loop_left',(-w*.22,d*.50,.006),(0,d*.65,.006),.004,dark,6)
        rod('neck_loop_right',(0,d*.65,.006),(w*.22,d*.50,.006),.004,dark,6)
    elif row==26:
        box('robe_left_front',(-w*.15,-.035,h*.45),(w*.29,.064,h*.90),m)
        box('robe_right_front',(w*.15,-.044,h*.45),(w*.29,.064,h*.90),m)
        for sx in (-1,1):
            sleeve=box('hanging_sleeve',(sx*w*.41,-.005,h*.69),(w*.19,.075,h*.29),m)
            sleeve.rotation_euler[1]=sx*.10
        rod('lapel_left',(-w*.05,-.085,h*.93),(-w*.21,-.084,h*.58),.014,cream,6)
        rod('lapel_right',(w*.05,-.085,h*.93),(w*.21,-.084,h*.58),.014,cream,6)
        box('belt',(0,-.084,h*.47),(w*.62,.015,.035),m)
    elif row in (28,30,32):
        r=w*.5
        lathe('glazed_ceramic_open_pot',[(r*.67,0),(r*.78,.02),(r*.88,h*.56),
                                         (r,h*.96),(r,h),(r*.91,h),(r*.84,h*.92),
                                         (r*.70,h*.11)],m,24)
    elif row==27:
        pot('dark_nursery_pot',.047,.075,dark)
        for i in range(72):
            a=i*math.pi*(3-math.sqrt(5))
            frac=(i%13)/12
            base=(.017*math.cos(a),.017*math.sin(a),.074+.055*frac)
            tip=(.100*math.cos(a),.100*math.sin(a),.14+.062*((i*7)%17)/16)
            leaf('dense_rosemary_sprig',base,tip,.0055,m)
    elif row==29:
        pot('terracotta_nursery_pot',.078,.13,cream)
        for i in range(15):
            a=i*math.pi*(3-math.sqrt(5)); ca,sa=math.cos(a),math.sin(a)
            ztop=.34+.19*((i*7)%17)/16
            rtip=.045+.055*((i*11)%19)/18
            rings=[(.012,.006,.13),(.045,.029,.25),(rtip,.033,ztop*.78),
                   (rtip,.001,ztop)]
            verts=[]
            for radius,width,z in rings:
                verts.extend([(radius*ca-width*sa,radius*sa+width*ca,z),
                              (radius*ca+width*sa,radius*sa-width*ca,z)])
            faces=[]
            for j in range(3):
                a0=2*j;faces.extend(((a0,a0+1,a0+3),(a0,a0+3,a0+2),
                                      (a0+3,a0+1,a0),(a0+2,a0+3,a0)))
            face_mesh('upright_variegated_sword',verts,faces,m)
    elif row==31:
        pot('dark_nursery_pot',.095,.16,dark)
        for i in range(8):
            a=2*math.pi*i/8;ca,sa=math.cos(a),math.sin(a)
            z=.59+.26*((i*3)%9)/8
            end=np.array([.31*ca,.31*sa,z])
            stem=np.array([.025*ca,.025*sa,.16])
            rod('curved_petiole',stem,end*.65+stem*.35,.0035,dark,6)
            side=np.array([-sa,ca,0.]); axis=end-stem; axis/=np.linalg.norm(axis)
            center=end*.73+stem*.27
            outline=[]
            for k in range(12):
                ang=2*math.pi*k/12
                scallop=1 if k%3 else .72
                q=center+axis*(.17*math.cos(ang))+side*(.13*math.sin(ang)*scallop)
                outline.append(tuple(q))
            verts=[tuple(center+.012*np.array([0,0,1]))]+outline
            faces=[]
            for k in range(12):
                faces.extend(((0,1+k,1+(k+1)%12),(0,1+(k+1)%12,1+k)))
            face_mesh('lobed_monstera_leaf',verts,faces,m)
    else:
        return False
    return True
