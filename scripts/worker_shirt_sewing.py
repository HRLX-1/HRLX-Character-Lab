"""HRLX Worker Shirt / sewing trial 01. Original flat cutting patterns, offline Blender cloth.
Input is the immutable V6 published GLB; output is a separate skinned shirt candidate.
No surface-shell extraction, sectional rings, or procedural wrinkles.
"""
import bpy, sys, math, json, hashlib, struct, os
from pathlib import Path
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree

src, out = map(Path, sys.argv[sys.argv.index("--")+1:])
out.mkdir(parents=True, exist_ok=True)
source_hash=hashlib.sha256(src.read_bytes()).hexdigest()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(src))
scene=bpy.context.scene
rigs=[o for o in scene.objects if o.type=="ARMATURE"]
assert len(rigs)==1, "Expected exactly one V6 rig"
rig=rigs[0]
rig.animation_data_clear()
rig.data.pose_position="REST"
meshes=[o for o in scene.objects if o.type=="MESH"]
body=max((o for o in meshes if any(m.type=="ARMATURE" and m.object==rig for m in o.modifiers)),key=lambda o:len(o.data.vertices))
for o in meshes:
    if o.data.shape_keys:
        for k in o.data.shape_keys.key_blocks: k.value=0
bpy.context.view_layer.update()
points=[body.matrix_world@v.co for v in body.data.vertices]
h=max(p.z for p in points)-min(p.z for p in points)
z0=min(p.z for p in points)
cx=(max(p.x for p in points)+min(p.x for p in points))/2
torso=[p for p in points if .49<(p.z-z0)/h<.85 and abs(p.x-cx)<.20*h]
assert torso and .8<h<3, "Unexpected V6 orientation/units"
yfront=min(p.y for p in torso)-.025*h
yback=max(p.y for p in torso)+.025*h
cy=(yfront+yback)/2
# Dolman-cut work shirt: sleeves are integral to each cloth panel.
# Neckline and cuffs are open; seam chains close shoulders and sides.
# Units are fractions of body height. Front and back are independent flat cuts.
outline=[(-.048,.825),(-.112,.795),(-.195,.710),(-.158,.648),(-.116,.680),
         (-.120,.575),(-.135,.490),(.135,.490),(.120,.575),(.116,.680),
         (.158,.648),(.195,.710),(.112,.795),(.048,.825),(.025,.789),(0,.780),(-.025,.789)]
back=outline[:14]+[(.025,.817),(0,.813),(-.025,.817)]
# Seam segments, excluding hem, sleeve ends, neckline.
sewn=[0,1,3,4,5,7,8,9,11,12]
N=12
verts=[]; faces=[]; panel_maps=[]
def panel(poly,y,reverse):
    lookup={}
    def idx(x,z):
        key=(round(x,6),round(z,6))
        if key not in lookup:
            lookup[key]=len(verts)
            verts.append((cx+x*h,y,z0+z*h))
        return lookup[key]
    vectors=[Vector((x,z,0)) for x,z in poly]
    for triangle in tessellate_polygon([vectors]):
        a,b,c=(vectors[v] if isinstance(v,int) else v for v in triangle)
        ids={}
        for i in range(N+1):
            for j in range(N+1-i):
                q=a+(b-a)*(i/N)+(c-a)*(j/N)
                ids[i,j]=idx(q.x,q.y)
        for i in range(N):
            for j in range(N-i):
                f=(ids[i,j],ids[i+1,j],ids[i,j+1])
                faces.append(f[::-1] if reverse else f)
                if i+j<N-1:
                    f=(ids[i+1,j],ids[i+1,j+1],ids[i,j+1])
                    faces.append(f[::-1] if reverse else f)
    chains={}
    for k in sewn:
        a,b=poly[k],poly[(k+1)%len(poly)]
        chains[k]=[]
        for i in range(N+1):
            q=(a[0]+(b[0]-a[0])*i/N,a[1]+(b[1]-a[1])*i/N)
            key=min(lookup,key=lambda k:(k[0]-q[0])**2+(k[1]-q[1])**2)
            assert math.dist(key,q)<.000003,"Missing seam sample"
            chains[k].append(lookup[key])
    panel_maps.append(chains)
panel(outline,yfront,False)
panel(back,yback,True)
pairs=sorted(set((a,b) for k in sewn for a,b in zip(panel_maps[0][k],panel_maps[1][k])))
# Guard against floating-point duplicate/orphan boundary vertices.
used={i for f in faces for i in f}
assert all(a in used and b in used for a,b in pairs), "Seam chain missing from pattern topology"
def mesh_object(name, coordinates, edges, polygons):
    m=bpy.data.meshes.new(name); m.from_pydata(coordinates,edges,polygons); m.update()
    o=bpy.data.objects.new(name,m); scene.collection.objects.link(o)
    return o
cloth=mesh_object("Worker shirt - flat sewn panels",verts,pairs,faces)
mat=bpy.data.materials.new("Natural flax linen")
mat.diffuse_color=(.42,.30,.17,1); mat.use_nodes=True
p=mat.node_tree.nodes.get("Principled BSDF")
p.inputs["Base Color"].default_value=mat.diffuse_color
p.inputs["Roughness"].default_value=.91
cloth.data.materials.append(mat)
for f in cloth.data.polygons: f.use_smooth=True
for o in meshes:
    if o==body:
        o.modifiers.new("Offline garment collision","COLLISION")
        o.collision.thickness_outer=.003*h
        o.collision.cloth_friction=12
mod=cloth.modifiers.new("Actual sewing and gravity","CLOTH")
s=mod.settings
s.quality=12; s.mass=.20; s.tension_stiffness=32; s.compression_stiffness=28
s.shear_stiffness=18; s.bending_stiffness=.35
s.use_sewing_springs=True; s.sewing_force_max=12
s.air_damping=3
coll=mod.collision_settings
coll.use_collision=True; coll.distance_min=.003*h; coll.collision_quality=6
coll.use_self_collision=True; coll.self_distance_min=.002*h
scene.frame_start=1; scene.frame_end=100
scene.gravity=(0,0,0); scene.keyframe_insert(data_path="gravity",frame=1)
scene.keyframe_insert(data_path="gravity",frame=15)
scene.gravity=(0,0,-9.81); scene.keyframe_insert(data_path="gravity",frame=35)
mod.point_cache.frame_start=1; mod.point_cache.frame_end=100
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(out/"01-cut-and-sew.blend"))
# Sequential evaluation is essential for cloth; no frame jump.
for f in range(1,101):
    scene.frame_set(f)
    dg=bpy.context.evaluated_depsgraph_get()
    ev=cloth.evaluated_get(dg)
    if f%10==0: print("cloth frame",f,flush=True)
dg=bpy.context.evaluated_depsgraph_get()
ev=cloth.evaluated_get(dg); coords=[ev.matrix_world@v.co for v in ev.data.vertices]
assert len(coords)==len(verts) and all(math.isfinite(c) for p in coords for c in p)
gaps=[(coords[a]-coords[b]).length for a,b in pairs]
# Preserve the evaluated drape, then join matched seams (not body geometry).
parents=list(range(len(coords)))
def root(i):
    while parents[i]!=i:
        parents[i]=parents[parents[i]]; i=parents[i]
    return i
for a,b in pairs: parents[root(b)]=root(a)
buckets={}
for i,p in enumerate(coords): buckets.setdefault(root(i),[]).append(p)
keys=list(buckets); index={k:i for i,k in enumerate(keys)}
final=[sum(buckets[k],Vector((0,0,0)))/len(buckets[k]) for k in keys]
polys=[tuple(index[root(i)] for i in f) for f in faces]
polys=[f for f in polys if len(set(f))==3]
shirt=mesh_object("worker_shirt_linen",final,[],polys)
shirt.data.materials.append(mat)
for f in shirt.data.polygons: f.use_smooth=True
bpy.data.objects.remove(cloth,do_unlink=True)
# Transfer weights from the original V6 skin in world coordinates, not a replacement rig.
tree=KDTree(len(points))
for i,p in enumerate(points): tree.insert(p,i)
tree.balance()
bone_names={b.name for b in rig.data.bones}
body_names={g.index:g.name for g in body.vertex_groups}
groups={n:shirt.vertex_groups.new(name=n) for n in sorted(bone_names)}
samples=[]
for i,p in enumerate(final):
    neighbors=tree.find_n(p,4); accum={}; blend=[]
    for _,j,d in neighbors:
        a=1/max(d,.001*h)**2
        blend.append((j,a))
        for g in body.data.vertices[j].groups:
            n=body_names[g.group]
            if n in groups: accum[n]=accum.get(n,0)+g.weight*a
    weights=sorted(accum.items(),key=lambda t:-t[1])[:4]
    total=sum(w for _,w in weights); assert total>0,"Unweighted cloth vertex"
    for n,w in weights: groups[n].add([i],w/total,"REPLACE")
    denom=sum(a for _,a in blend)
    samples.append([(j,a/denom) for j,a in blend])
if body.data.shape_keys:
    shirt.shape_key_add(name="Basis")
    basis=body.data.shape_keys.key_blocks[0]
    for key in list(body.data.shape_keys.key_blocks)[1:]:
        target=shirt.shape_key_add(name=key.name)
        for i,blend in enumerate(samples):
            delta=sum(((body.matrix_world.to_3x3()@(key.data[j].co-basis.data[j].co))*w for j,w in blend),Vector((0,0,0)))
            target.data[i].co=final[i]+delta
        target.value=0
arm=shirt.modifiers.new("V6 shared skin","ARMATURE"); arm.object=rig
shirt.parent=rig; shirt.matrix_parent_inverse=rig.matrix_world.inverted()
shirt["hrlx_slot"]="top"; shirt["hrlx_component_id"]="worker_shirt_linen"
shirt["hrlx_status"]="HOLD"
# Measure penetration against the untouched reference surface.
surface=BVHTree.FromPolygons(points,[tuple(f.vertices) for f in body.data.polygons])
penetration=[]
for p in final:
    near,n,_,d=surface.find_nearest(p)
    if near is not None and (p-near).dot(n)<-.002*h: penetration.append(d)
report={"status":"HOLD","source":src.name,"source_sha256":source_hash,"source_release":"official-bodies-52381046234",
        "method":"two flat cut panels, sewing springs, cloth collision, gravity, baked seam welding",
        "frames":100,"pattern_vertices":len(verts),"sewing_pairs":len(pairs),"vertices":len(final),
        "triangles":len(polys),"max_seam_gap_m":max(gaps),"mean_seam_gap_m":sum(gaps)/len(gaps),
        "penetrating_vertices":len(penetration),"max_penetration_m":max(penetration,default=0),
        "morphs":[k.name for k in list(shirt.data.shape_keys.key_blocks)[1:]] if shirt.data.shape_keys else [],
        "visual_and_motion_approval":False}
(out/"report.json").write_text(json.dumps(report,indent=2))
# Export shirt only. No body or simulation modifier in runtime file.
bpy.ops.object.select_all(action="DESELECT"); shirt.select_set(True); rig.select_set(True)
bpy.context.view_layer.objects.active=shirt
path=out/"worker-shirt-HOLD.glb"
bpy.ops.export_scene.gltf(filepath=str(path),export_format="GLB",use_selection=True,export_animations=False,export_extras=True)
with path.open("rb") as fp:
    magic,ver,total,size,kind=struct.unpack("<4sIIII",fp.read(20)); doc=json.loads(fp.read(size))
assert magic==b"glTF" and ver==2 and len(doc["meshes"])==1 and doc.get("skins")
assert all("JOINTS_0" in p["attributes"] and "WEIGHTS_0" in p["attributes"] for m in doc["meshes"] for p in m["primitives"])
report["glb_skin_verified"]=True
(out/"report.json").write_text(json.dumps(report,indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(out/"02-fitted-shirt-HOLD.blend"))
# Cropped torso renders; independent front, back, side inspection.
scene.render.engine="CYCLES"; scene.cycles.samples=20
scene.render.resolution_x=800; scene.render.resolution_y=800; scene.render.resolution_percentage=100
scene.world=bpy.data.worlds.new("Studio"); scene.world.use_nodes=True
scene.world.node_tree.nodes["Background"].inputs[0].default_value=(.22,.22,.22,1)
scene.world.node_tree.nodes["Background"].inputs[1].default_value=.65
target=Vector((cx,cy,z0+.67*h))
def aim(o): o.rotation_euler=(target-o.location).to_track_quat("-Z","Y").to_euler()
for pos,power in [((-.8,-1,1.4),180),((.9,-.4,.8),110),((.2,1.0,1.2),140)]:
    bpy.ops.object.light_add(type="AREA",location=target+Vector(pos)*h)
    lamp=bpy.context.object; lamp.data.energy=power*h*h; lamp.data.shape="DISK"; lamp.data.size=h*.7; aim(lamp)
bpy.ops.object.camera_add(); cam=bpy.context.object; scene.camera=cam
cam.data.type="ORTHO"; cam.data.ortho_scale=h*.62
for label,direction in [("front",(0,-1,.04)),("three-quarter",(.65,-1,.04)),("side",(1,0,.04)),("back",(0,1,.04))]:
    cam.location=target+Vector(direction)*h*1.5; aim(cam)
    scene.render.filepath=str(out/(label+".png")); bpy.ops.render.render(write_still=True)
print(json.dumps(report),flush=True)
