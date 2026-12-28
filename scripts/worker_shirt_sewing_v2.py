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
# Independent bodice and sleeve panels, with matched armhole seams.
N=12
verts=[]; faces=[]; maps=[]
def panel(poly, place, reverse=False):
    lookup={}
    def idx(q):
        key=tuple(round(v,6) for v in q)
        if key not in lookup:
            lookup[key]=len(verts); verts.append(place(*q))
        return lookup[key]
    vectors=[Vector((x,z,0)) for x,z in poly]
    for tri in tessellate_polygon([vectors]):
        a,b,c=(vectors[v] if isinstance(v,int) else v for v in tri)
        ids={}
        for i in range(N+1):
            for j in range(N+1-i):
                q=a+(b-a)*(i/N)+(c-a)*(j/N)
                ids[i,j]=idx((q.x,q.y))
        for i in range(N):
            for j in range(N-i):
                f=(ids[i,j],ids[i+1,j],ids[i,j+1])
                faces.append(f[::-1] if reverse else f)
                if i+j<N-1:
                    f=(ids[i+1,j],ids[i+1,j+1],ids[i,j+1])
                    faces.append(f[::-1] if reverse else f)
    chains=[]
    for k,a in enumerate(poly):
        b=poly[(k+1)%len(poly)]
        chain=[]
        for i in range(N+1):
            q=tuple(a[j]+(b[j]-a[j])*i/N for j in range(2))
            key=min(lookup,key=lambda p:math.dist(p,q))
            assert math.dist(key,q)<.000003
            chain.append(lookup[key])
        chains.append(chain)
    maps.append(chains)
# Bodice armholes and separate front/back sleeve halves.
bodice=[(-.047,.825),(-.105,.795),(-.115,.680),(-.125,.49),(.125,.49),(.115,.680),(.105,.795),(.047,.825),(0,.780)]
back=bodice[:-1]+[(0,.814)]
# Place flat pieces close to the body rather than at global torso extremes.
core=[p for p in torso if abs(p.x-cx)<.075*h]
yf=min(p.y for p in core)-.012*h
yb=max(p.y for p in core)+.012*h
def place(y):
    return lambda x,z:(cx+x*h,y,z0+z*h)
panel(bodice,place(yf))
panel(back,place(yb),True)
right=[(.105,.795),(.19,.72),(.158,.655),(.115,.680)]
left=[(-x,z) for x,z in right]
panel(right,place(yf)); panel(right,place(yb),True)
panel(left,place(yf),True); panel(left,place(yb))
pairs=[]
def sew(a,k,b,l,reverse=False):
    u,v=maps[a][k],maps[b][l]
    pairs.extend(zip(u,v[::-1] if reverse else v))
for k in [0,2,4,6]: sew(0,k,1,k)
for a,b in [(2,3),(4,5)]:
    for k in [0,2]: sew(a,k,b,k)
sew(0,5,2,3); sew(1,5,3,3)
sew(0,1,4,3,True); sew(1,1,5,3,True)
pairs=sorted(set(pairs))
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
s.use_sewing_springs=True; s.sewing_force_max=8
s.air_damping=3
coll=mod.collision_settings
coll.use_collision=True; coll.distance_min=.003*h; coll.collision_quality=6
coll.use_self_collision=True; coll.self_distance_min=.002*h
scene.frame_start=1; scene.frame_end=160
scene.gravity=(0,0,0); scene.keyframe_insert(data_path="gravity",frame=1)
scene.keyframe_insert(data_path="gravity",frame=45)
scene.gravity=(0,0,-9.81); scene.keyframe_insert(data_path="gravity",frame=75)
mod.point_cache.frame_start=1; mod.point_cache.frame_end=160
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(out/"01-cut-and-sew.blend"))
# Sequential evaluation is essential for cloth; no frame jump.
for f in range(1,161):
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
        "method":"independent bodice and sleeve panels, staged sewing and gravity",
        "frames":160,"pattern_vertices":len(verts),"sewing_pairs":len(pairs),"vertices":len(final),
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
scene.render.resolution_x=800; scene.render.resolution_y=800; scene.render.resolution_percentage=160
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
