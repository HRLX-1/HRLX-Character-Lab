import bpy, sys, pathlib, json, math
from mathutils import Vector
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree
args=sys.argv[sys.argv.index('--')+1:]
bodypath, shirtpath, out=args
out=pathlib.Path(out); out.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=bodypath)
body=max((o for o in bpy.context.scene.objects if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers)),key=lambda o:len(o.data.vertices))
rig=next(m.object for m in body.modifiers if m.type=='ARMATURE')
rig.data.pose_position='REST'
before=set(bpy.data.objects)
bpy.ops.wm.obj_import(filepath=shirtpath,forward_axis='NEGATIVE_Z',up_axis='Y')
shirt=max((o for o in bpy.data.objects if o not in before and o.type=='MESH'),key=lambda o:len(o.data.vertices))
shirt.name='V6_Worker_Shirt'
bpy.ops.object.select_all(action='DESELECT'); shirt.select_set(True); bpy.context.view_layer.objects.active=shirt
bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
pts=[body.matrix_world@v.co for v in body.data.vertices]
lo=min(p.z for p in pts); h=max(p.z for p in pts)-lo
cx=(min(p.x for p in pts)+max(p.x for p in pts))/2
torso=[p for p in pts if lo+.53*h<p.z<lo+.76*h and abs(p.x-cx)<.09*h]
cy=(min(p.y for p in torso)+max(p.y for p in torso))/2
s=[v.co.copy() for v in shirt.data.vertices]
mn=[min(p[i] for p in s) for i in range(3)]; mx=[max(p[i] for p in s) for i in range(3)]
scale=.34*h/(mx[2]-mn[2])
for v,p in zip(shirt.data.vertices,s):
    v.co=Vector(((p.x-(mn[0]+mx[0])/2)*scale+cx,(p.y-(mn[1]+mx[1])/2)*scale+cy,(p.z-mn[2])*scale+lo+.49*h))
tree=KDTree(len(pts))
for i,p in enumerate(pts): tree.insert(p,i)
tree.balance()
bvh=BVHTree.FromPolygons(pts,[tuple(p.vertices) for p in body.data.polygons])
for v in shirt.data.vertices:
    for _ in range(4):
        p,n,_,d=bvh.find_nearest(v.co)
        if p is None or (v.co-p).dot(n)>=.002*h: break
        v.co=p+n*.003*h
groups={g.index:shirt.vertex_groups.new(name=g.name) for g in body.vertex_groups}
for v in shirt.data.vertices:
    weights={}
    for _,i,d in tree.find_n(v.co,4):
        for g in body.data.vertices[i].groups: weights[g.group]=weights.get(g.group,0)+g.weight/max(d,1e-6)**2
    top=sorted(weights.items(),key=lambda x:-x[1])[:4]; total=sum(w for _,w in top)
    if total:
        for i,w in top: groups[i].add([v.index],w/total,'REPLACE')
mod=shirt.modifiers.new('V6 skeleton','ARMATURE'); mod.object=rig
def export(name,objects):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects: o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(out/name),export_format='GLB',use_selection=True)
original=[o for o in before if o.type in {'MESH','ARMATURE','EMPTY'}]
export('V6_Worker_Dressed.glb',original+[shirt])
export('V6_Worker_Shirt.glb',[shirt,rig])
import shutil
shutil.copyfile(bodypath,out/'V6_Male_Base.glb')
penetrations=sum(1 for v in shirt.data.vertices if (lambda q:q[0] is not None and (v.co-q[0]).dot(q[1])<-.001*h)(bvh.find_nearest(v.co)))
report={'status':'HOLD','vertices':len(shirt.data.vertices),'unweighted':sum(not v.groups for v in shirt.data.vertices),'penetrating_vertices':penetrations,'visual_approval':False,'motion_tested':False,'method':'uniform alignment and nearest surface clearance; nearest body weight transfer'}
(out/'report.json').write_text(json.dumps(report,indent=2))
print(report)
