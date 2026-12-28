import bpy,sys,pathlib,json
from mathutils import Vector
from mathutils.kdtree import KDTree
target,source,out=sys.argv[sys.argv.index('--')+1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=target)
old=set(bpy.context.scene.objects)
rig=next(o for o in old if o.type=='ARMATURE')
meshes=[o for o in old if o.type=='MESH' and any(m.type=='ARMATURE' and m.object==rig for m in o.modifiers)]
meshes=[o for o in meshes if 'shirt' not in o.name.lower()]
assert len(meshes)==1, [o.name for o in meshes]
rig.data.pose_position='REST'
bpy.ops.import_scene.gltf(filepath=source)
native=next(o for o in bpy.context.scene.objects if o not in old and o.type=='ARMATURE')
native.data.pose_position='REST'
bpy.context.view_layer.update()
mapping={'pelvis':'pelvis','spine':'spine_01','chest':'spine_03','neck':'neck_01','head':'Head','soft_chest.L':'spine_03','soft_chest.R':'spine_03','soft_hip.L':'pelvis','soft_hip.R':'pelvis'}
for side in ('L','R'):
    for t,s in [('clavicle','clavicle'),('upper_arm','upperarm'),('forearm','lowerarm'),('hand','hand'),('thigh','thigh'),('shin','calf'),('foot','foot')]:
        mapping[t+'.'+side]=s+'_'+side.lower()
assert all(t in rig.data.bones and s in native.data.bones for t,s in mapping.items())
def head(r,n): return r.matrix_world@r.data.bones[n].head_local
def tail(r,n): return r.matrix_world@r.data.bones[n].tail_local
# Align source and target anatomical segments by their actual joint endpoints.
def endpoints(r,n,child):
    return head(r,n),head(r,child) if child else tail(r,n)
children={'pelvis':'spine','spine':'chest','chest':'neck','neck':'head'}
for side in ('L','R'):
    for t,c in [('clavicle','upper_arm'),('upper_arm','forearm'),('forearm','hand'),('thigh','shin'),('shin','foot')]:
        children[t+'.'+side]=c+'.'+side
def transform(p,t):
    s=mapping[t]; c=children.get(t)
    a,b=endpoints(rig,t,c); x,y=endpoints(native,s,mapping[c] if c else None)
    u=b-a; v=y-x
    if u.length<1e-8 or v.length<1e-8:return p-a+x
    q=u.rotation_difference(v)
    d=p-a; axial=u.normalized()*d.dot(u.normalized())
    return x+q@(d-axial+axial*(v.length/u.length))
# Global thickness scale based on hip-to-neck distance; preserve transverse proportions.
scale=(head(native,'neck_01')-head(native,'pelvis')).length/(head(rig,'neck')-head(rig,'pelvis')).length
report=[]
for o in meshes:
    world=o.matrix_world.copy()
    positions=[]; weights=[]
    for v in o.data.vertices:
        p=world@v.co
        w={}
        for g in v.groups:
            name=o.vertex_groups[g.group].name
            if name in mapping and g.weight>0:w[name]=g.weight
        total=sum(w.values())
        assert total>0,(o.name,v.index)
        pos=Vector((0,0,0)); nw={}
        for t,val in w.items():
            val/=total
            # Segment transform with thickness correction around the mapped joint.
            s=mapping[t]; c=children.get(t)
            a,b=endpoints(rig,t,c); x,y=endpoints(native,s,mapping[c] if c else None)
            u=b-a; z=y-x
            if u.length>1e-8 and z.length>1e-8:
                d=p-a; axial=u.normalized()*d.dot(u.normalized())
                pp=x+u.rotation_difference(z)@((d-axial)*scale+axial*(z.length/u.length))
            else: pp=x+(p-a)*scale
            pos+=pp*val; nw[s]=nw.get(s,0)+val
        positions.append(pos);weights.append(nw)
    o.parent=None
    from mathutils import Matrix
    o.matrix_world=Matrix.Identity(4)
    # Apply the same rest alignment to morph targets, preserving relative offsets approximately.
    if o.data.shape_keys:
        basis=o.data.shape_keys.key_blocks[0]
        for key in o.data.shape_keys.key_blocks:
            for i,p in enumerate(positions):
                delta=world.to_3x3()@(key.data[i].co-basis.data[i].co)
                key.data[i].co=p+delta*scale
        for i,p in enumerate(positions):basis.data[i].co=p
    for v,p in zip(o.data.vertices,positions):v.co=p
    o.vertex_groups.clear()
    groups={n:o.vertex_groups.new(name=n) for n in sorted(set(n for w in weights for n in w))}
    for i,w in enumerate(weights):
        for n,val in w.items():groups[n].add([i],val,'REPLACE')
    for m in list(o.modifiers):
        if m.type=='ARMATURE':o.modifiers.remove(m)
    m=o.modifiers.new('Native UAL skeleton','ARMATURE');m.object=native
    report.append({'mesh':o.name,'vertices':len(positions),'unweighted':0})
# Keep native animation data intact, discard source mannequin and old rig.
keep=set(meshes)|{native}
for o in list(bpy.context.scene.objects):
    if o not in keep:bpy.data.objects.remove(o,do_unlink=True)
native.data.pose_position='POSE'
bpy.ops.object.select_all(action='DESELECT')
for o in keep:o.select_set(True)
p=pathlib.Path(out);p.mkdir(exist_ok=True)
f=p/'V6_BodyOnly_NativeRig.glb'
bpy.ops.export_scene.gltf(filepath=str(f),export_format='GLB',use_selection=True,export_animation_mode='ACTIONS')
import struct
b=f.read_bytes();n=struct.unpack_from('<I',b,12)[0];d=json.loads(b[20:20+n])
clips=[a.get('name') for a in d.get('animations',[])]
assert clips,'No exported animations'
(p/'report.json').write_text(json.dumps({'status':'HOLD','clips':clips,'meshes':report,'native_bones':len(native.data.bones),'rest_geometry_changed':True,'clothing':False,'visual_tested':False,'source_actions_modified':False,'thickness_scale':scale},indent=2))
print('NATIVE RIG REPORT',len(clips),report)
