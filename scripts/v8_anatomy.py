import bpy, sys, math, json, pathlib, bmesh
import numpy as np
from mathutils import Vector, Quaternion
from mathutils.kdtree import KDTree
target,source,out=sys.argv[sys.argv.index('--')+1:]
out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=target)
old=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
old.animation_data_clear();old.data.pose_position='REST'
bpy.context.view_layer.update()
body=max((o for o in bpy.context.scene.objects if o.type=='MESH'),key=lambda o:len(o.data.vertices))
eyes=[o for o in bpy.context.scene.objects if o.type=='MESH' and 'eye' in o.name.lower()]
keep=[body]+eyes
world={o:o.matrix_world.copy() for o in keep}
original=np.array([tuple(world[body]@v.co) for v in body.data.vertices])
shape_count=len(body.data.shape_keys.key_blocks)
for o in keep:
 o.parent=None;o.matrix_world=world[o]
 for m in list(o.modifiers):
  if m.type=='ARMATURE':o.modifiers.remove(m)
 o.vertex_groups.clear()
for o in list(bpy.context.scene.objects):
 if o not in keep:bpy.data.objects.remove(o,do_unlink=True)
for a in list(bpy.data.actions):bpy.data.actions.remove(a)
bpy.ops.import_scene.gltf(filepath=source)
src=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
src_objs=set(bpy.context.scene.objects)-set(keep)
ref=max((o for o in src_objs if o.type=='MESH'),key=lambda o:len(o.data.vertices))
fps=bpy.context.scene.render.fps/bpy.context.scene.render.fps_base
wanted=('Idle_Loop','Walk_Loop','Jog_Fwd_Loop')
actions={}
for name in wanted:
 matches=[a for a in bpy.data.actions if a.name==name or a.name.startswith(name+'_') or a.name.startswith(name+'.')]
 assert len(matches)==1, (name,[a.name for a in bpy.data.actions])
 actions[name]=matches[0]
print('Selected clips',[(n,a.name) for n,a in actions.items()],flush=True)
src.animation_data_create()
for t in src.animation_data.nla_tracks:t.mute=True
# Measured landmarks from V7 front/side mesh cross-sections, in meters.
# No geometry rescaling, no change to original shape keys.
pts={'root':(0,0,0),'pelvis':(0,.032,.845),'spine_01':(0,.025,.96),'spine_02':(0,.025,1.10),'spine_03':(0,.026,1.25),'neck_01':(0,.025,1.405),'Head':(0,.005,1.505)}
for side,sign in [('l',1),('r',-1)]:
 for n,p in {'clavicle':(.034,.004,1.34),'upperarm':(.186,.042,1.325),'lowerarm':(.282,.037,1.105),'hand':(.371,-.030,.895),'thigh':(.090,.025,.845),'calf':(.135,.035,.482),'foot':(.177,.083,.085),'ball':(.184,-.068,.029)}.items():pts[n+'_'+side]=(sign*p[0],p[1],p[2])
pts={n:Vector(p) for n,p in pts.items()}
terminal={'root':Vector((0,0,.12)),'Head':Vector((0,.005,1.65))}
for side,sign in [('l',1),('r',-1)]:
 terminal['hand_'+side]=Vector((sign*.410,-.07,.79))
 terminal['ball_'+side]=Vector((sign*.187,-.126,.018))
children={'pelvis':'spine_01','spine_01':'spine_02','spine_02':'spine_03','spine_03':'neck_01','neck_01':'Head'}
for side in ['l','r']:
 for a,b in [('clavicle','upperarm'),('upperarm','lowerarm'),('lowerarm','hand'),('thigh','calf'),('calf','foot'),('foot','ball')]:children[a+'_'+side]=b+'_'+side
arm=bpy.data.armatures.new('HRLX Anatomical');rig=bpy.data.objects.new('HRLX Anatomical',arm);bpy.context.collection.objects.link(rig)
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True);bpy.context.view_layer.objects.active=rig;bpy.ops.object.mode_set(mode='EDIT')
for sb in src.data.bones:
 n=sb.name
 if n not in pts:continue
 b=arm.edit_bones.new(n);b.head=pts[n];b.tail=pts[children[n]] if n in children else terminal[n]
 if sb.parent:b.parent=arm.edit_bones[sb.parent.name]
 b.use_deform=n!='root'
 # Orient same anatomical twist basis via projected source Z, transported with shortest arc.
 source_axis=(src.matrix_world@sb.tail_local-src.matrix_world@sb.head_local).normalized()
 dst_axis=(b.tail-b.head).normalized()
 q=source_axis.rotation_difference(dst_axis)
 z=q@((src.matrix_world@sb.matrix_local).to_quaternion()@Vector((0,0,1)))
 b.align_roll(z)
bpy.ops.object.mode_set(mode='OBJECT')
rig.data.pose_position='REST'
# Solve weights on a welded donor only; preserve the original UV splits and morph keys.
donor=body.copy();donor.data=body.data.copy();bpy.context.collection.objects.link(donor);donor.matrix_world=body.matrix_world.copy()
donor.shape_key_clear()
bm=bmesh.new();bm.from_mesh(donor.data);bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1.7e-6);bm.to_mesh(donor.data);bm.free();donor.data.update()
bpy.ops.object.select_all(action='DESELECT');donor.select_set(True);rig.select_set(True);bpy.context.view_layer.objects.active=rig;bpy.ops.object.parent_set(type='ARMATURE_AUTO')
kd=KDTree(len(donor.data.vertices))
for v in donor.data.vertices:kd.insert(donor.matrix_world@v.co,v.index)
kd.balance()
groups={g.index:body.vertex_groups.new(name=g.name) for g in donor.vertex_groups}
for v in body.data.vertices:
 _,i,d=kd.find(body.matrix_world@v.co);assert d<2e-5
 weights=sorted([(g.group,g.weight) for g in donor.data.vertices[i].groups if g.weight>1e-7],key=lambda x:-x[1])[:4]
 total=sum(w for _,w in weights);assert total>0
 for j,w in weights:groups[j].add([v.index],w/total,'REPLACE')
bpy.data.objects.remove(donor,do_unlink=True)
mod=body.modifiers.new('Anatomical skin','ARMATURE');mod.object=rig
body.parent=rig;body.matrix_world=world[body]
for o in eyes:
 o.parent=rig;o.parent_type='BONE';o.parent_bone='Head';o.matrix_world=world[o]
rig.data.pose_position='POSE';rig.animation_data_create();bpy.context.view_layer.update()
def sample(o):
 ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=ev.to_mesh();p=np.array([tuple(ev.matrix_world@v.co) for v in m.vertices]);ev.to_mesh_clear();return p
rest=sample(body);assert np.max(abs(rest-original))<1e-5
assert len(body.data.shape_keys.key_blocks)==shape_count
# Reference source segments define the direction in the animation, not the target's old pose.
# The target has an A-pose bind; source T-pose requires a deliberate calibrated rotation.
align={}
for n in pts:
 if n=='root':continue
 sb=src.data.bones[n];db=rig.data.bones[n]
 if n in children:
  a=(src.matrix_world@src.data.bones[children[n]].head_local-src.matrix_world@sb.head_local).normalized()
  b=(db.tail_local-db.head_local).normalized()
 elif n.startswith('hand_'):
  a=(src.matrix_world@src.data.bones['middle_01_'+n[-1]].head_local-src.matrix_world@sb.head_local).normalized()
  b=(db.tail_local-db.head_local).normalized()
 else:
  a=(src.matrix_world@sb.tail_local-src.matrix_world@sb.head_local).normalized();b=(db.tail_local-db.head_local).normalized()
 align[n]=b.rotation_difference(a)
# A pose calibration only rotates joints, no non-root bone translation or scaling.
edge=np.array([tuple(e.vertices) for e in body.data.edges]);d=np.linalg.norm(rest[edge[:,0]]-rest[edge[:,1]],axis=1);valid=d>1.7e-5
def stats(p):
 r=np.linalg.norm(p[edge[:,0]]-p[edge[:,1]],axis=1)[valid]/d[valid]
 return [float(np.percentile(r,99)),float(r.max()),int((r>2).sum())]
report={'status':'HOLD','source_bones':len(src.data.bones),'target_bones':len(rig.data.bones),'target_vertices':len(body.data.vertices),'morph_blocks':shape_count,'rest_max_error_m':float(np.max(abs(rest-original))),'finger_motion':False,'clips':{},'landmarks':{n:list(p) for n,p in pts.items()}}
previews=[]
for name,act in actions.items():
 src.animation_data.action=act
 if hasattr(act,'slots') and len(act.slots):
  src.animation_data.action_slot=act.slots[0]
 new=bpy.data.actions.new('V8_'+name);rig.animation_data.action=new
 start,end=act.frame_range;frames=math.ceil(end-start)
 rows=[];previous={}
 for f in range(frames+1):
  sf=min(start+f,end);bpy.context.scene.frame_set(int(sf),subframe=sf-int(sf))
  for b in rig.pose.bones:b.matrix_basis.identity()
  bpy.context.view_layer.update()
  for db in rig.pose.bones:
   n=db.name;sb=src.pose.bones[n]
   if n=='root':continue
   sr=(src.matrix_world@sb.bone.matrix_local).to_quaternion()
   sp=(src.matrix_world@sb.matrix).to_quaternion()
   dr=db.bone.matrix_local.to_quaternion()
   desired=sp@sr.inverted()@align[n]@dr
   parent=db.parent.matrix.to_quaternion() if db.parent else Quaternion()
   local_rest=(db.parent.bone.matrix_local.inverted()@db.bone.matrix_local).to_quaternion() if db.parent else dr
   q=local_rest.inverted()@parent.inverted()@desired
   if n in previous and previous[n].dot(q)<0:q.negate()
   previous[n]=q.copy();db.rotation_mode='QUATERNION';db.rotation_quaternion=q
   db.keyframe_insert(data_path='rotation_quaternion',frame=f)
   if n=='pelvis':
    delta=(src.matrix_world@sb.matrix).translation-(src.matrix_world@sb.bone.matrix_local).translation
    db.location=db.bone.matrix_local.to_3x3().inverted()@(delta*(.845/.9167))
    db.keyframe_insert(data_path='location',frame=f)
   bpy.context.view_layer.update()
  if f%4==0 or f==frames:
   p=sample(body);rows.append(stats(p))
   if f in (0,frames//2//4*4):previews.append((new.name+str(f),p,sample(ref)))
 rig.animation_data.action=None
 t=rig.animation_data.nla_tracks.new();t.name=new.name;t.strips.new(new.name,0,new);t.mute=True
 report['clips'][new.name]={'frames':frames+1,'p99_max':max(r[0] for r in rows),'worst_edge':max(r[1] for r in rows),'edges_over_2x_max':max(r[2] for r in rows)}
for o in src_objs:
 if o.name in bpy.data.objects:bpy.data.objects.remove(o,do_unlink=True)
for a in actions.values():bpy.data.actions.remove(a)
for t in rig.animation_data.nla_tracks:t.mute=False
bpy.context.scene.frame_set(0)
bpy.ops.object.select_all(action='DESELECT')
for o in keep+[rig]:o.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(out/'V8_AnatomicalPreview.glb'),export_format='GLB',use_selection=True,export_animation_mode='NLA_TRACKS')
(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
np.savez(out/'preview_points.npz',**{name+'_'+side:p for name,a,b in previews for side,p in [('V8',a),('REF',b)]})
