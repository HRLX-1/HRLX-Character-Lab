import bpy,sys,math,json,pathlib,bmesh
import numpy as np
from mathutils import Vector,Quaternion,Matrix
from mathutils.kdtree import KDTree
target,source,out=sys.argv[sys.argv.index('--')+1:];out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=target)
rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
body=max((o for o in bpy.context.scene.objects if o.type=='MESH'),key=lambda o:len(o.data.vertices))
keep=[o for o in bpy.context.scene.objects if o.type=='MESH' and (o==body or 'eye' in o.name.lower())]+[rig]
for t in rig.animation_data.nla_tracks:t.mute=True
rig.animation_data.action=None
rig.data.pose_position='REST';bpy.context.view_layer.update()
rest=np.array([tuple(body.matrix_world@v.co) for v in body.data.vertices])
keys=len(body.data.shape_keys.key_blocks)
old_names={g.index:g.name for g in body.vertex_groups}
old_weights=[{old_names[g.group]:g.weight for g in v.groups if g.weight>1e-7} for v in body.data.vertices]
old_bones={b.name:b.matrix_local.copy() for b in rig.data.bones}
# Keep V8 actions, not recompute the main locomotion.
names=('Idle_Loop','Walk_Loop','Jog_Fwd_Loop')
def select_actions(prefix):
 result={}
 for n in names:
  p=prefix+n
  matches=[a for a in bpy.data.actions if a.name==p or a.name.startswith(p+'_') or a.name.startswith(p+'.')]
  assert len(matches)==1,(p,[a.name for a in bpy.data.actions])
  result[n]=matches[0]
 return result
dst_actions=select_actions('V8_')
for t in list(rig.animation_data.nla_tracks):rig.animation_data.nla_tracks.remove(t)
bpy.ops.import_scene.gltf(filepath=source)
src=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE' and o!=rig)
src_objs=set(bpy.context.scene.objects)-set(keep)
src_actions=select_actions('')
src.animation_data_create()
for t in src.animation_data.nla_tracks:t.mute=True
# Finger centerlines sampled against actual V8 mesh front, side and palm projections.
# 4 points = MCP, PIP, DIP, tip. Thumb starts at CMC.
fingers={
 'thumb':[(.367,-.058,.865),(.361,-.100,.839),(.365,-.125,.824),(.367,-.143,.814)],
 'index':[(.401,-.111,.800),(.417,-.127,.776),(.420,-.135,.760),(.420,-.137,.747)],
 'middle':[(.409,-.087,.795),(.426,-.108,.762),(.429,-.111,.738),(.430,-.109,.721)],
 'ring':[(.411,-.061,.793),(.427,-.080,.756),(.430,-.081,.736),(.429,-.080,.719)],
 'pinky':[(.407,-.035,.795),(.416,-.031,.767),(.420,-.030,.746),(.418,-.030,.734)]
}
# Affine registration of male hand landmarks to the female hand surface.
hand_affine=np.array([[.89598194,.00448437,-.11381913,.11425755],[.36581538,.66642736,.26640253,-.37103414],[-.12240402,.03988573,.89969738,.1070973]])
fingers={k:[tuple(hand_affine@np.r_[p,1.]) for p in v] for k,v in fingers.items()}
def frame(axis,dorsal):
 y=axis.normalized();z=dorsal-y*dorsal.dot(y);z.normalize();x=y.cross(z).normalized();z=x.cross(y).normalized()
 return Matrix((x,y,z)).transposed().to_quaternion()
frames={};finger_names=[]
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True);bpy.context.view_layer.objects.active=rig;bpy.ops.object.mode_set(mode='EDIT')
for side,sign in [('l',1),('r',-1)]:
 pp={k:[Vector((sign*x,y,z)) for x,y,z in v] for k,v in fingers.items()}
 def sp(k,j):return src.data.bones[f'{k}_{j:02d}_{side}'].head_local
 sh=src.data.bones['hand_'+side].head_local
 th=rig.data.edit_bones['hand_'+side].head.copy()
 sa=sp('middle',1)-sh;ta=pp['middle'][0]-th
 sz=sign*sa.cross(sp('pinky',1)-sp('index',1)).normalized()
 tz=sign*ta.cross(pp['pinky'][0]-pp['index'][0]).normalized()
 frames['hand_'+side]=(frame(sa,sz),frame(ta,tz))
 for digit,points in pp.items():
  parent=rig.data.edit_bones['hand_'+side]
  for j in range(3):
   n=f'{digit}_{j+1:02d}_{side}'
   b=rig.data.edit_bones.new(n);b.head=points[j];b.tail=points[j+1];b.parent=parent;b.use_deform=True;b.align_roll(tz);parent=b
   sb=src.data.bones[n]
   sc=src.data.bones[f'{digit}_{j+2:02d}_{side}' if j<2 else f'{digit}_04_leaf_{side}'].head_local
   frames[n]=(frame(sc-sb.head_local,sz),frame(b.tail-b.head,tz))
   finger_names.append(n)
  n=f'{digit}_04_leaf_{side}';b=rig.data.edit_bones.new(n);b.head=points[-1];b.tail=points[-1]+(points[-1]-points[-2])*.5;b.parent=parent;b.use_deform=False
 # non-deforming toe endpoints, matching reference hierarchy
 n='ball_leaf_'+side;b=rig.data.edit_bones.new(n);parent=rig.data.edit_bones['ball_'+side];b.head=parent.tail;b.tail=b.head+(parent.tail-parent.head)*.5;b.parent=parent;b.use_deform=False
bpy.ops.object.mode_set(mode='OBJECT')
assert all(max(abs(b.matrix_local[i][j]-old_bones[b.name][i][j]) for i in range(4) for j in range(4))<1e-6 for b in rig.data.bones if b.name in old_bones)
assert len(rig.data.bones)==65
# Weld donor only; use auto weights for finger segmentation, keep all nonhand weights.
donor=body.copy();donor.data=body.data.copy();bpy.context.collection.objects.link(donor);world=body.matrix_world.copy();donor.parent=None;donor.matrix_world=world
for m in list(donor.modifiers):donor.modifiers.remove(m)
donor.vertex_groups.clear();donor.shape_key_clear()
bm=bmesh.new();bm.from_mesh(donor.data);bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1.7e-6);bm.to_mesh(donor.data);bm.free();donor.data.update()
bpy.ops.object.select_all(action='DESELECT');donor.select_set(True);rig.select_set(True);bpy.context.view_layer.objects.active=rig;bpy.ops.object.parent_set(type='ARMATURE_AUTO')
kd=KDTree(len(donor.data.vertices))
for v in donor.data.vertices:kd.insert(donor.matrix_world@v.co,v.index)
kd.balance()
dn={g.index:g.name for g in donor.vertex_groups}
groups={n:body.vertex_groups.get(n) or body.vertex_groups.new(name=n) for n in finger_names}
changed=0
for v in body.data.vertices:
 p=world@v.co;side='l' if p.x>0 else 'r';hand='hand_'+side
 if abs(p.x)<.29 or p.z>.89:continue
 hand_w=old_weights[v.index].get(hand,0)
 if hand_w<1e-6:continue
 _,idx,dist=kd.find(p);assert dist<2e-5
 w={dn[g.group]:g.weight for g in donor.data.vertices[idx].groups if g.weight>1e-7 and (dn[g.group]==hand or dn[g.group] in finger_names and dn[g.group].endswith('_'+side))}
 if not w:continue
 # Gradually restrict new influences to palm and fingers; keep wrist blend unchanged.
 alpha=max(0,min(1,(.86-p.z)/.035))
 s=sum(w.values())
 new={n:hand_w*alpha*k/s for n,k in w.items() if n!=hand}
 rem=hand_w-sum(new.values())
 # glTF top-four limit: preserve original nonhand influences; only spend available slots.
 slots=max(0,4-len([n for n,k in old_weights[v.index].items() if n!=hand and k>1e-7])-1)
 new=dict(sorted(new.items(),key=lambda kv:-kv[1])[:slots])
 rem=hand_w-sum(new.values())
 if not new:continue
 body.vertex_groups[hand].add([v.index],rem,'REPLACE')
 for n,k in new.items():groups[n].add([v.index],k,'REPLACE')
 changed+=1
bpy.data.objects.remove(donor,do_unlink=True)
# Verify nonhand weights and geometry unchanged.
for v in body.data.vertices:
 w={body.vertex_groups[g.group].name:g.weight for g in v.groups if g.weight>1e-7}
 assert all(abs(w.get(n,0)-k)<1e-6 for n,k in old_weights[v.index].items() if n not in ('hand_l','hand_r'))
 assert abs(sum(w.values())-sum(old_weights[v.index].values()))<1e-5
assert changed>100
rig.data.pose_position='POSE'
def sample():
 ev=body.evaluated_get(bpy.context.evaluated_depsgraph_get());m=ev.to_mesh();p=np.array([tuple(ev.matrix_world@v.co) for v in m.vertices]);ev.to_mesh_clear();return p
rig.animation_data.action=None
for b in rig.pose.bones:b.matrix_basis.identity()
bpy.context.view_layer.update();assert np.max(abs(sample()-rest))<1e-5
assert len(body.data.shape_keys.key_blocks)==keys
edge=np.array([tuple(e.vertices) for e in body.data.edges]);d=np.linalg.norm(rest[edge[:,0]]-rest[edge[:,1]],axis=1);valid=d>1.7e-5
hand_edges=valid&(np.abs(rest[edge[:,0],0])>.29)&(rest[edge[:,0],2]<.89)&(np.abs(rest[edge[:,1],0])>.29)&(rest[edge[:,1],2]<.89)
def metrics(p):
 r=np.linalg.norm(p[edge[:,0]]-p[edge[:,1]],axis=1)[hand_edges]/d[hand_edges]
 return [float(np.percentile(r,99)),float(r.max()),int((r>2).sum())]
def set_action(obj,a):
 obj.animation_data.action=a
 if hasattr(a,'slots') and len(a.slots):obj.animation_data.action_slot=a.slots[0]
report={'status':'HOLD','bones':len(rig.data.bones),'deforming_finger_bones':len(finger_names),'hand_vertices_updated':changed,'body_vertices':len(body.data.vertices),'morph_blocks':keys,'clips':{}}
previews=[]
for name in names:
 act=dst_actions[name];sact=src_actions[name]
 set_action(rig,act);set_action(src,sact)
 lo,hi=act.frame_range;slo,shi=sact.frame_range
 previous={};rows=[];old=[];angles=[]
 # Sample unmodified existing V8 action first.
 for f in range(int(lo),int(hi)+1,4):
  bpy.context.scene.frame_set(f)
  for n in finger_names:rig.pose.bones[n].matrix_basis.identity()
  bpy.context.view_layer.update();old.append(metrics(sample()))
 for f in range(int(lo),int(hi)+1):
  # Both inputs are baked in seconds by the importer (matching FPS).
  sf=min(slo+(f-lo)*(shi-slo)/max(hi-lo,1),shi)
  bpy.context.scene.frame_set(int(sf),subframe=sf-int(sf))
  # Main body V8 joint poses are sampled at original frame; source fractional mismatch at endpoint only.
  # Set source independently by evaluating at the same frame, matching source duration.
  for side in ('l','r'):
   n='hand_'+side;sb=src.pose.bones[n];db=rig.pose.bones[n]
   fs,ft=frames[n];sr=sb.bone.matrix_local.to_quaternion();sp=sb.matrix.to_quaternion();dr=db.bone.matrix_local.to_quaternion()
   desired=sp@sr.inverted()@fs@ft.inverted()@dr
   parent=db.parent.matrix.to_quaternion();local=(db.parent.bone.matrix_local.inverted()@db.bone.matrix_local).to_quaternion()
   q=local.inverted()@parent.inverted()@desired
   if n in previous and q.dot(previous[n])<0:q.negate()
   previous[n]=q.copy();db.rotation_mode='QUATERNION';db.rotation_quaternion=q;db.keyframe_insert(data_path='rotation_quaternion',frame=f)
  for n in finger_names:
   sb=src.pose.bones[n];db=rig.pose.bones[n];fs,ft=frames[n]
   sr=sb.bone.matrix_local.to_quaternion();dr=db.bone.matrix_local.to_quaternion()
   c=sr.inverted()@fs@ft.inverted()@dr
   q=c.inverted()@sb.matrix_basis.to_quaternion()@c
   if n in previous and q.dot(previous[n])<0:q.negate()
   previous[n]=q.copy();db.rotation_mode='QUATERNION';db.rotation_quaternion=q;db.keyframe_insert(data_path='rotation_quaternion',frame=f)
   angles.append(math.degrees(q.angle if q.angle<=math.pi else 2*math.pi-q.angle))
  bpy.context.view_layer.update()
  if f%4==0:
   p=sample();rows.append(metrics(p))
   if f in (0,int(hi)//2//4*4):previews.append((name+str(f),p))
 rig.animation_data.action=None
 act.name='V8_2_'+name
 t=rig.animation_data.nla_tracks.new();t.name=act.name;t.strips.new(act.name,int(lo),act);t.mute=True
 report['clips'][name]={'baseline_hand_p99_max':max(x[0] for x in old),'hand_p99_max':max(x[0] for x in rows),'hand_worst_edge':max(x[1] for x in rows),'hand_edges_over_2x_max':max(x[2] for x in rows),'max_finger_rotation_deg':max(angles)}
for o in src_objs:
 if o.name in bpy.data.objects:bpy.data.objects.remove(o,do_unlink=True)
for a in src_actions.values():bpy.data.actions.remove(a)
for t in rig.animation_data.nla_tracks:t.mute=False
bpy.context.scene.frame_set(0)
bpy.ops.object.select_all(action='DESELECT')
for o in keep:o.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(out/'V8_2_HandsPreview.glb'),export_format='GLB',use_selection=True,export_animation_mode='NLA_TRACKS')
(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
np.savez(out/'preview_points.npz',**dict(previews))
