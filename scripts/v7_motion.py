import bpy,sys,pathlib,json
from mathutils import Quaternion, Vector, Matrix
target,source,out=sys.argv[sys.argv.index('--')+1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=target)
objects=set(bpy.context.scene.objects)
dst=next(o for o in objects if o.type=='ARMATURE')
dst.data.pose_position='POSE'
bpy.ops.import_scene.gltf(filepath=source)
src=next(o for o in bpy.context.scene.objects if o not in objects and o.type=='ARMATURE')
mapping={'pelvis':'pelvis','spine':'spine_01','chest':'spine_03','neck':'neck_01','head':'Head'}
for side in ('L','R'):
    for t,s in [('clavicle','clavicle'),('upper_arm','upperarm'),('forearm','lowerarm'),('hand','hand'),('thigh','thigh'),('shin','calf'),('foot','foot')]:
        mapping[t+'.'+side]=s+'_'+side.lower()
assert all(t in dst.pose.bones and s in src.pose.bones for t,s in mapping.items())
wanted={'Idle_Loop','Walk_Loop','Jog_Fwd_Loop'}
actions=[a for a in bpy.data.actions if a.name in wanted or any(a.name.startswith(n) for n in wanted)]
assert actions,'No matching source actions'
dst.animation_data_clear()
src.animation_data_create(); dst.animation_data_create()
source_height=(src.matrix_world@src.data.bones['Head'].head_local-src.matrix_world@src.data.bones['foot_l'].head_local).length
target_height=(dst.matrix_world@dst.data.bones['head'].head_local-dst.matrix_world@dst.data.bones['foot.L'].head_local).length
ratio=target_height/source_height
# Anatomical frames use segment direction and common forward axis, independent of bone roll.
def frame(rig,b,child):
    h=rig.matrix_world@b.head_local
    y=((rig.matrix_world@rig.data.bones[child].head_local if child else rig.matrix_world@b.tail_local)-h).normalized()
    f=Vector((0,-1,0)); z=f-y*f.dot(y)
    if z.length<0.1: z=Vector((0,0,1))-y*y.z
    z.normalize();x=y.cross(z).normalized();z=x.cross(y).normalized()
    return Matrix((x,y,z)).transposed().to_quaternion()
children={'pelvis':'spine','spine':'chest','chest':'neck','neck':'head'}
for side in ('L','R'):
    for x,y in [('clavicle','upper_arm'),('upper_arm','forearm'),('forearm','hand'),('thigh','shin'),('shin','foot')]:children[x+'.'+side]=y+'.'+side
align={}
for t,s in mapping.items():
    child=children.get(t)
    if child:align[t]=frame(src,src.data.bones[s],mapping[child])@frame(dst,dst.data.bones[t],child).inverted()
    else:align[t]=Quaternion()
for tr in list(src.animation_data.nla_tracks): tr.mute=True
for tr in list(dst.animation_data.nla_tracks): dst.animation_data.nla_tracks.remove(tr)
report=[]
for act in actions:
    src.animation_data.action=act
    if len(act.slots):src.animation_data.action_slot=act.slots[0]
    new=bpy.data.actions.new('V7_'+act.name)
    dst.animation_data.action=new
    for tr in dst.animation_data.nla_tracks:tr.mute=True
    for f in range(int(act.frame_range[0]),int(act.frame_range[1])+1):
        bpy.context.scene.frame_set(f)
        for b in dst.pose.bones: b.matrix_basis.identity()
        bpy.context.view_layer.update()
        for t,s in sorted(mapping.items(),key=lambda kv:len(dst.pose.bones[kv[0]].parent_recursive)):
            sb=src.pose.bones[s]; db=dst.pose.bones[t]
            sr=(src.matrix_world@sb.bone.matrix_local).to_quaternion()
            sp=(src.matrix_world@sb.matrix).to_quaternion()
            dr=(dst.matrix_world@db.bone.matrix_local).to_quaternion()
            desired=sp@sr.inverted()@align[t]@dr
            if t=='pelvis':
                delta=(src.matrix_world@sb.matrix).translation-(src.matrix_world@sb.bone.matrix_local).translation
                db.location=(dst.matrix_world@db.bone.matrix_local).to_3x3().inverted()@(delta*ratio)
                db.keyframe_insert(data_path='location',frame=f)
            parent=(dst.matrix_world@db.parent.matrix).to_quaternion() if db.parent else dst.matrix_world.to_quaternion()
            rest=(db.parent.bone.matrix_local.inverted()@db.bone.matrix_local).to_quaternion() if db.parent else db.bone.matrix_local.to_quaternion()
            db.rotation_mode='QUATERNION'; db.rotation_quaternion=rest.inverted()@parent.inverted()@desired
            db.keyframe_insert(data_path='rotation_quaternion',frame=f)
            bpy.context.view_layer.update()
    dst.animation_data.action=None
    tr=dst.animation_data.nla_tracks.new(); tr.name=new.name; tr.strips.new(new.name,int(new.frame_range[0]),new)
    tr.mute=True
    report.append(new.name)
assert len(report)==3,report
for tr in dst.animation_data.nla_tracks:tr.mute=False
for o in list(bpy.context.scene.objects):
    if o not in objects: bpy.data.objects.remove(o,do_unlink=True)
bpy.ops.object.select_all(action='DESELECT')
for o in objects: o.select_set(True)
p=pathlib.Path(out);p.mkdir(exist_ok=True)
bpy.ops.export_scene.gltf(filepath=str(p/'V7_1_MotionPreview.glb'),export_format='GLB',use_selection=True,export_animation_mode='NLA_TRACKS')
(p/'report.json').write_text(json.dumps({'status':'HOLD','clips':report,'mapped_bones':mapping,'root_translation':True,'visual_tested':False,'clothing_fit':'none'},indent=2))
