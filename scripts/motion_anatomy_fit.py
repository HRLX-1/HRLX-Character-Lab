import bpy,sys,pathlib,json,math
from mathutils import Vector
target,source,out=sys.argv[sys.argv.index('--')+1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=target)
old=set(bpy.context.scene.objects)
rig=next(o for o in old if o.type=='ARMATURE')
body=max((o for o in old if o.type=='MESH' and any(m.type=='ARMATURE' for m in o.modifiers)),key=lambda o:len(o.data.vertices))
rig.data.pose_position='REST'
bpy.ops.import_scene.gltf(filepath=source)
native=next(o for o in bpy.context.scene.objects if o not in old and o.type=='ARMATURE')
native.data.pose_position='REST'
bpy.context.view_layer.update()
mapping={'pelvis':'pelvis','spine_01':'spine','spine_03':'chest','neck_01':'neck','Head':'head'}
for side in ('L','R'):
    for s,t in [('clavicle','clavicle'),('upperarm','upper_arm'),('lowerarm','forearm'),('hand','hand'),('thigh','thigh'),('calf','shin'),('foot','foot')]:mapping[s+'_'+side.lower()]=t+'.'+side
inv=native.matrix_world.inverted()
anchors={s:inv@rig.matrix_world@rig.data.bones[t].head_local for s,t in mapping.items()}
anchors['spine_02']=anchors['spine_01'].lerp(anchors['spine_03'],.5)
original={b.name:(b.head_local.copy(),b.tail_local.copy(),b.parent.name if b.parent else None) for b in native.data.bones}
bpy.ops.object.select_all(action='DESELECT');native.select_set(True);bpy.context.view_layer.objects.active=native
bpy.ops.object.mode_set(mode='EDIT')
for b in sorted(native.data.edit_bones,key=lambda b:len(b.parent_recursive)):
    h,t,parent=original[b.name]
    dest=anchors.get(b.name)
    if dest is None:dest=h+(native.data.edit_bones[parent].head-original[parent][0]) if parent else h
    b.use_connect=False
    b.head=dest;b.tail=dest+(t-h)
bpy.ops.object.mode_set(mode='OBJECT')
# Preserve rest geometry exactly; regenerate weights rather than reuse failed binding.
world=body.matrix_world.copy();body.parent=None;body.matrix_world=world
for m in list(body.modifiers):
    if m.type=='ARMATURE':body.modifiers.remove(m)
body.vertex_groups.clear()
bpy.ops.object.select_all(action='DESELECT');body.select_set(True);native.select_set(True);bpy.context.view_layer.objects.active=native
bpy.ops.object.parent_set(type='ARMATURE_AUTO')
missing=[v for v in body.data.vertices if not any(g.weight>1e-7 for g in v.groups)]
for v in missing:
    q=native.matrix_world.inverted()@body.matrix_world@v.co
    b=min((b for b in native.data.bones if b.use_deform),key=lambda b:(q-b.head_local).length)
    g=body.vertex_groups.get(b.name) or body.vertex_groups.new(name=b.name);g.add([v.index],1,'REPLACE')
# Source translations encode original rest offsets. Remove non-root translation channels
# in Blender action space, retaining rotational animation and root/pelvis motion.
removed=0
for action in bpy.data.actions:
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in list(bag.fcurves):
                    if fc.data_path.endswith('.location') and not any(('["'+n+'"]') in fc.data_path for n in ('root','pelvis')):
                        bag.fcurves.remove(fc);removed+=1
keep={body,native}
for o in list(bpy.context.scene.objects):
    if o not in keep:bpy.data.objects.remove(o,do_unlink=True)
native.data.pose_position='POSE'
bpy.ops.object.select_all(action='DESELECT')
for o in keep:o.select_set(True)
p=pathlib.Path(out);p.mkdir(exist_ok=True)
bpy.ops.export_scene.gltf(filepath=str(p/'V6_AnatomyRig.glb'),export_format='GLB',use_selection=True,export_animation_mode='ACTIONS')
(p/'report.json').write_text(json.dumps({'status':'HOLD','rest_mesh_coordinates_edited':False,'clothing':False,'fallback_vertices':len(missing),'adjusted_joint_anchors':len(anchors),'removed_nonroot_location_curves':removed,'visual_tested':False,'limitation':'V6 approximate joint landmarks; native bone axes preserved, finger offsets not anatomically fitted'},indent=2))
