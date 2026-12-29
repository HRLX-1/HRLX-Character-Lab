import bpy,sys,numpy as np,json,pathlib
from mathutils.kdtree import KDTree
out=pathlib.Path(sys.argv[sys.argv.index('--')+1])
bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=str(out/'V8_2_HandsPreview.glb'))
rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE');body=max((o for o in bpy.context.scene.objects if o.type=='MESH'),key=lambda o:len(o.data.vertices))
assert len(rig.data.bones)==65 and len(body.data.shape_keys.key_blocks)==6
for t in rig.animation_data.nla_tracks:t.mute=True
snap=np.load(out/'preview_points.npz');report={}
for a in bpy.data.actions:
 rig.animation_data.action=a
 if hasattr(a,'slots') and len(a.slots):rig.animation_data.action_slot=a.slots[0]
 name=next(n for n in ('Idle_Loop','Walk_Loop','Jog_Fwd_Loop') if a.name.startswith('V8_2_'+n))
 bpy.context.scene.frame_set(0);bpy.context.view_layer.update()
 e=body.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.to_mesh();p=np.array([tuple(e.matrix_world@v.co) for v in m.vertices]);e.to_mesh_clear()
 q=snap[name+'0'];kd=KDTree(len(q))
 for i,x in enumerate(q):kd.insert(x,i)
 kd.balance();err=max(kd.find(x)[2] for x in p)
 assert err<.002,(name,err)
 report[name]={'frame0_surface_max_nearest_m':err}
assert len(report)==3
(out/'reimport_report.json').write_text(json.dumps(report,indent=2))
print(report)
