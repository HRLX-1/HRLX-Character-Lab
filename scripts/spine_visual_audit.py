import sys,pathlib,math,bpy
from mathutils import Vector
args=sys.argv[sys.argv.index('--')+1:];out=pathlib.Path(args[0]);out.mkdir(exist_ok=True)
for file in args[1:]:
 bpy.ops.wm.read_factory_settings(use_empty=True)
 bpy.ops.import_scene.gltf(filepath=file)
 scene=bpy.context.scene
 scene.render.engine='BLENDER_WORKBENCH';scene.render.resolution_x=900;scene.render.resolution_y=700;scene.render.resolution_percentage=100
 sh=scene.display.shading;sh.light='STUDIO';sh.color_type='MATERIAL';sh.show_shadows=True;sh.show_cavity=True;sh.background_type='WORLD'
 rigs=[o for o in scene.objects if o.type=='ARMATURE']
 actions=list(bpy.data.actions)
 # Imported NLA tracks are selected by matching clip name on each rig.
 for clip in ['Idle_Loop','Walk_Loop','Jog_Fwd_Loop']:
  ends=[]
  for rig in rigs:
   ad=rig.animation_data
   if not ad:continue
   ad.action=None
   for tr in ad.nla_tracks:
    match=any(clip in st.action.name for st in tr.strips if st.action)
    tr.mute=not match
    if match:ends.extend(st.frame_end for st in tr.strips)
  if not ends:
   raise RuntimeError('No NLA clip '+clip)
  for phase in [0,.25,.5,.75]:
   scene.frame_set(round(max(ends)*phase));bpy.context.view_layer.update()
   # Two cameras: true side and oblique. Frame both bodies using evaluated mesh bounds.
   deps=bpy.context.evaluated_depsgraph_get();pts=[]
   for o in scene.objects:
    if o.type=='MESH':
     ev=o.evaluated_get(deps);pts.extend(ev.matrix_world@Vector(c) for c in ev.bound_box)
   lo=Vector(tuple(min(p[i] for p in pts) for i in range(3)));hi=Vector(tuple(max(p[i] for p in pts) for i in range(3)));center=(lo+hi)/2
   for label,direction in [('side',Vector((1,0,0))),('oblique',Vector((1,-1,0.12)))]:
    camdata=bpy.data.cameras.new(label);cam=bpy.data.objects.new(label,camdata);scene.collection.objects.link(cam);scene.camera=cam
    cam.location=center+direction.normalized()*7;cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler();camdata.type='ORTHO';camdata.ortho_scale=max(hi.z-lo.z,hi.x-lo.x,hi.y-lo.y)*1.35
    scene.render.filepath=str(out/(pathlib.Path(file).stem+'_'+clip+'_'+str(phase)+'_'+label+'.png'));bpy.ops.render.render(write_still=True);bpy.data.objects.remove(cam,do_unlink=True)
