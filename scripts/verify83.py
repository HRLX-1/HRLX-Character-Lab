import bpy,sys,pathlib,json
for p in sys.argv[sys.argv.index('--')+1:]:
 bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=p)
 rigs=[o for o in bpy.context.scene.objects if o.type=='ARMATURE'];print('VERIFIED',p,'RIGS',[(o.name,len(o.data.bones)) for o in rigs],'ACTIONS',[(a.name,tuple(a.frame_range)) for a in bpy.data.actions])
 assert len(rigs)==(2 if 'SideBySide' in p else 1)
 assert all(len(o.data.bones)==65 for o in rigs)
 assert len(bpy.data.actions)>=3
