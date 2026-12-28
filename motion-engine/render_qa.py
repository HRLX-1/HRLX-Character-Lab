"""Blender-only independent review frames at source timestamps."""
import bpy,sys,os
from mathutils import Vector
args=sys.argv[sys.argv.index('--')+1:];glb,out=args
bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene;sc.render.fps=24
bpy.ops.import_scene.gltf(filepath=glb)
sc.world=bpy.data.worlds.new('Gray');sc.world.use_nodes=True;sc.world.node_tree.nodes['Background'].inputs[0].default_value=(.14,.14,.14,1);sc.world.node_tree.nodes['Background'].inputs[1].default_value=.7
mat=bpy.data.materials.new('QA neutral clay');mat.use_nodes=True;bs=mat.node_tree.nodes['Principled BSDF'];bs.inputs['Base Color'].default_value=(.52,.59,.67,1);bs.inputs['Roughness'].default_value=.8
for o in sc.objects:
 if o.type=='MESH' and o.name.startswith('GEO-'):o.data.materials.clear();o.data.materials.append(mat)
# framing based on target mesh bound size (no custom model created)
objects=[o for o in sc.objects if o.type=='MESH' and 'body' in o.name and 'eye' not in o.name]
z=max((o.matrix_world@Vector(c)).z for o in objects for c in o.bound_box);height=z
bpy.ops.object.camera_add(location=(height*1.8,-height*3,height*.92));cam=bpy.context.object;cam.rotation_euler=(Vector((0,0,height*.5))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.type='ORTHO';cam.data.ortho_scale=height*1.3;sc.camera=cam
for loc,power,size in [((2,-4,4),350,4),((-3,-1,2.5),180,3),((2,3,3),220,3)]:
 bpy.ops.object.light_add(type='AREA',location=loc);l=bpy.context.object;l.data.energy=power;l.data.size=size;l.rotation_euler=(Vector((0,0,height*.5))-l.location).to_track_quat('-Z','Y').to_euler()
sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.cycles.samples=8;sc.cycles.use_denoising=False;sc.render.resolution_x=440;sc.render.resolution_y=560;sc.render.resolution_percentage=100;sc.render.image_settings.file_format='PNG'
os.makedirs(out,exist_ok=True)
for f in (0,24,48,72,96,120,144,168):
 sc.frame_set(f);sc.render.filepath=os.path.join(out,'%04d.png'%f);bpy.ops.render.render(write_still=True)
