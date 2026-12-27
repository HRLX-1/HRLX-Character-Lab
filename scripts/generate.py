import bpy, sys, os, json, math
from mathutils import Vector
import shutil, importlib
repo = next(r for r in bpy.context.preferences.extensions.repos if r.module == "user_default")
dest = os.path.join(repo.directory, "mpfb")
shutil.copytree("/tmp/mpfb2/src/mpfb", dest, dirs_exist_ok=True)
import addon_utils
module = "bl_ext." + repo.module + ".mpfb"
addon_utils.modules_refresh()
assert addon_utils.enable(module, default_set=True) is not None, "MPFB enable failed"
HumanService = importlib.import_module(module+".services.humanservice").HumanService
TargetService = importlib.import_module(module+".services.targetservice").TargetService
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
params = TargetService.get_default_macro_info_dict()
params.update(gender=0.0, age=0.5, muscle=0.65, weight=0.45)
body = HumanService.create_human(macro_detail_dict=params)
body.name = "HRLX_BaseHuman"
bpy.context.view_layer.objects.active = body
body.select_set(True)
# Preserve the editable MPFB source, then bake evaluated geometry for export.
os.makedirs("output", exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath("output/editable.blend"))
bpy.context.view_layer.update()
evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
mesh = bpy.data.meshes.new_from_object(evaluated)
baked = bpy.data.objects.new("HRLX_BakedHuman", mesh)
bpy.context.collection.objects.link(baked)
baked.matrix_world = body.matrix_world.copy()
bpy.data.objects.remove(body, do_unlink=True)
body = baked
bpy.context.view_layer.objects.active = body
body.select_set(True)
assert len(body.data.vertices) > 3000
mat = bpy.data.materials.new("Neutral clay")
mat.diffuse_color = (0.45, 0.34, 0.27, 1)
body.data.materials.clear()
body.data.materials.append(mat)
for p in body.data.polygons:
    p.use_smooth = True
out = os.path.abspath("output")
os.makedirs(out, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=out+"/base.blend")
bpy.ops.export_scene.gltf(filepath=out+"/base.glb", export_format='GLB', use_selection=True)
assert os.path.getsize(out+"/base.glb") > 10000
body.data.calc_loop_triangles()
report = dict(vertices=len(body.data.vertices), triangles=len(body.data.loop_triangles), dimensions=list(body.dimensions), glb_bytes=os.path.getsize(out+"/base.glb"))
with open(out+"/report.json","w") as f: json.dump(report,f,indent=2)
print("HUMAN_GENERATED", report)
# Render three orthographic views of the actual mesh.
scene=bpy.context.scene
scene.render.engine='CYCLES'
scene.cycles.samples=16
scene.render.resolution_x=640
scene.render.resolution_y=900
scene.render.resolution_percentage=100
scene.world.color=(0.3,0.3,0.3)
center=sum((body.matrix_world @ Vector(v) for v in body.bound_box),Vector())/8
height=body.dimensions.z
for pos, power in [((3,-4,5),500),((-3,2,4),350)]:
    bpy.ops.object.light_add(type='AREA',location=pos)
    light=bpy.context.object
    light.data.energy=power
    light.data.shape='DISK'
    light.data.size=4
    light.rotation_euler=(center-light.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add()
cam=bpy.context.object
scene.camera=cam
cam.data.type='ORTHO'
cam.data.ortho_scale=height*1.15
for name, direction in [('front',(0,-1,0)),('side',(1,0,0)),('back',(0,1,0))]:
    cam.location=center+Vector(direction)*height*3
    cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()
    scene.render.filepath=out+'/'+name+'.png'
    bpy.ops.render.render(write_still=True)
