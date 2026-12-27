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
def generate(label, gender, muscle, weight, height_param):
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    params = TargetService.get_default_macro_info_dict()
    params.update(gender=gender, age=0.5, muscle=muscle, weight=weight, height=height_param)
    body = HumanService.create_human(macro_detail_dict=params)
    # Anatomical morphs from the pinned MPFB target library.
    common = {"torso/torso-muscle-dorsi-incr": 0.22,
              "torso/torso-scale-depth-incr": 0.12,
              "head/head-back-scale-depth-incr": 0.08}
    specific = ({"buttocks/buttocks-volume-incr": 0.24,
                 "hip/hip-scale-depth-incr": 0.16,
                 "hip/hip-scale-horiz-incr": 0.10}
                if label == "female" else
                {"torso/torso-vshape-incr": 0.20,
                 "torso/measure-shoulder-dist-incr": 0.15,
                 "chin/chin-width-incr": 0.12,
                 "buttocks/buttocks-volume-incr": 0.12})
    # Symmetric facial anatomy; keep all morphs editable in the master.
    face = {"nose/nose-scale-depth-incr": 0.10,
            "mouth/mouth-upperlip-volume-incr": 0.09,
            "mouth/mouth-lowerlip-volume-incr": 0.08,
            "chin/chin-prominent-incr": 0.10}
    for side in ("l", "r"):
        face[f"cheek/{side}-cheek-bones-incr"] = 0.16 if label == "female" else 0.12
        face[f"eyes/{side}-eye-scale-incr"] = 0.10 if label == "female" else 0.04
        face[f"eyes/{side}-eye-bag-decr"] = 0.12
    # Adult garment-fit proportions: fuller silhouettes without added topology.
    fit = {"torso/torso-scale-depth-incr": 0.22,
           "torso/torso-muscle-dorsi-incr": 0.30}
    if label == "female":
        fit.update({"breast/breast-point-decr": 0.65,
                    "torso/measure-bust-circ-incr": 0.25,
                    "buttocks/buttocks-volume-incr": 0.36,
                    "hip/hip-scale-depth-incr": 0.24})
    else:
        fit.update({"torso/torso-muscle-pectoral-incr": 0.14,
                    "torso/measure-shoulder-dist-incr": 0.24})
    for side in ("l", "r"):
        for region, limb in (("arms","upperarm"),("arms","lowerarm"),("legs","upperleg"),("legs","lowerleg")):
            kind = "fat" if label == "female" else "muscle"
            fit[f"{region}/{side}-{limb}-{kind}-incr"] = 0.12 if label == "female" else 0.10
    morphs = {**common, **specific, **face, **fit}
    # Neutral base, not a fitness preset. Preserve editable topology.
    morphs["torso/torso-muscle-dorsi-incr"] = 0.18
    morphs["torso/torso-scale-depth-incr"] = 0.16
    for target, weight_value in morphs.items():
        path = os.path.join(dest, "data", "targets", target + ".target.gz")
        assert os.path.isfile(path), path
        TargetService.load_target(body, path, weight=weight_value)
    # Local surface relaxation on evaluated anatomical targets, before rigging.
    # Use mesh adjacency and a bounded torso mask; preserve vertex IDs and weights.
    bpy.context.view_layer.update()
    keys = body.data.shape_keys
    basis = keys.reference_key
    coords = [v.co.copy() for v in basis.data]
    for key in keys.key_blocks:
        if key == basis or key.mute or not key.value:
            continue
        ref = key.relative_key
        for i, v in enumerate(key.data):
            coords[i] += (v.co - ref.data[i].co) * key.value
    lo = min(v.z for v in coords)
    hi = max(v.z for v in coords)
    h = hi-lo
    assert h > 0
    neighbors = [set() for _ in coords]
    for edge in body.data.edges:
        a,b = edge.vertices
        neighbors[a].add(b)
        neighbors[b].add(a)
    original = [v.copy() for v in coords]
    def bell(t, center, width):
        return math.exp(-((t-center)/width)**2)
    masks = []
    for v in original:
        z = (v.z-lo)/h
        x = abs(v.x)/h
        masks.append(bell(z,0.70,0.12)*bell(x,0.07,0.12))
    for _ in range(5):
        nxt = [v.copy() for v in coords]
        for i, adj in enumerate(neighbors):
            if len(adj) < 3 or masks[i] < 0.05:
                continue
            avg = sum((coords[j] for j in adj), Vector()) / len(adj)
            nxt[i] += (avg-coords[i])*0.28*masks[i]
        coords = nxt
    # Add broad anatomical surface contours, independent of the smoothing pass.
    # Infer front direction from the nose region rather than assuming mesh orientation.
    head = [v for v in original if 0.89 < (v.z-lo)/h < 0.96 and abs(v.x)/h < 0.035]
    mid_y = sum(v.y for v in original)/len(original)
    front = -1.0 if head and sum(v.y-mid_y for v in head)<0 else 1.0
    for i,v in enumerate(original):
        z = (v.z-lo)/h
        x = abs(v.x)/h
        depth = (v.y-mid_y)*front/h
        back = max(0.0,min(1.0,-depth/0.045))
        forward = max(0.0,min(1.0,depth/0.045))
        # Broad scapular and ribcage contours for a neutral adult garment base.
        shoulder = bell(z,0.77,0.065)*bell(x,0.075,0.045)
        ribs = bell(z,0.67,0.09)*bell(x,0.075,0.06)
        spine = bell(z,0.71,0.11)*bell(x,0.0,0.018)
        coords[i].y += front*h*(0.004*forward*ribs - back*(0.009*shoulder+0.004*ribs-0.003*spine))
    sculpt = body.shape_key_add(name="HRLX_LocalSurfaceRefinement", from_mix=False)
    for i, v in enumerate(sculpt.data):
        v.co = basis.data[i].co + coords[i]-original[i]
    sculpt.value = 1.0
    distances = [(a-b).length/h for a,b in zip(coords,original)]
    sculpt_metrics = {"max_relative_displacement":max(distances), "mean_relative_displacement":sum(distances)/len(distances), "vertices_over_0_1_percent_height":sum(d>0.001 for d in distances)}
    assert all(math.isfinite(d) for d in distances)
    assert max(distances)<0.04, "Unexpected surface displacement"
    print("LOCAL_SCULPT", label, sculpt_metrics)
    body.name = "HRLX_BaseHuman"
    bpy.context.view_layer.objects.active = body
    body.select_set(True)
    # Preserve the editable MPFB source, then bake evaluated geometry for export.
    os.makedirs(os.path.join("output", label), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(os.path.join("output", label, "editable.blend")))
    # Export a separate skinned candidate before static mesh baking.
    rig = HumanService.add_builtin_rig(body, "game_engine")
    assert rig.type == 'ARMATURE' and len(rig.data.bones) > 0
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action='DESELECT')
    body.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = body
    rig_path = os.path.abspath(os.path.join("output", label, "rigged.glb"))
    bpy.ops.export_scene.gltf(filepath=rig_path, export_format='GLB', use_selection=True, export_skins=True)
    # Inspect the GLB JSON chunk for actual skin and joint attributes.
    import struct
    with open(rig_path, "rb") as stream:
        magic, version, total, length, kind = struct.unpack("<4sIIII", stream.read(20))
        assert magic == b"glTF" and version == 2 and kind == 0x4E4F534A
        gltf = json.loads(stream.read(length))
    assert gltf.get("skins"), "Missing exported skin"
    assert any("JOINTS_0" in p["attributes"] and "WEIGHTS_0" in p["attributes"] for m in gltf["meshes"] for p in m["primitives"]), "Missing vertex weights"
    rig_report = {"bones":len(rig.data.bones), "joints":len(gltf["skins"][0]["joints"]), "bytes":os.path.getsize(rig_path)}
    with open(os.path.join("output", label, "rig-report.json"), "w") as f:
        json.dump(rig_report, f, indent=2)
    print("RIG_VALIDATED", label, rig_report)
    # Keep the existing static pipeline separate from the experimental rig.
    world_matrix = body.matrix_world.copy()
    body.parent = None
    body.matrix_world = world_matrix
    for modifier in list(body.modifiers):
        if modifier.type == 'ARMATURE':
            body.modifiers.remove(modifier)
    bpy.data.objects.remove(rig, do_unlink=True)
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
    mat.diffuse_color = (0.52, 0.39, 0.30, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Roughness"].default_value = 0.72
    shader.inputs["Subsurface Weight"].default_value = 0.06
    body.data.materials.clear()
    body.data.materials.append(mat)
    for p in body.data.polygons:
        p.use_smooth = True
    out = os.path.abspath(os.path.join("output", label))
    os.makedirs(out, exist_ok=True)
    # Separate high-detail sculpt master; runtime topology remains unchanged.
    master = body.copy()
    master.data = body.data.copy()
    bpy.context.collection.objects.link(master)
    master.name = "HRLX_HighDetailMaster"
    bpy.ops.object.select_all(action='DESELECT')
    master.select_set(True)
    bpy.context.view_layer.objects.active = master
    sub = master.modifiers.new("Sculpt surface subdivision", 'SUBSURF')
    sub.subdivision_type = 'CATMULL_CLARK'
    sub.levels = 2
    bpy.ops.object.modifier_apply(modifier=sub.name)
    # Refine the subdivided surface with a bounded, local relaxation pass.
    smooth = master.modifiers.new("High resolution surface relaxation", 'SMOOTH')
    smooth.factor = 0.35
    smooth.iterations = 3
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    master.data.calc_loop_triangles()
    high_triangles = len(master.data.loop_triangles)
    assert high_triangles > len(body.data.polygons)*4
    bpy.ops.wm.save_as_mainfile(filepath=out+"/sculpt-master.blend")
    bpy.ops.export_scene.gltf(filepath=out+"/high-detail.glb", export_format="GLB", use_selection=True)
    assert os.path.getsize(out+"/high-detail.glb") > 10000
    # Bake tangent-space normals from the high-resolution source onto the base.
    bpy.context.view_layer.objects.active = body
    assert body.data.uv_layers.active is not None, "Base mesh requires UVs"
    image = bpy.data.images.new(label+"_normal", width=1024, height=1024, alpha=False)
    image.colorspace_settings.name = 'Non-Color'
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    mat.node_tree.nodes.active = tex
    bpy.ops.object.select_all(action='DESELECT')
    master.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 16
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = float(body.dimensions.z)*0.008
    scene.render.bake.max_ray_distance = float(body.dimensions.z)*0.025
    scene.render.bake.margin = 8
    bpy.ops.object.bake(type='NORMAL', normal_space='TANGENT')
    image.filepath_raw = out+"/normal.png"
    image.file_format = 'PNG'
    image.save()
    image.pack()
    normal = mat.node_tree.nodes.new("ShaderNodeNormalMap")
    mat.node_tree.links.new(tex.outputs["Color"], normal.inputs["Color"])
    mat.node_tree.links.new(normal.outputs["Normal"], shader.inputs["Normal"])
    assert os.path.getsize(out+"/normal.png") > 1000
    # Preserve the high-detail source separately, without inflating runtime GLBs.
    bpy.data.objects.remove(master, do_unlink=True)
    bpy.context.view_layer.objects.active = body
    body.select_set(True)
    bpy.ops.wm.save_as_mainfile(filepath=out+"/base.blend")
    bpy.ops.export_scene.gltf(filepath=out+"/base.glb", export_format='GLB', use_selection=True)
    assert os.path.getsize(out+"/base.glb") > 10000
    body.data.calc_loop_triangles()
    assert all(math.isfinite(c) for v in body.data.vertices for c in v.co), "Non-finite vertex"
    assert all(p.area > 1e-12 for p in body.data.polygons), "Degenerate face"
    report = dict(vertices=len(body.data.vertices), triangles=len(body.data.loop_triangles), dimensions=list(body.dimensions), high_detail_triangles=high_triangles, high_detail_bytes=os.path.getsize(out+"/high-detail.glb"), morphs=morphs, sculpt_metrics=sculpt_metrics, glb_bytes=os.path.getsize(out+"/base.glb"))
    with open(out+"/report.json","w") as f: json.dump(report,f,indent=2)
    print("HUMAN_GENERATED", label, report)
    # Render three orthographic views of the actual mesh.
    scene=bpy.context.scene
    scene.render.engine='CYCLES'
    scene.cycles.samples=32
    scene.render.resolution_x=800
    scene.render.resolution_y=1100
    scene.render.resolution_percentage=100
    scene.world.use_nodes=True
    scene.world.node_tree.nodes.get("Background").inputs["Color"].default_value=(0.55,0.55,0.55,1)
    scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value=0.65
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
    cam.data.ortho_scale=height*1.18
    for name, direction in [('front',(0,-1,0)),('side',(1,0,0)),('back',(0,1,0))]:
        cam.location=center+Vector(direction)*height*3
        cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()
        scene.render.filepath=out+'/'+name+'.png'
        bpy.ops.render.render(write_still=True)
    # Export progressively reduced meshes, keeping the master intact.
    for level, ratio in [("lod1", 0.30), ("lod2", 0.10), ("lod3", 0.035)]:
        obj = body.copy()
        obj.data = body.data.copy()
        bpy.context.collection.objects.link(obj)
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        dec = obj.modifiers.new("LOD reduction", 'DECIMATE')
        dec.ratio = ratio
        bpy.ops.object.modifier_apply(modifier=dec.name)
        obj.data.calc_loop_triangles()
        bpy.ops.export_scene.gltf(filepath=out+"/"+level+".glb", export_format='GLB', use_selection=True)
        report[level] = {"triangles":len(obj.data.loop_triangles), "bytes":os.path.getsize(out+"/"+level+".glb")}
        bpy.data.objects.remove(obj, do_unlink=True)
    with open(out+"/report.json","w") as f: json.dump(report,f,indent=2)
    # Oblique views expose silhouette issues hidden by orthographic front/back.
    for name, direction in [("rear_threequarter",(1,1,0.15)), ("front_threequarter",(1,-1,0.10))]:
        cam.location=center+Vector(direction).normalized()*height*3
        cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()
        scene.render.filepath=out+'/'+name+'.png'
        bpy.ops.render.render(write_still=True)
    # Face detail for internal review
    cam.location=center+Vector((0,-1,0))*height*3+Vector((0,0,height*0.40))
    face=center+Vector((0,0,height*0.40))
    cam.rotation_euler=(face-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.data.ortho_scale=height*0.24
    scene.render.filepath=out+'/face.png'
    bpy.ops.render.render(write_still=True)

# MPFB macro endpoints: 0 and 1. Both exported independently.
generate('female', 0.0, 0.50, 0.56, 0.52)
generate('male', 1.0, 0.60, 0.56, 0.65)
