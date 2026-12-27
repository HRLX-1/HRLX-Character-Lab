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
        fit.update({"breast/breast-point-decr": 0.82,
                    "torso/measure-bust-circ-incr": 0.40,
                    "buttocks/buttocks-volume-incr": 0.48,
                    "hip/hip-scale-depth-incr": 0.30})
    else:
        fit.update({"torso/torso-muscle-pectoral-incr": 0.32,
                    "torso/measure-shoulder-dist-incr": 0.38})
    for side in ("l", "r"):
        for region, limb in (("arms","upperarm"),("arms","lowerarm"),("legs","upperleg"),("legs","lowerleg")):
            kind = "fat" if label == "female" else "muscle"
            fit[f"{region}/{side}-{limb}-{kind}-incr"] = 0.12 if label == "female" else 0.28
    morphs = {**common, **specific, **face, **fit}
    # Neutral base, not a fitness preset. Preserve editable topology.
    morphs["torso/torso-muscle-dorsi-incr"] = 0.18 if label == "female" else 0.38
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
    # Sculpt only the main connected skin surface; exclude separate helper meshes.
    neighbors = [set() for _ in coords]
    for edge in body.data.edges:
        a,b = edge.vertices
        neighbors[a].add(b)
        neighbors[b].add(a)
    pending = set(range(len(coords)))
    components = []
    while pending:
        seed = pending.pop()
        component, stack = {seed}, [seed]
        while stack:
            i = stack.pop()
            for j in neighbors[i]:
                if j in pending:
                    pending.remove(j)
                    component.add(j)
                    stack.append(j)
        components.append(component)
    skin = max(components, key=len)
    assert len(skin) > 3000
    original = [v.copy() for v in coords]
    lo = min(original[i].z for i in skin)
    hi = max(original[i].z for i in skin)
    h = hi-lo
    assert h > 0
    def bell(t, center, width):
        return math.exp(-((t-center)/width)**2)
    def smoothstep(x):
        x = max(0.0,min(1.0,x))
        return x*x*(3-2*x)
    def median(values):
        ordered = sorted(values)
        return ordered[len(ordered)//2]
    torso = [original[i] for i in skin
             if 0.53 < (original[i].z-lo)/h < 0.79 and abs(original[i].x)/h < 0.085]
    assert torso
    mid_y = median([v.y for v in torso])
    # The MPFB front camera is -Y; use the facial protrusion to verify orientation.
    head = [original[i] for i in skin
            if 0.89 < (original[i].z-lo)/h < 0.96 and abs(original[i].x)/h < 0.025]
    front = -1.0 if not head or median([v.y for v in head]) < mid_y else 1.0
    masks = [0.0]*len(coords)
    for i in skin:
        v = original[i]
        z = (v.z-lo)/h
        x = abs(v.x)/h
        # Region falloffs protect arm sockets, waist seams, hands, and face.
        torso_mask = bell(z,0.70,0.13)*bell(x,0.065,0.084)
        pelvis_mask = bell(z,0.51,0.075)*bell(x,0.055,0.075)
        masks[i] = max(torso_mask,pelvis_mask)*smoothstep((0.16-x)/0.045)
    # Alternating Laplacian steps reduce angular transitions without the
    # systematic volume shrinkage of repeated positive-only smoothing.
    for _ in range(6):
        for factor in (0.42,-0.44):
            nxt = [v.copy() for v in coords]
            for i in skin:
                adj = neighbors[i]
                if len(adj) < 3 or masks[i] < 0.025:
                    continue
                avg = sum((coords[j] for j in adj), Vector()) / len(adj)
                nxt[i] += (avg-coords[i])*factor*masks[i]
            coords = nxt
    # Broad, overlapping contours improve the neutral garment-fit silhouette.
    # Preserve continuous geometry and existing vertex IDs.
    for i in skin:
        v = original[i]
        z = (v.z-lo)/h
        x = abs(v.x)/h
        depth = (v.y-mid_y)*front/h
        back = smoothstep(-depth/0.045)
        forward = smoothstep(depth/0.045)
        lateral = smoothstep((0.15-x)/0.05)
        shoulder = bell(z,0.775,0.052)*bell(x,0.075,0.048)
        ribs = bell(z,0.675,0.090)*bell(x,0.072,0.060)
        spine = bell(z,0.715,0.105)*bell(x,0.0,0.020)
        upper_torso = bell(z,0.735,0.055)*bell(x,0.059,0.049)
        pelvis = bell(z,0.515,0.065)*bell(x,0.052,0.062)
        # Shaping the thorax and pelvic volume independently helps front,
        # side and three-quarter views, including future clothing fitting.
        thorax = 0.010 if label == "female" else 0.009
        rear_pelvis = 0.009 if label == "female" else 0.006
        if label == "male":
            pec = bell(z,0.765,0.038)*bell(x,0.065,0.046)
            lower_chest = bell(z,0.710,0.030)*bell(x,0.055,0.048)
            delta = forward*(0.013*pec-0.006*lower_chest+0.003*ribs)
        else:
            # Independent female thorax contour: broad upper transition and
            # gradual lower transition, rather than additional global volume.
            upper_transition = bell(z,0.758,0.045)*bell(x,0.060,0.048)
            lower_transition = bell(z,0.700,0.037)*bell(x,0.060,0.050)
            central_transition = bell(z,0.735,0.052)*bell(x,0.018,0.024)
            delta = forward*(0.008*upper_transition+0.006*lower_transition+0.002*central_transition+0.003*ribs)
        delta -= back*(0.012*shoulder+0.005*ribs+rear_pelvis*pelvis-0.002*spine)
        coords[i].y += front*h*delta*lateral
    # Quantify the actual silhouette change, not just the morph values.
    section_metrics = {}
    for name, center in (("upper_torso",0.735),("ribcage",0.675),("pelvis",0.515)):
        ids = [i for i in skin if abs((original[i].z-lo)/h-center)<0.025
               and abs(original[i].x)/h<0.115]
        if ids:
            before = max(original[i].y for i in ids)-min(original[i].y for i in ids)
            after = max(coords[i].y for i in ids)-min(coords[i].y for i in ids)
            section_metrics[name] = {"before_relative_depth":before/h,
                                     "after_relative_depth":after/h,
                                     "delta_relative_depth":(after-before)/h}
    sculpt = body.shape_key_add(name="HRLX_LocalSurfaceRefinement", from_mix=False)
    for i, v in enumerate(sculpt.data):
        v.co = basis.data[i].co + coords[i]-original[i]
    sculpt.value = 1.0
    distances = [(a-b).length/h for a,b in zip(coords,original)]
    sculpt_metrics = {"max_relative_displacement":max(distances), "mean_relative_displacement":sum(distances)/len(distances), "vertices_over_0_1_percent_height":sum(d>0.001 for d in distances)}
    sculpt_metrics.update(main_skin_vertices=len(skin), section_depths=section_metrics, method="regional_taubin_contours_v2")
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
generate('male', 1.0, 0.82, 0.50, 0.65)
