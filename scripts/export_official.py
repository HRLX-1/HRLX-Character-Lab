import bpy, os, sys, json, struct, math
from mathutils import Vector
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from wardrobe_export import build_wardrobe
def compact_glb_exact(path):
    # Repack identical buffer-view payloads without changing accessor values.
    import hashlib
    with open(path,"rb") as f:
        original=f.read()
    magic,version,total,jlen,jkind=struct.unpack_from("<4sIIII",original)
    assert magic==b"glTF" and version==2 and total==len(original) and jkind==0x4E4F534A
    doc=json.loads(original[20:20+jlen])
    blen,bkind=struct.unpack_from("<II",original,20+jlen)
    assert bkind==0x004E4942 and len(doc["buffers"])==1
    old=original[28+jlen:28+jlen+blen]
    new=bytearray()
    seen={}
    views=doc["bufferViews"]
    for v in views:
        assert v.get("buffer",0)==0 and not v.get("extensions")
        offset=v.get("byteOffset",0)
        payload=old[offset:offset+v["byteLength"]]
        assert len(payload)==v["byteLength"]
        key=(len(payload),hashlib.sha256(payload).digest())
        dest=seen.get(key)
        if dest is None or new[dest:dest+len(payload)]!=payload:
            new.extend(b"\0"*((-len(new))%4))
            dest=len(new)
            new.extend(payload)
            seen[key]=dest
        v["byteOffset"]=dest
        assert new[dest:dest+len(payload)]==payload
    doc["buffers"][0]["byteLength"]=len(new)
    new.extend(b"\0"*((-len(new))%4))
    js=json.dumps(doc,separators=(",",":"),ensure_ascii=True).encode()
    js+=b" "*((-len(js))%4)
    result=struct.pack("<4sIIII",b"glTF",2,28+len(js)+len(new),len(js),0x4E4F534A)+js+struct.pack("<II",len(new),0x004E4942)+new
    if len(result)<len(original):
        with open(path,"wb") as f: f.write(result)
    return {"before_bytes":len(original),"after_bytes":os.path.getsize(path),"all_buffer_views_byte_identical":True,"geometry_changed":False}

src=sys.argv[sys.argv.index("--")+1]
bpy.ops.wm.open_mainfile(filepath=src)
out=os.path.abspath("official-output")
os.makedirs(out,exist_ok=True)
report={}
game=os.environ.get("HRLX_GAME_BASE")=="1"
for sex in ("male","female"):
    for style in (("realistic",) if game else ("realistic","stylized")):
        name="GEO-body_"+sex+"_"+style
        source=bpy.data.objects[name]
        for level in ((2,) if game else (0,2)):
            bpy.ops.object.select_all(action="DESELECT")
            copies=[]
            for original in [source]+[bpy.data.objects[name+".eye."+side] for side in ("L","R") if name+".eye."+side in bpy.data.objects]:
                obj=original.copy()
                obj.data=original.data.copy()
                bpy.context.scene.collection.objects.link(obj)
                obj.matrix_world=original.matrix_world.copy()
                obj.hide_set(False)
                obj.hide_viewport=False
                for mod in obj.modifiers:
                    if mod.type=="MULTIRES":
                        mod.levels=min(level,mod.total_levels)
                copies.append(obj)
            bpy.context.view_layer.update()
            baked=[]
            for obj in copies:
                ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                mesh=bpy.data.meshes.new_from_object(ev,preserve_all_data_layers=True,depsgraph=bpy.context.evaluated_depsgraph_get())
                b=bpy.data.objects.new(obj.name+"_export",mesh)
                bpy.context.scene.collection.objects.link(b)
                b.matrix_world=obj.matrix_world.copy()
                baked.append(b)
            points=[b.matrix_world@v.co for b in baked for v in b.data.vertices]
            offset=Vector(((min(p.x for p in points)+max(p.x for p in points))/2,(min(p.y for p in points)+max(p.y for p in points))/2,min(p.z for p in points)))
            for b in baked:
                b.location-=offset
                b.select_set(True)
            bpy.context.view_layer.objects.active=baked[0]
            path=os.path.join(out,sex+"-"+style+("-base" if level==0 else "-detail")+".glb")
            if not game: bpy.ops.export_scene.gltf(filepath=path,export_format="GLB",use_selection=True)
            if not game:
                assert os.path.getsize(path)>10000
                report[os.path.basename(path)]={"vertices":sum(len(b.data.vertices) for b in baked),"bytes":os.path.getsize(path)}
                with open(path,"rb") as stream:
                    magic,version,total,length,kind=struct.unpack("<4sIIII",stream.read(20))
                    assert magic==b"glTF" and kind==0x4E4F534A
                    doc=json.loads(stream.read(length))
                report[os.path.basename(path)]["materials"]=doc.get("materials",[])
                report[os.path.basename(path)]["textures"]=len(doc.get("textures",[]))
                report[os.path.basename(path)]["images"]=len(doc.get("images",[]))
            if level==2:
                mat=bpy.data.materials.new("HRLX Neutral Clay")
                mat.diffuse_color=(0.48,0.285,0.205,1)
                mat.use_nodes=True
                shader=mat.node_tree.nodes.get("Principled BSDF")
                shader.inputs["Base Color"].default_value=mat.diffuse_color
                shader.inputs["Roughness"].default_value=0.55
                shader.inputs["Subsurface Weight"].default_value=0.07
                shader.inputs["Specular IOR Level"].default_value=0.32
                shader.inputs["Metallic"].default_value=0.0
                # Portable vertex colors: subtle anatomical color variation,
                # no procedural shader dependency in the GLB viewer.
                color_node=mat.node_tree.nodes.new("ShaderNodeVertexColor")
                color_node.layer_name="HRLX_SkinTone"
                mat.node_tree.links.new(color_node.outputs["Color"],shader.inputs["Base Color"])
                for b in baked:
                    mesh=b.data
                    attr=mesh.color_attributes.new(name="HRLX_SkinTone",type="FLOAT_COLOR",domain="POINT")
                    mesh.color_attributes.active_color=attr
                    pts=[b.matrix_world@v.co for v in mesh.vertices]
                    low=min(p.z for p in pts)
                    height=max(p.z for p in pts)-low
                    for v,p in zip(mesh.vertices,pts):
                        z=(p.z-low)/max(height,1e-6)
                        warmth=0.025*math.exp(-((z-0.91)/0.09)**2)+0.012*math.exp(-((z-0.50)/0.14)**2)
                        variation=0.008*math.sin(p.x*31)*math.sin(p.z*29)
                        attr.data[v.index].color=(0.48+warmth+variation,0.285+variation*0.6,0.205+variation*0.4,1)
                    b.data.materials.clear()
                    b.data.materials.append(mat)
                    for poly in b.data.polygons:
                        poly.material_index=0
                # Rear anatomical refinement on the body only, retaining topology.
                body=baked[0]
                if game:
                    body.data.calc_loop_triangles()
                    report[sex+"-game-topology"]={"body_triangles":len(body.data.loop_triangles),"body_vertices":len(body.data.vertices),"decimation":False}
                mesh=body.data
                mesh.update()
                world=body.matrix_world.copy()
                inverse=world.inverted()
                pts=[world@v.co for v in mesh.vertices]
                low=min(p.z for p in pts)
                h=max(p.z for p in pts)-low
                cx=(min(p.x for p in pts)+max(p.x for p in pts))/2
                # Blender human assets face -Y. Use outward normals to isolate rear.
                normal_matrix=world.to_3x3().inverted().transposed()
                def bell(t,c,w):
                    return math.exp(-((t-c)/w)**2)
                # Snapshot normals before editing: avoid recalculating normals
                # for the entire mesh after every individual vertex write.
                import numpy as np
                count=len(mesh.vertices)
                normals=np.empty(count*3,dtype=np.float32)
                coords=np.empty(count*3,dtype=np.float32)
                mesh.vertices.foreach_get("normal",normals)
                mesh.vertices.foreach_get("co",coords)
                normals=normals.reshape(-1,3)
                coords=coords.reshape(-1,3)
                nm=np.array(normal_matrix)
                wn=normals@nm.T
                wn/=np.maximum(np.linalg.norm(wn,axis=1,keepdims=True),1e-8)
                p=np.array(pts)
                z=(p[:,2]-low)/h
                x=np.abs(p[:,0]-cx)/h
                rear=np.maximum(0,wn[:,1])**2
                def bell(t,c,w):
                    return np.exp(-((t-c)/w)**2)
                scap=bell(z,0.765,0.055)*bell(x,0.062,0.035)
                erector=bell(z,0.66,0.10)*bell(x,0.021,0.014)
                spine=bell(z,0.71,0.11)*bell(x,0.0,0.010)
                lat=bell(z,0.715,0.065)*bell(x,0.087,0.029)
                strength=(1.0 if sex=="male" else 0.65)*(0.65 if style=="stylized" else 1.0)
                delta=h*rear*strength*(0.0035*scap+0.0025*erector+0.0025*lat-0.0015*spine)
                direction=np.array(inverse.to_3x3()@Vector((0,1,0)))
                coords+=delta[:,None]*direction[None,:]
                moved=np.abs(delta)/h
                assert np.isfinite(coords).all()
                mesh.vertices.foreach_set("co",coords.ravel())
                print("Rear refinement:",sex,style,count,"vertices",flush=True)
                mesh.update()
                assert max(moved)<0.009
                report[sex+"-"+style+"-rear-refinement"]={"max_relative_displacement":float(np.max(moved)),"vertices_changed":int(np.count_nonzero(moved>0.0001)),"method":"rear_normal_mask_v1"}
                if game:
                    # Compare the simplified surface against the full-detail reference.
                    from mathutils.bvhtree import BVHTree
                    reference=body.data.copy()
                    reference.calc_loop_triangles()
                    ref_count=len(reference.loop_triangles)
                    ref_tree=BVHTree.FromPolygons([v.co.copy() for v in reference.vertices],[tuple(t.vertices) for t in reference.loop_triangles],all_triangles=True)
                    bpy.ops.object.select_all(action="DESELECT")
                    body.select_set(True)
                    bpy.context.view_layer.objects.active=body
                    # First measured candidate, not a final production limit.
                    target=16500
                    if ref_count>target:
                        dec=body.modifiers.new("Measured realistic surface candidate","DECIMATE")
                        dec.ratio=target/ref_count
                        bpy.ops.object.modifier_apply(modifier=dec.name)
                    body.data.calc_loop_triangles()
                    for poly in body.data.polygons: poly.use_smooth=True
                    reduced_tree=BVHTree.FromPolygons([v.co.copy() for v in body.data.vertices],[tuple(t.vertices) for t in body.data.loop_triangles],all_triangles=True)
                    distances=np.array([reduced_tree.find_nearest(v.co)[3] for v in reference.vertices])
                    reverse=np.array([ref_tree.find_nearest(v.co)[3] for v in body.data.vertices])
                    report[sex+"-game-topology"]={"reference_triangles":ref_count,"body_triangles":len(body.data.loop_triangles),"body_vertices":len(body.data.vertices),"candidate_target":target,"surface_error_relative_height_p99":float(np.percentile(distances,99)/h),"surface_error_relative_height_max":float(distances.max()/h),"reverse_error_relative_height_max":float(reverse.max()/h)}
                    bpy.data.meshes.remove(reference)
                # Experimental humanoid rig, automatic skin weights.
                # Preserve the original static base/detail exports.
                bpy.ops.object.select_all(action="DESELECT")
                bpy.context.view_layer.objects.active=body
                body.select_set(True)
                bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
                arm=bpy.data.armatures.new("HRLX Humanoid")
                rig=bpy.data.objects.new("HRLX Humanoid",arm)
                bpy.context.scene.collection.objects.link(rig)
                bpy.context.view_layer.objects.active=rig
                rig.select_set(True)
                bpy.ops.object.mode_set(mode="EDIT")
                def bone(name,a,b,parent=None):
                    eb=arm.edit_bones.new(name)
                    eb.head=Vector(a)*h
                    eb.tail=Vector(b)*h
                    if parent: eb.parent=arm.edit_bones[parent]
                bone("pelvis",(0,0,.49),(0,0,.56))
                bone("spine",(0,0,.56),(0,0,.68),"pelvis")
                bone("chest",(0,0,.68),(0,0,.79),"spine")
                bone("neck",(0,0,.79),(0,0,.85),"chest")
                bone("head",(0,0,.85),(0,0,.99),"neck")
                for side,sign in (("L",1),("R",-1)):
                    def pt(x,z,y=0): return (sign*x,y,z)
                    bone("clavicle."+side,pt(.02,.78),pt(.105,.78),"chest")
                    bone("upper_arm."+side,pt(.105,.78),pt(.205,.65),"clavicle."+side)
                    bone("forearm."+side,pt(.205,.65),pt(.28,.54),"upper_arm."+side)
                    bone("hand."+side,pt(.28,.54),pt(.32,.49),"forearm."+side)
                    bone("thigh."+side,pt(.055,.49),pt(.065,.27),"pelvis")
                    bone("shin."+side,pt(.065,.27),pt(.065,.045),"thigh."+side)
                    bone("foot."+side,pt(.065,.045),pt(.065,.025,-.075),"shin."+side)
                # Secondary deformation bones for soft-tissue motion.
                for side,sign in (("L",1),("R",-1)):
                    bone("soft_chest."+side,(sign*.047,-.045,.735),(sign*.047,-.085,.735),"chest")
                    bone("soft_hip."+side,(sign*.055,.035,.49),(sign*.055,.075,.49),"pelvis")
                    arm.edit_bones["soft_chest."+side].use_deform=False
                    arm.edit_bones["soft_hip."+side].use_deform=False
                bpy.ops.object.mode_set(mode="OBJECT")
                bpy.ops.object.select_all(action="DESELECT")
                body.select_set(True)
                rig.select_set(True)
                bpy.context.view_layer.objects.active=rig
                bpy.ops.object.parent_set(type="ARMATURE_AUTO")
                # Fill any vertices not covered by heat weighting with nearest bone.
                groups={b.name:body.vertex_groups.get(b.name) or body.vertex_groups.new(name=b.name) for b in arm.bones}
                missing=[v for v in body.data.vertices if not any(g.weight>1e-6 for g in v.groups)]
                # Smooth segment-distance fallback, excluding secondary bones.
                deform=[b for b in arm.bones if b.use_deform]
                for v in missing:
                    distances=[]
                    for b in deform:
                        axis=b.tail_local-b.head_local
                        t=max(0.,min(1.,(v.co-b.head_local).dot(axis)/max(axis.length_squared,1e-12)))
                        d=(v.co-(b.head_local+t*axis)).length
                        distances.append((d,b.name))
                    nearest=sorted(distances)[:4]
                    weights=[1./(d*d+(h*.025)**2)**2 for d,_ in nearest]
                    total=sum(weights)
                    for (_,name),weight in zip(nearest,weights):
                        groups[name].add([v.index],weight/total,"REPLACE")
                # Diffuse weights across mesh adjacency to remove hard seams.
                # Keep topology and geometry intact.
                names=[b.name for b in deform]
                indices={groups[n].index:i for i,n in enumerate(names)}
                n=len(body.data.vertices)
                w=np.zeros((n,len(names)),dtype=np.float32)
                for v in body.data.vertices:
                    for g in v.groups:
                        if g.group in indices: w[v.index,indices[g.group]]=g.weight
                edges=np.empty(len(body.data.edges)*2,dtype=np.int32)
                body.data.edges.foreach_get("vertices",edges)
                edge_u,edge_v=edges.reshape(-1,2).T
                degree=np.bincount(np.r_[edge_u,edge_v],minlength=n).astype(np.float32)[:,None]
                w/=np.maximum(w.sum(axis=1,keepdims=True),1e-12)
                for _ in range(12):
                    accum=np.zeros_like(w)
                    np.add.at(accum,edge_u,w[edge_v])
                    np.add.at(accum,edge_v,w[edge_u])
                    w=np.where(degree>0,.45*w+.55*accum/np.maximum(degree,1),w)
                top=np.argpartition(w,-4,axis=1)[:,-4:]
                kept=np.zeros_like(w)
                np.put_along_axis(kept,top,np.take_along_axis(w,top,axis=1),axis=1)
                kept/=np.maximum(kept.sum(axis=1,keepdims=True),1e-12)
                assert np.isfinite(kept).all()
                assert np.allclose(kept.sum(axis=1),1,atol=1e-5)
                for i,name in enumerate(names):
                    group=groups[name]
                    group.remove(list(range(n)))
                    for j in np.flatnonzero(kept[:,i]>0):
                        group.add([int(j)],float(kept[j,i]),"REPLACE")
                assert all(any(g.weight>1e-6 for g in v.groups) for v in body.data.vertices)
                for b in baked[1:]:
                    b.select_set(True)
                report[sex+"-"+style+"-rig"]={"bones":len(arm.bones),"fallback_vertices":len(missing),"experimental":True}
                # Production raw base: retain secondary skeleton but no tissue influence.
                regional_edges={}
                for name in ("soft_chest.L","soft_chest.R","soft_hip.L","soft_hip.R"):
                    arm.bones[name].use_deform=False
                report[sex+"-"+style+"-tissue-weights"]={"method":"primary_smoothed_weights","secondary_enabled":False}
                # Baked inertial spring preview driven by animated attachment acceleration.
                physics={"schema":"hrlx.secondary-motion.v1","units":"meters","mode":"disabled","driver":"none","enabled":False,"bones":[]}
                for side in ():
                    for region in ("chest","hip"):
                        physics["bones"].append({"bone":"soft_"+region+"."+side,"frequency_hz":3.0 if region=="chest" else 4.0,"damping_ratio":0.65,"max_offset_m":h*(.006 if sex=="female" else .003)})
                with open(os.path.join(out,sex+"-"+style+"-physics.json"),"w") as fp: json.dump(physics,fp,indent=2)
                # In-place diagnostic animation clips, not final locomotion.
                scene=bpy.context.scene
                scene.render.fps=30
                rig.animation_data_create()
                clips=[]
                for clip,frames,leg,arm_swing,knee in ([] if game else [
                    ("Idle",60,0.0,0.0,0.0),
                    ("Walk",30,0.34,0.23,0.55),
                    ("Run",20,0.65,0.48,0.95),
                    ("JointTest",60,0.48,0.55,0.8)]):
                    action=bpy.data.actions.new(clip)
                    rig.animation_data.action=action
                    anchors={n["bone"]:[] for n in physics["bones"]}
                    for frame in range(1,frames+2):
                        phase=2*math.pi*(frame-1)/frames
                        for pb in rig.pose.bones:
                            pb.rotation_mode="XYZ"
                            pb.rotation_euler=(0,0,0)
                        for side,sign in (("L",1),("R",-1)):
                            swing=sign*math.sin(phase)
                            rig.pose.bones["thigh."+side].rotation_euler.x=leg*swing
                            rig.pose.bones["shin."+side].rotation_euler.x=knee*max(0,-swing)
                            rig.pose.bones["foot."+side].rotation_euler.x=-0.15*leg*swing
                            rig.pose.bones["upper_arm."+side].rotation_euler.x=-arm_swing*swing
                            rig.pose.bones["forearm."+side].rotation_euler.x=0.35*arm_swing*(1+swing)
                        rig.pose.bones["chest"].rotation_euler.z=0.035*math.sin(phase)
                        rig.pose.bones["spine"].rotation_euler.x=0.015*math.cos(phase)
                        for spec in physics["bones"]:
                            rig.pose.bones[spec["bone"]].location=(0,0,0)
                        bpy.context.view_layer.update()
                        for spec in physics["bones"]:
                            pb=rig.pose.bones[spec["bone"]]
                            anchors[spec["bone"]].append((pb.head.copy(),pb.matrix.to_3x3().copy()))
                        for pb in rig.pose.bones:
                            pb.keyframe_insert(data_path="rotation_euler",frame=frame,group=pb.name)
                    # Solve in attachment-local coordinates with periodic warmup.
                    # No arbitrary phase-driven displacement; static anchors stay still.
                    physics_stats={}
                    for spec in physics["bones"]:
                        name=spec["bone"]
                        samples=anchors[name][:frames]
                        points=np.array([tuple(p) for p,_ in samples],dtype=np.float64)
                        accel=(np.roll(points,-1,axis=0)-2*points+np.roll(points,1,axis=0))*scene.render.fps**2
                        forces=np.array([tuple(-(basis.inverted()@Vector(a))) for a,(_,basis) in zip(accel,samples)])
                        omega=2*math.pi*spec["frequency_hz"]
                        damping=spec["damping_ratio"]
                        pos=np.zeros(3)
                        vel=np.zeros(3)
                        dt=1/(scene.render.fps*8)
                        values=[]
                        for cycle in range(8):
                            values=[]
                            for i in range(frames):
                                values.append(pos.copy())
                                for sub in range(8):
                                    force=forces[i]*(1-sub/8)+forces[(i+1)%frames]*(sub/8)
                                    vel+=(force-omega**2*pos-2*damping*omega*vel)*dt
                                    pos+=vel*dt
                        values=np.array(values)
                        assert np.isfinite(values).all()
                        pb=rig.pose.bones[name]
                        for i,value in enumerate(np.vstack((values,values[0]))):
                            pb.location=tuple(value)
                            pb.keyframe_insert(data_path="location",frame=i+1,group=name)
                        physics_stats[name]={"peak_offset_m":float(np.linalg.norm(values,axis=1).max()),"peak_anchor_acceleration":float(np.linalg.norm(accel,axis=1).max())}
                    report.setdefault(sex+"-"+style+"-inertial-physics",{})[clip]=physics_stats
                    track=rig.animation_data.nla_tracks.new()
                    track.name=clip
                    track.strips.new(clip,1,action)
                    track.mute=True
                    clips.append(clip)
                    rig.animation_data.action=None
                for track in rig.animation_data.nla_tracks:
                    track.mute=False
                for pb in rig.pose.bones:
                    pb.rotation_euler=(0,0,0)
                scene.frame_set(1)
                # Export each NLA track as its own glTF animation.
                # Validate evaluated deformation across every diagnostic clip.
                import time
                checks=[]
                rest=np.empty(len(body.data.vertices)*3,dtype=np.float32)
                body.data.vertices.foreach_get("co",rest)
                rest=rest.reshape(-1,3)
                edge_rest=np.linalg.norm(rest[edge_u]-rest[edge_v],axis=1)
                for track in rig.animation_data.nla_tracks:
                    track.mute=True
                for track in rig.animation_data.nla_tracks:
                    track.mute=False
                    samples=[]
                    started=time.perf_counter()
                    for frame in np.linspace(track.strips[0].frame_start,track.strips[0].frame_end,9):
                        scene.frame_set(int(frame))
                        dg=bpy.context.evaluated_depsgraph_get()
                        ev=body.evaluated_get(dg)
                        evaluated=ev.to_mesh()
                        arr=np.empty(len(evaluated.vertices)*3,dtype=np.float32)
                        evaluated.vertices.foreach_get("co",arr)
                        arr=arr.reshape(-1,3)
                        assert np.isfinite(arr).all(), "Nonfinite deformation"
                        assert len(arr)==len(body.data.vertices), "Topology changed"
                        valid=edge_rest>h*1e-5
                        ratio=np.linalg.norm(arr[edge_u]-arr[edge_v],axis=1)[valid]/edge_rest[valid]
                        samples.append({"frame":int(frame),"bounds":(arr.max(axis=0)-arr.min(axis=0)).tolist(),"edge_stretch_max":float(ratio.max()),"edge_stretch_p99":float(np.percentile(ratio,99)),"edges_over_2x":int(np.count_nonzero(ratio>2))})
                        for region,mask in regional_edges.items():
                            sel=mask & valid
                            rr=np.linalg.norm(arr[edge_u[sel]]-arr[edge_v[sel]],axis=1)/edge_rest[sel]
                            if len(rr):
                                samples[-1].setdefault("tissue_strain",{})[region]={"p99_stretch":float(np.percentile(rr,99)),"p01_compression":float(np.percentile(rr,1)),"max_stretch":float(rr.max())}
                        ev.to_mesh_clear()
                    checks.append({"clip":track.name,"samples":samples,"evaluation_seconds":time.perf_counter()-started})
                    track.mute=True
                for track in rig.animation_data.nla_tracks:
                    track.mute=False
                scene.frame_set(1)
                report[sex+"-"+style+"-deformation-checks"]=checks
                # Shared-topology body and facial morph prototypes.
                # Keep all defaults at zero, so the reference body remains unchanged.
                basis=body.shape_key_add(name="Basis",from_mix=False)
                count=len(body.data.vertices)
                raw=np.empty(count*3,dtype=np.float32)
                body.data.vertices.foreach_get("co",raw)
                xyz=raw.reshape(-1,3)
                x,y,z=(xyz/h).T
                torso=np.exp(-((z-.65)/.16)**2)
                limbs=np.exp(-((z-.30)/.18)**2)
                face=np.exp(-((z-.91)/.045)**2)*np.clip(-y/.055,0,1)
                jaw=np.exp(-((z-.875)/.025)**2)*np.clip(-y/.055,0,1)
                variants={}
                for label,dx,dy,dz in [
                    ("Body_Slim",-x*(.13*torso+.07*limbs),-y*.12*torso,z*0),
                    ("Body_Broad",x*(.15*torso+.06*limbs),y*.09*torso,z*0),
                    ("Body_Full",x*.16*torso,y*.19*torso,z*0),
                    ("Face_Width",x*.12*face,y*0,z*0),
                    ("Jaw_Width",x*.16*jaw,y*0,z*0)]:
                    key=body.shape_key_add(name=label,from_mix=False)
                    coords=xyz+h*np.column_stack((dx,dy,dz))
                    assert np.isfinite(coords).all()
                    key.data.foreach_set("co",np.ascontiguousarray(coords,dtype=np.float32).ravel())
                    key.value=0
                    variants[label]=float(np.max(np.linalg.norm(coords-xyz,axis=1)))
                report[sex+"-"+style+"-morphs"]=variants
                claypath=os.path.join(out,sex+"-game-balanced.glb" if game else sex+"-"+style+"-clay.glb")
                bpy.ops.export_scene.gltf(filepath=claypath,export_format="GLB",use_selection=True,export_animation_mode="NLA_TRACKS",export_animations=not game)
                if game: report[sex+"-lossless-compaction"]=compact_glb_exact(claypath)
                with open(claypath,"rb") as stream:
                    magic,version,total,length,kind=struct.unpack("<4sIIII",stream.read(20))
                    clay=json.loads(stream.read(length))
                assert clay.get("skins"), "Missing exported skin"
                assert any(len(p.get("targets",[]))>=5 for m in clay["meshes"] for p in m["primitives"]), "Missing morph targets"
                names=[a.get("name","") for a in clay.get("animations",[])]
                assert all(c in names for c in clips), names
                if game: assert not names, "Unexpected animations"
                report[sex+"-"+style+"-animations"]={"clips":names,"fps":30,"diagnostic":True}
                assert any("COLOR_0" in p["attributes"] for m in clay["meshes"] for p in m["primitives"]), "Missing portable skin colors"
                report[os.path.basename(claypath)]={"bytes":os.path.getsize(claypath),"materials":clay.get("materials",[])}
                if game:
                    # Independent garment pattern surfaces; no body geometry in garment exports.
                    from mathutils.kdtree import KDTree
                    from mathutils.bvhtree import BVHTree
                    from wardrobe_export import material, export_selection
                    tree=KDTree(len(xyz))
                    for i,p in enumerate(xyz): tree.insert(Vector(p),i)
                    tree.balance()
                    surface=BVHTree.FromPolygons([Vector(p) for p in xyz],[tuple(p.vertices) for p in body.data.polygons])
                    garments=[]
                    def garment(name,axis,lo,hi,center,region,color,flare=0):
                        n=64; rows=36; verts=[]; faces=[]
                        for j in range(rows+1):
                            t=j/rows; level=lo+(hi-lo)*t
                            ids=np.where(region & (np.abs(xyz[:,axis]/h-level)<.018))[0]
                            if len(ids)<8:
                                candidates=np.where(region)[0]
                                ids=candidates[np.argsort(np.abs(xyz[candidates,axis]/h-level))[:32]]
                            other=[k for k in range(3) if k!=axis]
                            q=xyz[ids][:,other]/h
                            c=np.array(center) if center is not None else (q.min(0)+q.max(0))/2
                            radii=np.maximum(np.max(np.abs(q-c),axis=0)*1.18,.025)+.009
                            radii+=flare*(1-t)
                            for k in range(n):
                                ang=2*math.pi*k/n
                                fold=.004*(math.sin(7*ang+1.5*t)+.45*math.sin(13*ang-3*t))
                                p=np.zeros(3); p[axis]=level
                                p[other]=c+(radii+fold)*np.array([math.cos(ang),math.sin(ang)])
                                v=Vector(p*h)
                                near,normal,_,dist=surface.find_nearest(v)
                                if near is not None and (v-near).dot(normal)<h*.004:
                                    v=near+normal*h*.006
                                verts.append(tuple(v))
                        for j in range(rows):
                            for k in range(n):
                                a=j*n+k; b=j*n+(k+1)%n
                                faces.append((a,b,b+n,a+n))
                        mesh=bpy.data.meshes.new(name); mesh.from_pydata(verts,[],faces); mesh.update()
                        obj=bpy.data.objects.new(name,mesh); bpy.context.scene.collection.objects.link(obj)
                        obj.matrix_world=body.matrix_world.copy()
                        mesh.materials.append(material(name,color,.92,0))
                        for p in mesh.polygons: p.use_smooth=True
                        groups={b.name:obj.vertex_groups.new(name=b.name) for b in rig.data.bones}
                        gn={g.index:g.name for g in body.vertex_groups}
                        for i,v in enumerate(verts):
                            weights={}
                            for _,idx,d in tree.find_n(Vector(v),4):
                                for g in body.data.vertices[idx].groups:
                                    key=gn[g.group]
                                    if key in groups: weights[key]=weights.get(key,0)+g.weight/max(d,h*.001)**2
                            top=sorted(weights.items(),key=lambda p:-p[1])[:4]; total=sum(w for _,w in top)
                            assert total>0
                            for key,w in top: groups[key].add([i],w/total,"REPLACE")
                        mod=obj.modifiers.new("Shared rig","ARMATURE"); mod.object=rig
                        obj.parent=rig; obj.matrix_world=body.matrix_world.copy()
                        garments.append(obj)
                    X,Y,Z=(xyz/h).T
                    garment("linen_tunic",2,.48,.79,None,(abs(X)<.13)&(Z>.45)&(Z<.83),(.38,.27,.15),.015)
                    for side in (-1,1):
                        garment("sleeve_"+str(side),0,min(side*.105,side*.18),max(side*.105,side*.18),None,(X*side>.085)&(Z>.61)&(Z<.81),(.38,.27,.15))
                    if sex=="female":
                        garment("linen_skirt",2,.075,.52,(0,0),(abs(X)<.18)&(Z<.56),(.22,.15,.09),.055)
                    else:
                        for side in (-1,1):
                            garment("trousers_"+str(side),2,.065,.51,None,(X*side>0)&(abs(X)<.14)&(Z<.54),(.20,.15,.10))
                    garment("leather_belt",2,.545,.565,None,(abs(X)<.13)&(Z>.51)&(Z<.60),(.10,.055,.025))
                    import zipfile,tempfile
                    with tempfile.TemporaryDirectory() as tmp:
                        paths=[]
                        for obj in garments:
                            path=os.path.join(tmp,obj.name+".glb")
                            export_selection(path,[obj],rig); paths.append(path)
                        preview=os.path.join(tmp,"fitted-preview.glb")
                        export_selection(preview,list(baked)+garments,rig); paths.append(preview)
                        archive=os.path.join(out,sex+"-worker-pattern-trial.zip")
                        with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as zf:
                            for path in paths: zf.write(path,os.path.basename(path))
                        report[os.path.basename(archive)]={"bytes":os.path.getsize(archive),"pieces":[o.name for o in garments],"method":"independent sectional patterns with procedural folds and nearest-surface clearance","visual_review":"pending","cloth_simulation":False}
                    for obj in garments: bpy.data.objects.remove(obj,do_unlink=True)
                    bpy.data.objects.remove(rig,do_unlink=True)
                    for b in baked+copies: bpy.data.objects.remove(b,do_unlink=True)
                    continue
                # Separate lightweight hair-cap prototypes fitted to the head surface.
                # Export as OBJ components to preserve the existing 12-GLB comparison contract.
                headpts=xyz/h
                scalp=(headpts[:,2]>.91)&((headpts[:,2]>.95)|(headpts[:,1]>-.018))
                for hairstyle,threshold,lift in (("short",.91,.004),("cropped",.935,.002),("swept",.91,.009)):
                    selected=scalp & (headpts[:,2]>threshold)
                    faces=[tuple(poly.vertices) for poly in body.data.polygons if all(selected[i] for i in poly.vertices)]
                    assert faces, "Empty hair component"
                    ids=sorted(set(i for face in faces for i in face))
                    lookup={idx:j+1 for j,idx in enumerate(ids)}
                    filename=sex+"-"+style+"-hair-"+hairstyle+".obj"
                    with open(os.path.join(out,filename),"w") as fp:
                        fp.write("# HRLX fitted scalp prototype; Z up; meters\n")
                        for i in ids:
                            p=xyz[i].copy()
                            d=p-np.array([0,0,.94*h])
                            p+=d/max(np.linalg.norm(d),1e-8)*h*lift
                            if hairstyle=="swept": p[0]+=h*.008*max(0,headpts[i,2]-.91)/.09
                            fp.write("v %.7f %.7f %.7f\n"%tuple(p))
                        for face in faces:
                            fp.write("f "+" ".join(str(lookup[i]) for i in face)+"\n")
                    report[filename]={"vertices":len(ids),"faces":len(faces),"prototype":True,"attachment":"head"}
                # Editable native source alongside the raw GLB, before wardrobe generation.
                bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out,sex+"-"+style+"-raw.blend"),copy=True,compress=True)
                build_wardrobe(body,rig,baked,sex,style,h,out,report)
                bpy.data.objects.remove(rig,do_unlink=True)
            for b in baked+copies:
                bpy.data.objects.remove(b,do_unlink=True)
with open(out+"/report.json","w") as f: json.dump(report,f,indent=2)
with open(out+"/SOURCE.txt","w") as f: f.write("Blender Studio Human Base Meshes v1.4.1, CC0 1.0. https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip\nOriginal base/detail exports retained; clay variants include experimental rear refinement.\n")
