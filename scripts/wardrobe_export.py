"""Create skinned GLB wardrobe packs without modifying source body meshes."""
import bpy, os, json, struct, tempfile, zipfile
import numpy as np
from wardrobe_shapes import specifications

def glb_document(path):
    with open(path,"rb") as f:
        magic,version,total,length,kind=struct.unpack("<4sIIII",f.read(20))
        assert magic==b"glTF" and version==2 and total==os.path.getsize(path) and kind==0x4e4f534a
        return json.loads(f.read(length))

def material(name,color,roughness,metallic):
    m=bpy.data.materials.new("HRLX "+name)
    m.diffuse_color=(*color,1)
    m.use_nodes=True
    p=m.node_tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value=(*color,1)
    p.inputs["Roughness"].default_value=roughness
    p.inputs["Metallic"].default_value=metallic
    return m

def create_piece(body, rig, spec, xyz, normals, polygons, h):
    name,slot,mask,lift,color,roughness,metallic,rigid=spec
    faces=[face for face in polygons if all(mask[i] for i in face)]
    if not faces:
        raise RuntimeError("No fitted polygons for "+name)
    ids=np.array(sorted({i for face in faces for i in face}),dtype=np.int32)
    lookup={int(k):j for j,k in enumerate(ids)}
    delta=normals[ids]*h*lift
    if name=="hair_swept":
        delta[:,0]+=h*.007*np.clip((xyz[ids,2]/h-.91)/.09,0,1)
    if name=="beard_full":
        delta[:,2]-=h*.007*np.clip((.90-xyz[ids,2]/h)/.05,0,1)
    verts=xyz[ids]+delta
    assert np.isfinite(verts).all()
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(),[],[[lookup[i] for i in f] for f in faces])
    mesh.update()
    obj=bpy.data.objects.new(name,mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.matrix_world=body.matrix_world.copy()
    obj["hrlx_slot"]=slot
    obj["hrlx_component_id"]=name
    obj["hrlx_prototype"]=True
    mat=material(name,color,roughness,metallic)
    mesh.materials.append(mat)
    for p in mesh.polygons:
        p.use_smooth=True
    groups={b.name:obj.vertex_groups.new(name=b.name) for b in rig.data.bones}
    names={g.index:g.name for g in body.vertex_groups}
    for local,original in enumerate(ids):
        if rigid:
            groups[rigid].add([local],1.0,"REPLACE")
        else:
            weights=[(names[g.group],g.weight) for g in body.data.vertices[int(original)].groups if g.weight>1e-6 and names[g.group] in groups]
            total=sum(w for _,w in weights)
            assert total>0, "Unweighted source vertex"
            for group,w in weights:
                groups[group].add([local],w/total,"REPLACE")
    modifier=obj.modifiers.new("HRLX Shared Humanoid","ARMATURE")
    modifier.object=rig
    obj.parent=rig
    obj.matrix_world=body.matrix_world.copy()
    keys=body.data.shape_keys.key_blocks
    obj.shape_key_add(name="Basis",from_mix=False)
    for key in list(keys)[1:]:
        raw=np.empty(len(xyz)*3,dtype=np.float32)
        key.data.foreach_get("co",raw)
        coords=raw.reshape(-1,3)[ids]+delta
        k=obj.shape_key_add(name=key.name,from_mix=False)
        k.data.foreach_set("co",np.ascontiguousarray(coords,dtype=np.float32).ravel())
        k.value=0
    return obj,{"id":name,"slot":slot,"vertices":len(ids),"faces":len(faces),
                "bone_attachment":rigid,"morphs":[k.name for k in list(keys)[1:]],
                "color_linear":list(color),"roughness":roughness,"metallic":metallic}

def export_selection(path,objects,rig,animations=False):
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    for obj in objects: obj.select_set(True)
    bpy.context.view_layer.objects.active=rig
    bpy.ops.export_scene.gltf(filepath=path,export_format="GLB",use_selection=True,
                              export_animations=animations,export_animation_mode="NLA_TRACKS",
                              export_extras=True)
    doc=glb_document(path)
    assert doc.get("skins"), "Missing wardrobe skin"
    assert len(doc.get("meshes",[]))>=len(objects)
    for m in doc["meshes"]:
        for p in m["primitives"]:
            assert p.get("attributes",{}).get("POSITION") is not None
    return doc

def build_wardrobe(body,rig,baked,sex,style,h,out,report):
    body.data.update()
    count=len(body.data.vertices)
    raw=np.empty(count*3,dtype=np.float32)
    nn=np.empty(count*3,dtype=np.float32)
    body.data.vertices.foreach_get("co",raw)
    body.data.vertices.foreach_get("normal",nn)
    xyz=raw.reshape(-1,3)
    normals=nn.reshape(-1,3)
    polygons=[tuple(p.vertices) for p in body.data.polygons]
    pieces=[]
    entries=[]
    family=sex+"-"+style
    archive=family+"-wardrobe.zip"
    try:
        for spec in specifications(xyz,h,sex):
            obj,entry=create_piece(body,rig,spec,xyz,normals,polygons,h)
            pieces.append(obj)
            entries.append(entry)
        with tempfile.TemporaryDirectory() as tmp:
            pack=family+"-wardrobe.glb"
            path=os.path.join(tmp,pack)
            doc=export_selection(path,pieces,rig)
            # Require skinned mesh and five matching morph targets on every component.
            for m in doc["meshes"]:
                for p in m["primitives"]:
                    assert "JOINTS_0" in p["attributes"] and "WEIGHTS_0" in p["attributes"]
                    assert len(p.get("targets",[]))>=5, "Missing wardrobe morphs"
            names={n.get("name") for n in doc["nodes"]}
            assert all(e["id"] in names for e in entries)
            preview=None
            if style=="stylized":
                starter={"hair_short","linen_tunic","wool_trousers","leather_boots","leather_belt"}
                preview=family+"-starter-preview.glb"
                starter_objects=[obj for obj in pieces if obj["hrlx_component_id"] in starter]
                d=export_selection(os.path.join(tmp,preview),list(baked)+starter_objects,rig,True)
                assert d.get("animations"), "Missing preview animation"
            manifest={"schema":"hrlx.wardrobe.v1","family":family,
                "body":family+"-clay.glb","wardrobe":pack,"starter_preview":preview,
                "units":"meters","up":"Y (glTF)","rig_bones":[b.name for b in rig.data.bones],
                "components":entries,
                "default_visible":["hair_short","linen_tunic","wool_trousers","leather_boots","leather_belt"],
                "note":"Prototype fitted surface shells; display only one variant per slot. Armor and top may overlap. No cloth simulation. Visual fit and clipping need review."}
            with open(os.path.join(tmp,"wardrobe.json"),"w") as f: json.dump(manifest,f,indent=2)
            with zipfile.ZipFile(os.path.join(out,archive),"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
                for name in [pack,"wardrobe.json"]+([preview] if preview else []):
                    z.write(os.path.join(tmp,name),name)
        report[archive]={"bytes":os.path.getsize(os.path.join(out,archive)),
            "components":entries,"starter_preview":preview,"verified":"GLB skins, morphs, names and finite positions; visual fit pending"}
    finally:
        for obj in pieces:
            mesh=obj.data
            bpy.data.objects.remove(obj,do_unlink=True)
            if mesh.users==0: bpy.data.meshes.remove(mesh)
