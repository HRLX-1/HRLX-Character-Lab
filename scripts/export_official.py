import bpy, os, sys, json, struct
from mathutils import Vector
src=sys.argv[sys.argv.index("--")+1]
bpy.ops.wm.open_mainfile(filepath=src)
out=os.path.abspath("official-output")
os.makedirs(out,exist_ok=True)
report={}
for sex in ("male","female"):
    for style in ("realistic","stylized"):
        name="GEO-body_"+sex+"_"+style
        source=bpy.data.objects[name]
        for level in (0,2):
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
            bpy.ops.export_scene.gltf(filepath=path,export_format="GLB",use_selection=True)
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
                mat.diffuse_color=(0.52,0.39,0.30,1)
                mat.use_nodes=True
                shader=mat.node_tree.nodes.get("Principled BSDF")
                shader.inputs["Base Color"].default_value=mat.diffuse_color
                shader.inputs["Roughness"].default_value=0.72
                shader.inputs["Metallic"].default_value=0.0
                for b in baked:
                    b.data.materials.clear()
                    b.data.materials.append(mat)
                    for poly in b.data.polygons:
                        poly.material_index=0
                claypath=os.path.join(out,sex+"-"+style+"-clay.glb")
                bpy.ops.export_scene.gltf(filepath=claypath,export_format="GLB",use_selection=True)
                with open(claypath,"rb") as stream:
                    magic,version,total,length,kind=struct.unpack("<4sIIII",stream.read(20))
                    clay=json.loads(stream.read(length))
                assert any(m.get("pbrMetallicRoughness",{}).get("baseColorFactor") for m in clay.get("materials",[]))
                report[os.path.basename(claypath)]={"bytes":os.path.getsize(claypath),"materials":clay.get("materials",[])}
            for b in baked+copies:
                bpy.data.objects.remove(b,do_unlink=True)
with open(out+"/report.json","w") as f: json.dump(report,f,indent=2)
with open(out+"/SOURCE.txt","w") as f: f.write("Blender Studio Human Base Meshes v1.4.1, CC0 1.0. https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip\nStatic comparison exports; no anatomical edits.\n")
