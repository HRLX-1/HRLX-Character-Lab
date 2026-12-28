import bpy,sys,pathlib,json,shutil
root,source,out=sys.argv[sys.argv.index('--')+1:]
p=pathlib.Path(out);p.mkdir(exist_ok=True)
root=pathlib.Path(root)
files=[f for f in root.rglob('*.gltf') if 'fullbody' in f.stem.lower() and 'superhero' in f.stem.lower()]
assert files,'No native base glTF'
report=[]
for f in files:
    d=json.loads(f.read_text())
    for im in d.get('images',[]):
        u=im.get('uri','')
        if u and not (f.parent/u).exists() and '_png.png' in u:
            alt=u.replace('_png.png','.png')
            if (f.parent/alt).exists():im['uri']=alt
    f.write_text(json.dumps(d))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(f))
    keep=set(bpy.context.scene.objects)
    dst=next(o for o in keep if o.type=='ARMATURE')
    bpy.ops.import_scene.gltf(filepath=source)
    src=next(o for o in bpy.context.scene.objects if o not in keep and o.type=='ARMATURE')
    common=set(dst.data.bones.keys())&set(src.data.bones.keys())
    errors=[]
    for n in common:
        a=dst.data.bones[n];b=src.data.bones[n]
        if (a.parent.name if a.parent else None)!=(b.parent.name if b.parent else None):errors.append(n)
    actions=list(bpy.data.actions)
    dst.animation_data_create()
    for t in list(dst.animation_data.nla_tracks):dst.animation_data.nla_tracks.remove(t)
    dst.animation_data.action=None
    clips=[]
    if not errors and len(common)>=45:
        for act in actions:
            slots=list(act.slots)
            if not slots:continue
            tr=dst.animation_data.nla_tracks.new();tr.name=act.name
            st=tr.strips.new(act.name,int(act.frame_range[0]),act)
            st.action_slot=slots[0]
            clips.append(act.name)
    for o in list(bpy.context.scene.objects):
        if o not in keep:bpy.data.objects.remove(o,do_unlink=True)
    bpy.ops.object.select_all(action='DESELECT')
    for o in keep:o.select_set(True)
    # Neutral material isolates geometry and motion from texture/UV export issues.
    mat=bpy.data.materials.new('Neutral clay')
    mat.diffuse_color=(.48,.285,.205,1)
    mat.use_nodes=True
    shader=mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value=mat.diffuse_color
    shader.inputs['Roughness'].default_value=.65
    for o in keep:
        if o.type=='MESH':
            o.data.materials.clear()
            o.data.materials.append(mat)
            for poly in o.data.polygons:poly.material_index=0
    dest=p/(f.stem+'_Clay.glb')
    bpy.ops.export_scene.gltf(filepath=str(dest),export_format='GLB',use_selection=True,export_animation_mode='NLA_TRACKS')
    import struct
    data=dest.read_bytes(); length=struct.unpack_from('<I',data,12)[0]; doc=json.loads(data[20:20+length])
    assert len(doc.get('animations',[]))==43
    report.append({'file':dest.name,'bytes':dest.stat().st_size,'common_bones':len(common),'hierarchy_mismatches':errors,'clips_requested':clips,'geometry_and_weights_edited':False,'visual_tested':False,'exported_clips':len(doc['animations']),'images':len(doc.get('images',[])),'neutral_material':True})
(p/'report.json').write_text(json.dumps(report,indent=2))
print('CANDIDATE REPORT',json.dumps(report))
