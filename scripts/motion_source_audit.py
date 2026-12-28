import bpy,sys,json,pathlib,shutil
from mathutils import Vector
raw,v6,ual,out=sys.argv[sys.argv.index('--')+1:]
p=pathlib.Path(out);p.mkdir(exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=raw)
o=bpy.data.objects['GEO-body_male_realistic']
bpy.ops.object.select_all(action='DESELECT')
o.hide_set(False);o.hide_viewport=False
for m in o.modifiers:
    if m.type=='MULTIRES':m.levels=0
o.select_set(True);bpy.context.view_layer.objects.active=o
def audit(o):
    pts=[o.matrix_world@v.co for v in o.data.vertices]
    lo=[min(v[i] for v in pts) for i in range(3)]
    hi=[max(v[i] for v in pts) for i in range(3)]
    return {'name':o.name,'vertices':len(pts),'bounds':[lo,hi],'modifiers':[m.type for m in o.modifiers],'groups':[g.name for g in o.vertex_groups]}
report={'status':'HOLD','raw':audit(o)}
bpy.ops.export_scene.gltf(filepath=str(p/'01_Blender_Raw.glb'),export_format='GLB',use_selection=True,export_animations=False)
for path,name in [(v6,'02_V6_Original.glb'),(ual,'03_Quaternius_Original.glb')]:
    shutil.copyfile(path,p/name)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    rigs=[o for o in bpy.context.scene.objects if o.type=='ARMATURE']
    report[name]={'meshes':[audit(o) for o in bpy.context.scene.objects if o.type=='MESH'],'rigs':[{'name':r.name,'bones':[{'name':b.name,'head':list(r.matrix_world@b.head_local),'tail':list(r.matrix_world@b.tail_local),'parent':b.parent.name if b.parent else None} for b in r.data.bones]} for r in rigs],'actions':[a.name for a in bpy.data.actions]}
(p/'report.json').write_text(json.dumps(report,indent=2))
print('SOURCE AUDIT',json.dumps({k:len(v.get('rigs',[])) for k,v in report.items() if isinstance(v,dict)}))
