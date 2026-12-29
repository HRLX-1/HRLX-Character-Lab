import bpy,sys,pathlib,json,math
import numpy as np
from mathutils import Quaternion,Vector
target,source,out=sys.argv[sys.argv.index('--')+1:]
p=pathlib.Path(out);p.mkdir(exist_ok=True)
report={}
for path,label in [(target,'V6_welded')]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
    meshes=[o for o in bpy.context.scene.objects if o.type=='MESH' and any(m.type=='ARMATURE' and m.object==rig for m in o.modifiers)]
    if True:
        rig.data.pose_position='REST'
        for o in meshes:
            world=o.matrix_world.copy()
            o.parent=None;o.matrix_world=world
            for m in list(o.modifiers):
                if m.type=='ARMATURE':o.modifiers.remove(m)
            o.vertex_groups.clear()
            if label=='V6_welded':
                import bmesh
                if o.data.shape_keys:o.shape_key_clear()
                bm=bmesh.new();bm.from_mesh(o.data)
                before=len(bm.verts)
                bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=max(o.dimensions)*1e-6)
                print('WELD',before,len(bm.verts))
                bm.to_mesh(o.data);bm.free();o.data.update()
            bpy.ops.object.select_all(action='DESELECT')
            o.select_set(True);rig.select_set(True);bpy.context.view_layer.objects.active=rig
            bpy.ops.object.parent_set(type='ARMATURE_AUTO')
            missing=[v.index for v in o.data.vertices if not any(g.weight>1e-7 for g in v.groups)]
            assert not missing, ('Unweighted vertices',len(missing))
    rig.animation_data_clear()
    rig.data.pose_position='POSE'
    for b in rig.pose.bones:b.matrix_basis.identity()
    bpy.context.view_layer.update()
    def sample(o):
        ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=ev.to_mesh()
        a=np.array([tuple(ev.matrix_world@v.co) for v in m.vertices]);ev.to_mesh_clear();return a
    rest={o.name:sample(o) for o in meshes}
    edges={o.name:np.array([tuple(e.vertices) for e in o.data.edges],dtype=int) for o in meshes}
    lengths={b.name:b.length for b in rig.pose.bones}
    tests=[]
    action=bpy.data.actions.new('Joint_Isolation_Preview')
    rig.animation_data_create();rig.animation_data.action=action
    frame=1
    for b in rig.pose.bones:b.rotation_mode='QUATERNION';b.rotation_quaternion=Quaternion();b.keyframe_insert(data_path='rotation_quaternion',frame=frame)
    names=[('upper_arm.L','upperarm_l'),('forearm.L','lowerarm_l'),('hand.L','hand_l'),('thigh.L','thigh_l'),('shin.L','calf_l'),('foot.L','foot_l'),('chest','spine_03'),('pelvis','pelvis')]
    for pair in names:
        name=pair[0]
        b=rig.pose.bones[name]
        for axis in [(1,0,0),(0,0,1)]:
            for angle in [30,60,90]:
                b.rotation_mode='QUATERNION';b.rotation_quaternion=Quaternion(Vector(axis),math.radians(angle))
                bpy.context.view_layer.update()
                row={'joint':name,'axis':axis,'degrees':angle,'max_bone_length_change':max(abs(x.length-lengths[x.name]) for x in rig.pose.bones),'meshes':[]}
                for o in meshes:
                    a=rest[o.name];v=sample(o);e=edges[o.name]
                    d=np.linalg.norm(a[e[:,0]]-a[e[:,1]],axis=1)
                    valid=d>max(np.ptp(a,axis=0))*1e-5
                    r=np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1)[valid]/d[valid]
                    row['meshes'].append({'name':o.name,'p99_stretch':float(np.percentile(r,99)),'max_stretch':float(r.max()),'edges_over_2x':int((r>2).sum()),'edges_under_half':int((r<.5).sum()),'finite':bool(np.isfinite(v).all())})
                tests.append(row)
                if angle==60:
                    b.keyframe_insert(data_path='rotation_quaternion',frame=frame+15)
                    b.rotation_quaternion=Quaternion();b.keyframe_insert(data_path='rotation_quaternion',frame=frame+30)
                    frame+=30
                b.matrix_basis.identity();bpy.context.view_layer.update()
    bpy.context.scene.frame_end=frame
    bpy.context.scene.frame_set(1)
    bpy.ops.export_scene.gltf(filepath=str(p/'V6_Welded_JointPreview.glb'),export_format='GLB',export_animation_mode='ACTIONS')
    report[label]={'tests':tests,'bones':len(rig.data.bones),'mesh_vertices':sum(len(o.data.vertices) for o in meshes)}
    print('JOINT SUMMARY',label,json.dumps(sorted(tests,key=lambda t:max(m['max_stretch'] for m in t['meshes']),reverse=True)[:5]))
(p/'report.json').write_text(json.dumps(report,indent=2))
