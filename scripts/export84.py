import sys,json,struct,pathlib
import numpy as np
from motion_compare import GLB
from skin_metrics import data,animation,evaluate
g=GLB(sys.argv[1]);opt=np.load(sys.argv[2]);out=pathlib.Path(sys.argv[3]);out.mkdir(exist_ok=True,parents=True)
p,w,tri,e,j,inv,ix,mp=data(g);m,l=animation(g,j,inv)
y=p[:,1];b=np.where(y>1.005,1.,np.where(y<.65,.5,.25))
z=w+b[:,None]*(opt-w)
# Preserve existing four-joint index slots, change only the actual float weight buffer.
mesh=next(n for n in g.nodes if n.get('skin')==0);attrs=g.d['meshes'][mesh['mesh']]['primitives'][0]['attributes'];a=g.d['accessors'][attrs['WEIGHTS_0']];v=g.d['bufferViews'][a['bufferView']]
jo=g.acc(attrs['JOINTS_0']);ow=g.acc(attrs['WEIGHTS_0']);nw=np.where(ow>1e-7,np.take_along_axis(z,jo,axis=1),0.)
changed=np.max(abs(z-w),axis=1)>1e-7
nw[changed]/=nw[changed].sum(axis=1,keepdims=True)
nw[~changed]=ow[~changed]
nw=nw.astype('<f4');assert np.allclose(nw.sum(axis=1),1,atol=1e-6)
assert np.max(abs(nw[~changed]-ow[~changed]))==0
# The same surface position duplicates must get identical dense weights.
actual=np.zeros_like(w);np.add.at(actual,(np.arange(len(p))[:,None],jo),nw)
assert np.max(abs(actual-actual[ix][mp]))<1e-6
before,pose0=evaluate(p,w,tri,e,m,l);after,pose1=evaluate(p,actual,tri,e,m,l)
for name in g.anim:
 assert after[name][0]<=before[name][0]+.001 and after[name][1]<=before[name][1]+.001,(name,before[name],after[name])
 assert after[name][2]<=before[name][2] and after[name][4]<=before[name][4]
buf=bytearray(g.bin);off=v.get('byteOffset',0)+a.get('byteOffset',0);raw=nw.tobytes();buf[off:off+len(raw)]=raw
doc=g.d.copy();rawj=json.dumps(doc,separators=(',',':')).encode();rawj+=b' '*((-len(rawj))%4)
path=out/'V8_4_SkinPreview.glb'
with open(path,'wb') as f:
 f.write(struct.pack('<4sII',b'glTF',2,12+8+len(rawj)+8+len(buf)));f.write(struct.pack('<II',len(rawj),0x4e4f534a));f.write(rawj);f.write(struct.pack('<II',len(buf),0x004e4942));f.write(buf)
check=GLB(path);assert check.d==g.d and check.bin[:off]==g.bin[:off] and check.bin[off+len(raw):]==g.bin[off+len(raw):]
report={'status':'HOLD','mesh_animations_morphs_materials_and_joint_indices_unchanged':True,'vertices_updated':int(changed.sum()),'poses_checked':len(l),'max_displacement_in_animated_pose_m':float(np.max(np.linalg.norm(pose1-pose0,axis=2))),'before':before,'after':after}
(out/'skin_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
# Selected matching source-time frames for a local visual comparison.
sel=[i for i,(n,t) in enumerate(l) if 'Jog' in n and min(abs(t-x) for x in [0,.3,.4666667,.7])<.001]
np.savez(out/'skin_preview.npz',before=pose0[sel],after=pose1[sel],tri=tri,labels=np.array([l[i][1] for i in sel]))
