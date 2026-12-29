import sys,json,copy,struct,pathlib
import numpy as np
from scipy.spatial.transform import Rotation as R
from motion_compare import GLB
from skin_metrics import data,animation,deform
g=GLB(sys.argv[1]);out=pathlib.Path(sys.argv[2])
p,w,tri,e,j,inv,ix,mp=data(g)
rest=g.world(g.rest); neck=g.names['neck_01'];head=g.names['Head'];chest=g.names['spine_03']
mid=p[e].mean(axis=1);length=np.linalg.norm(p[e[:,0]]-p[e[:,1]],axis=1)
lo=rest[chest,1,3];hi=rest[head,1,3]
mask=(length>1e-5)&(mid[:,1]>lo)&(mid[:,1]<hi+.04)&(abs(mid[:,0])<.14)
assert mask.sum()>20
def score(obj):
 m,l=animation(obj,j,inv);v=deform(p,w,m)
 r=np.linalg.norm(v[:,e[mask,0]]-v[:,e[mask,1]],axis=2)/length[mask]
 return {'p99':float(np.percentile(r,99)),'p01':float(np.percentile(r,1)),'max':float(r.max()),'over2':int((r>2).sum()),'under05':int((r<.5).sum()),'loss':float(np.mean(np.log(np.maximum(r,1e-6))**2))}
def pack(path,doc,b):
 raw=json.dumps(doc,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4)
 with open(path,'wb') as f:
  f.write(struct.pack('<4sII',b'glTF',2,28+len(raw)+len(b)));f.write(struct.pack('<II',len(raw),0x4e4f534a));f.write(raw);f.write(struct.pack('<II',len(b),0x004e4942));f.write(b)
def candidate(factor):
 d=copy.deepcopy(g.d);b=bytearray(g.bin)
 for a in d['animations']:
  t=g.acc(a['samplers'][0]['input']).ravel();world=g.poses(a['name'],t)
  # Distribute local head pitch into neck while preserving global head orientation.
  parent=g.parents[neck];nr=R.from_matrix(world[:,neck,:3,:3]);hr=R.from_matrix(world[:,head,:3,:3])
  relative=nr.inv()*hr;bind=R.from_matrix(g.rest[head,:3,:3])
  delta=relative*bind.inv()
  # Transfer only sagittal component, expressed in world space.
  axis=nr.apply(delta.as_rotvec());pitch=axis[:,0]*factor
  newneck=R.from_rotvec(np.c_[pitch,np.zeros((len(t),2))])*nr
  rotations={neck:R.from_matrix(world[:,parent,:3,:3]).inv()*newneck,head:newneck.inv()*hr}
  for node,rot in rotations.items():
   q=rot.as_quat().astype('<f4')
   for k in range(1,len(q)):
    if q[k-1]@q[k]<0:q[k]*=-1
   ch=next(c for c in a['channels'] if c['target']['node']==node and c['target']['path']=='rotation')
   s=a['samplers'][ch['sampler']];assert np.array_equal(g.acc(s['input']).ravel(),t)
   # Allocate independent accessor to avoid modifying shared channels.
   old=d['accessors'][s['output']];assert old['count']==len(q)
   off=len(b);b.extend(q.tobytes());d['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':q.nbytes})
   d['accessors'].append({'bufferView':len(d['bufferViews'])-1,'componentType':5126,'count':len(q),'type':'VEC4'})
   s['output']=len(d['accessors'])-1
 d['buffers'][0]['byteLength']=len(b)
 return d,b
base=score(g);results={'baseline':base};best=base['loss'];chosen=0
out.parent.mkdir(parents=True,exist_ok=True)
for f in [-.5,-.25,.25,.5,.75]:
 d,b=candidate(f);tmp=out.with_suffix('.tmp.glb');pack(tmp,d,b);s=score(GLB(tmp));results[str(f)]=s
 if s['loss']<best and s['max']<=base['max']*1.01 and s['p99']<=base['p99']*1.01:
  best=s['loss'];chosen=f;pack(out,d,b)
 tmp.unlink()
if chosen==0:pack(out,g.d,g.bin)
results['selected']=chosen;results['improvement_percent']=100*(1-best/base['loss']);results['status']='HOLD';results['scope']='neck rotation distribution only; geometry and other channels unchanged; upper back landmarks not yet corrected'
out.with_suffix('.json').write_text(json.dumps(results,indent=2));print(json.dumps(results))
