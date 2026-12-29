import sys,json,struct,pathlib
import numpy as np
from motion_compare import GLB
from skin_metrics import data,animation,deform
g=GLB(sys.argv[1]);out=pathlib.Path(sys.argv[3]);p,w,tri,e,j,inv,ix,mp=data(g);new=np.load(sys.argv[2]);m,l=animation(g,j,inv)
rest=g.world(g.rest);lo=rest[g.names['spine_03'],1,3];hi=rest[g.names['Head'],1,3]
mid=p[e].mean(axis=1);length=np.linalg.norm(p[e[:,0]]-p[e[:,1]],axis=1);mask=(length>1e-5)&(mid[:,1]>lo-.08)&(mid[:,1]<hi+.035)&(abs(mid[:,0])<.17)
def score(w):
 v=deform(p,w,m);r=np.linalg.norm(v[:,e[mask,0]]-v[:,e[mask,1]],axis=2)/length[mask]
 return {'loss':float(np.mean(np.log(np.maximum(r,1e-6))**2)),'p99':float(np.percentile(r,99)),'max':float(r.max()),'under05':int((r<.5).sum())},v
base,v=score(w);best=base;chosen=w;alpha=0
for f in [1.]:
 q=w+(new-w)*f;s,u=score(q)
 if s['loss']<best['loss'] and s['max']<=base['max']*1.01 and s['under05']<=base['under05'] and np.max(np.linalg.norm(u-v,axis=2))<.025:best=s;chosen=q;alpha=f
node=next(n for n in g.nodes if n.get('skin')==0);a=g.d['meshes'][node['mesh']]['primitives'][0]['attributes']
oldids=g.acc(a['JOINTS_0']);old=g.acc(a['WEIGHTS_0']);changed=np.max(abs(chosen-w),axis=1)>1e-8
ids=oldids.copy();ids[changed]=np.argsort(-chosen[changed],axis=1)[:,:4]
values=old.copy();values[changed]=np.take_along_axis(chosen,ids,axis=1)[changed]
assert np.allclose(values.sum(axis=1),1,atol=1e-5)
b=bytearray(g.bin)
for key,arr in [('JOINTS_0',ids),('WEIGHTS_0',values)]:
 acc=g.d['accessors'][a[key]];view=g.d['bufferViews'][acc['bufferView']];off=view.get('byteOffset',0)+acc.get('byteOffset',0)
 arr=arr.astype({5121:'u1',5123:'<u2',5126:'<f4'}[acc['componentType']]);b[off:off+arr.nbytes]=arr.tobytes()
raw=json.dumps(g.d,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4)
with open(out,'wb') as f:
 f.write(struct.pack('<4sII',b'glTF',2,28+len(raw)+len(b)));f.write(struct.pack('<II',len(raw),0x4e4f534a));f.write(raw);f.write(struct.pack('<II',len(b),0x004e4942));f.write(b)
check=GLB(out);assert check.d==g.d
report={'before':base,'after':best,'blend':alpha,'changed_vertices':int(changed.sum()),'improvement_percent':100*(1-best['loss']/base['loss']),'status':'HOLD','scope':'skin weights only; rest joints unchanged'}
out.with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
