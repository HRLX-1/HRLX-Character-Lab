import sys,json,struct,copy,pathlib
import numpy as np
from scipy.spatial.transform import Rotation as R
from motion_compare import GLB
from skin_metrics import data,animation,deform
src=GLB(sys.argv[1]);g=GLB(sys.argv[2]);out=pathlib.Path(sys.argv[3])
D=copy.deepcopy(g.d);b=bytearray(g.bin)
def append(v,typ):
 v=np.asarray(v,dtype='<f4');off=len(b);b.extend(v.tobytes());D['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':v.nbytes});D['accessors'].append({'bufferView':len(D['bufferViews'])-1,'componentType':5126,'count':len(v),'type':typ});return len(D['accessors'])-1
def pack(path):
 D['buffers'][0]['byteLength']=len(b);raw=json.dumps(D,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4)
 with open(path,'wb') as f:
  f.write(struct.pack('<4sII',b'glTF',2,28+len(raw)+len(b)));f.write(struct.pack('<II',len(raw),0x4e4f534a));f.write(raw);f.write(struct.pack('<II',len(b),0x004e4942));f.write(b)
p,w,tri,e,j,inv,ix,mp=data(g);old=g.world(g.rest);sr=src.world(src.rest)
# Fit sagittal joint centers from actual body cross sections, rather than a straight vertical spine.
chain=['spine_01','spine_02','spine_03','neck_01','Head'];local=g.rest.copy();world=old.copy();landmarks={}
for name in chain:
 i=g.names[name];y=old[i,1,3];band=p[(abs(p[:,1]-y)<.025)&(abs(p[:,0])<.055)]
 assert len(band)>5,(name,len(band))
 z0,z1=np.percentile(band[:,2],[5,95]);center=(z0+z1)/2
 # Vertebral centers lie posterior to the torso midpoint; neck/head use central axis.
 target=center-(z1-z0)*(.18 if name.startswith('spine') else .04)
 shift=float(np.clip(target-old[i,2,3],-.045,.045))
 world[i,2,3]+=shift;landmarks[name]={'old':old[i,:3,3].tolist(),'new':world[i,:3,3].tolist(),'section':[float(z0),float(z1)]}
# Keep all other world bind joints fixed, including shoulders and eyes.
for i in range(len(g.nodes)):
 if i not in g.parents:continue
 local[i]=np.linalg.inv(world[g.parents[i]])@world[i]
 if not np.allclose(local[i],g.rest[i],atol=1e-8):
  assert 'matrix' not in D['nodes'][i]
  D['nodes'][i]['translation']=local[i,:3,3].tolist()
  D['nodes'][i]['rotation']=R.from_matrix(local[i,:3,:3]).as_quat().tolist()
D['skins'][0]['inverseBindMatrices']=append(np.linalg.inv(world[j]).transpose(0,2,1).reshape(-1,16),'MAT4')
# Retarget using bind-relative world rotations, not first-frame offsets.
# Preserve original limb world orientations; replace torso rotations with source bind-relative deltas.
affected=set(chain+['clavicle_l','clavicle_r','upperarm_l','upperarm_r'])
for a in D['animations']:
 name=next(n for n in ['Idle_Loop','Walk_Loop','Jog_Fwd_Loop'] if a['name'].endswith(n));t=g.acc(a['samplers'][0]['input']).ravel();sw=src.poses(name,t);tw=g.poses(a['name'],t)
 desired=tw[:,:,:3,:3].copy()
 for n in chain:
  i=g.names[n];si=src.names[n]
  desired[:,i]=sw[:,si,:3,:3]@np.linalg.inv(sr[si,:3,:3])@world[i,:3,:3]
 # Recompute local rotations for all animated joints to preserve world orientations outside torso.
 for ch in a['channels']:
  if ch['target']['path']!='rotation':continue
  i=ch['target']['node'];par=g.parents.get(i);sam=a['samplers'][ch['sampler']]
  if g.nodes[i].get('name') not in affected and (par is None or g.nodes[par].get('name') not in chain):continue
  q=R.from_matrix(np.transpose(desired[:,par],(0,2,1))@desired[:,i] if par is not None else desired[:,i]).as_quat()
  for k in range(1,len(q)):
   if q[k-1]@q[k]<0:q[k]*=-1
  sam['output']=append(q,'VEC4')
pack(out);new=GLB(out)
assert np.max(abs(new.skin(new.world(new.rest))-g.skin(old)))<1e-5
assert new.d['meshes']==g.d['meshes']
def stats(obj):
 pp,ww,tt,ee,jj,ii,_,_=data(obj);m,l=animation(obj,jj,ii);v=deform(pp,ww,m);mid=pp[ee].mean(axis=1);length=np.linalg.norm(pp[ee[:,0]]-pp[ee[:,1]],axis=1);mask=(length>1e-5)&(mid[:,1]>old[g.names['spine_01'],1,3])&(mid[:,1]<old[g.names['Head'],1,3]+.04)&(abs(mid[:,0])<.17);r=np.linalg.norm(v[:,ee[mask,0]]-v[:,ee[mask,1]],axis=2)/length[mask];return {'p99':float(np.percentile(r,99)),'max':float(r.max()),'loss':float(np.mean(np.log(np.maximum(r,1e-6))**2))}
report={'landmarks':landmarks,'before':stats(g),'after':stats(new),'rest_mesh_preserved':True,'status':'HOLD','method':'cross-section joint center estimate and bind-relative torso motion; visual validation required'}
out.with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
