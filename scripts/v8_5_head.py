import sys,pathlib,json,struct,copy
import numpy as np
from scipy.spatial.transform import Rotation as R
from motion_compare import GLB
from skin_metrics import data,animation,evaluate
src=GLB(sys.argv[1]);g=GLB(sys.argv[2]);out=pathlib.Path(sys.argv[3]);out.parent.mkdir(exist_ok=True,parents=True)
D=copy.deepcopy(g.d);buf=bytearray(g.bin)
def crown(g):
 w=g.world(g.rest);p=g.skin(w);head=w[g.names['Head'],:3,3];top=p[:,1].max();h=p[p[:,1]>top-.025]
 center=(h.min(0)+h.max(0))/2
 return np.linalg.inv(w[g.names['Head'],:3,:3])@(center-head)
def pitch(v):return np.degrees(np.arctan2(v[...,2],v[...,1]))
sr=crown(src);tr=crown(g);j=g.names['Head'];pj=g.parents[j]
report={}
for a in D['animations']:
 n=next(n for n in ('Idle_Loop','Walk_Loop','Jog_Fwd_Loop') if a['name'].endswith(n));target_name=a['name'];t=g.acc(a['samplers'][0]['input']).ravel()
 sw=src.poses(n,t);tw=g.poses(target_name,t)
 sp=pitch(sw[:,src.names['Head'],:3,:3]@sr);tp=pitch(tw[:,j,:3,:3]@tr)
 diff=sp-tp
 # Calibrate only the head orientation; preserve timing, neck movement, and all other transforms.
 qs=[];after=[]
 for k,d in enumerate(diff):
  world=R.from_rotvec([np.deg2rad(d),0,0])*R.from_matrix(tw[k,j,:3,:3]);local=R.from_matrix(tw[k,pj,:3,:3]).inv()*world
  q=local.as_quat()
  if qs and np.dot(qs[-1],q)<0:q=-q
  qs.append(q);after.append(float(pitch(world.as_matrix()@tr)))
 qs=np.array(qs,dtype='<f4')
 # Existing full-rate rotation accessor is unique to this channel.
 ch=next(c for c in a['channels'] if c['target']['node']==j and c['target']['path']=='rotation')
 sam=a['samplers'][ch['sampler']];assert len(g.acc(sam['input']))==len(t)
 acc=D['accessors'][sam['output']];view=D['bufferViews'][acc['bufferView']];off=view.get('byteOffset',0)+acc.get('byteOffset',0)
 assert acc['count']==len(qs) and acc['type']=='VEC4';buf[off:off+qs.nbytes]=qs.tobytes()
 report[n]={'source_pitch_range_deg':[float(sp.min()),float(sp.max())],'before_pitch_range_deg':[float(tp.min()),float(tp.max())],'after_pitch_range_deg':[min(after),max(after)],'max_head_pitch_error_before_deg':float(np.max(abs(diff))),'max_head_pitch_error_after_deg':float(np.max(abs(np.array(after)-sp)))}
def pack(path,doc,buf):
 raw=json.dumps(doc,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4)
 with open(path,'wb') as f:
  f.write(struct.pack('<4sII',b'glTF',2,12+8+len(raw)+8+len(buf)));f.write(struct.pack('<II',len(raw),0x4e4f534a));f.write(raw);f.write(struct.pack('<II',len(buf),0x004e4942));f.write(buf)
pack(out,D,buf);new=GLB(out);assert new.d==g.d
# Validate all nonhead rotations and root position unchanged byte-for-byte.
for a in D['animations']:
 for ch in a['channels']:
  if ch['target']['node']==j and ch['target']['path']=='rotation':continue
  ai=a['samplers'][ch['sampler']]['output'];assert np.array_equal(new.acc(ai),g.acc(ai))
p,w,tri,e,joints,inv,ix,mp=data(g);mb,l=animation(g,joints,inv);ma,_=animation(new,joints,inv)
before,_=evaluate(p,w,tri,e,mb,l);post,_=evaluate(p,w,tri,e,ma,l)
# Track only neck/head region separately; preserve remaining body.
em=p[e].mean(axis=1);lens=np.linalg.norm(p[e[:,0]]-p[e[:,1]],axis=1);valid=(lens>1e-5)&(em[:,1]>1.37)&(abs(em[:,0])<.13)
from skin_metrics import deform
for tag,m in [('before',mb),('after',ma)]:
 v=deform(p,w,m);ratio=np.linalg.norm(v[:,e[valid,0]]-v[:,e[valid,1]],axis=2)/lens[valid];report['neck_'+tag]={'p99':float(np.percentile(ratio,99)),'max':float(ratio.max()),'p01':float(np.percentile(ratio,1))}
report['rest_mesh_and_other_channels_unchanged']=True
out.with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
