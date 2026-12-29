import json,struct,sys,pathlib,copy
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d
from motion_compare import GLB,report
names=['Idle_Loop','Walk_Loop','Jog_Fwd_Loop']
src=GLB(sys.argv[1]);base=GLB(sys.argv[2]);out=pathlib.Path(sys.argv[3]);out.mkdir(exist_ok=True,parents=True)
def pack(path,doc,bin):
 raw=json.dumps(doc,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4);bin+=b'\0'*((-len(bin))%4)
 with open(path,'wb') as f:
  f.write(struct.pack('<4sII',b'glTF',2,12+8+len(raw)+8+len(bin)));f.write(struct.pack('<II',len(raw),0x4e4f534a));f.write(raw);f.write(struct.pack('<II',len(bin),0x004e4942));f.write(bin)
def append(doc,buf,values,typ):
 x=np.array(values,dtype='<f4');bytes_=x.tobytes();buf+=b'\0'*((-len(buf))%4);off=len(buf);buf+=bytes_
 vi=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':len(bytes_)})
 a={'bufferView':vi,'componentType':5126,'count':len(x),'type':typ}
 if typ=='SCALAR':a.update(min=[float(x.min())],max=[float(x.max())])
 ai=len(doc['accessors']);doc['accessors'].append(a);return ai
D=copy.deepcopy(base.d);buf=bytearray(base.bin);D['animations']=[]
src_rest=src.world(src.rest);dst_rest=base.world(base.rest)
joint_names=[base.nodes[i]['name'] for i in base.d['skins'][0]['joints']]
assert set(joint_names)==set(src.nodes[i]['name'] for i in src.d['skins'][0]['joints'])
# Existing V8.2 bind mesh and original skin are retained byte for byte.
skinrest=base.skin(dst_rest);srcrest=src.skin(src_rest)
smask=srcrest[:,1]<.12;tmask=skinrest[:,1]<.12
h_ratio=(skinrest[:,1].max()-skinrest[:,1].min())/(srcrest[:,1].max()-srcrest[:,1].min())
def floor(g,w,mask):return np.min(g.skin(w)[mask,1])
def rot(m):return R.from_matrix(m[:3,:3])
def depth(g,i):
 d=0
 while i in g.parents:d+=1;i=g.parents[i]
 return d
ordered=sorted(joint_names,key=lambda n:depth(base,base.names[n]))
details={}
for name in names:
 original=src.anim[name]
 # Exact union of original glTF timestamps; source is sampled at 30 Hz.
 times=np.unique(np.concatenate([src.acc(s['input']).ravel() for s in original['samplers']]))
 source_world=src.poses(name,times)
 old0=base.poses('V8_2_'+name,np.array([0.]))[0]
 # Reference-to-target orientation offsets from the verified V8.2 starting pose.
 # V8.2's local finger proportions and skin are unchanged.
 correction={n:rot(source_world[0,src.names[n]]).inv()*rot(old0[base.names[n]]) for n in ordered}
 # Root and pelvis translations in world coordinates. Preserve target proportions.
 local_poses=[];world_poses=[]
 for sw in source_world:
  loc=base.rest.copy();w=base.world(loc)
  for n in ordered:
   j=base.names[n];s=src.names[n];p=base.parents.get(j)
   parent=w[p] if p is not None else np.eye(4)
   desired=rot(sw[s])*correction[n]
   localrot=rot(parent).inv()*desired
   scale=base.nodes[j].get('scale',[1,1,1])
   loc[j,:3,:3]=localrot.as_matrix()@np.diag(scale)
   if n in ('root','pelvis'):
    xyz=dst_rest[j,:3,3]+(sw[s,:3,3]-src_rest[s,:3,3])*h_ratio
    loc[j,:3,3]=(np.linalg.inv(parent)@np.r_[xyz,1])[:3]
   w[j]=parent@loc[j]
  w=base.world(loc);local_poses.append(loc);world_poses.append(w)
 # Match reference vertical support trajectory, after allowing different body height.
 # Smooth the measured difference to avoid introducing a discontinuity at alternating stance.
 delta=np.array([floor(src,sw,smask)*h_ratio-floor(base,tw,tmask) for sw,tw in zip(source_world,world_poses)])
 if name.endswith('_Loop') and len(delta)>2:
  unique=delta[:-1].copy();unique[0]=(delta[0]+delta[-1])*.5
  smooth=gaussian_filter1d(unique,1.0,mode='wrap');smooth=np.r_[smooth,smooth[0]]
 else:smooth=gaussian_filter1d(delta,1.0,mode='nearest')
 j=base.names['pelvis'];p=base.parents[j]
 for k,(loc,w) in enumerate(zip(local_poses,world_poses)):
  loc[j,:3,3]+=np.linalg.inv(w[p,:3,:3])@np.array([0,smooth[k],0])
 local_poses=np.array(local_poses)
 channels=[];samplers=[];ti=append(D,buf,times,'SCALAR')
 for n in ordered:
  j=base.names[n];m=local_poses[:,j,:3,:3];scale=np.asarray(base.nodes[j].get('scale',[1,1,1]))
  qs=R.from_matrix(m/scale[None,None,:]).as_quat()
  for k in range(1,len(qs)):
   if np.dot(qs[k-1],qs[k])<0:qs[k]*=-1
  oi=append(D,buf,qs,'VEC4');samplers.append({'input':ti,'output':oi,'interpolation':'LINEAR'});channels.append({'sampler':len(samplers)-1,'target':{'node':j,'path':'rotation'}})
  if n in ('root','pelvis'):
   oi=append(D,buf,local_poses[:,j,:3,3],'VEC3');samplers.append({'input':ti,'output':oi,'interpolation':'LINEAR'});channels.append({'sampler':len(samplers)-1,'target':{'node':j,'path':'translation'}})
 D['animations'].append({'name':'V8_3_'+name,'channels':channels,'samplers':samplers})
 details[name]={'source_samples':len(times),'duration':float(times[-1]),'pelvis_vertical_correction_min_m':float(smooth.min()),'pelvis_vertical_correction_max_m':float(smooth.max())}
D['buffers'][0]['byteLength']=len(buf)
path=out/'V8_3_Synchronized.glb';pack(path,D,bytes(buf))
new=GLB(path)
before=report(src,base,'V8_2_');after=report(src,new,'V8_3_')
for n in names:
 assert abs(after[n]['target_duration']-after[n]['source_duration'])<1e-6
 assert max(x[1] for x in after[n]['angles'].values())<1.0,(n,after[n]['angles'])
# All original mesh, skin, materials and morph accessors remain unchanged.
for key in ('meshes','skins','materials','nodes'):
 assert new.d[key]==base.d[key]
assert new.bin[:len(base.bin)]==base.bin
(out/'motion_report.json').write_text(json.dumps({'status':'HOLD','before':before,'after':after,'calibration':details,'mesh_and_skin_bytes_preserved':True},indent=2))
print(json.dumps({'before':{n:{'max_angle':max(x[1] for x in before[n]['angles'].values()),'floor':before[n]['target_floor_range_m']} for n in names},'after':{n:{'max_angle':max(x[1] for x in after[n]['angles'].values()),'floor':after[n]['target_floor_range_m']} for n in names},'calibration':details},indent=2))
