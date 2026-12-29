import json,struct,numpy as np,sys
from scipy.spatial.transform import Rotation as R,Slerp
class GLB:
 def __init__(self,path):
  self.path=path
  with open(path,'rb') as f:
   f.read(12);n,_=struct.unpack('<II',f.read(8));self.d=json.loads(f.read(n));n,_=struct.unpack('<II',f.read(8));self.bin=f.read(n)
  self.nodes=self.d['nodes'];self.names={n.get('name',''):i for i,n in enumerate(self.nodes)}
  self.parents={c:i for i,n in enumerate(self.nodes) for c in n.get('children',[])}
  self.anim={a['name']:a for a in self.d['animations']}
  self.rest=self.local()
 def acc(self,i):
  a=self.d['accessors'][i];v=self.d['bufferViews'][a['bufferView']]
  n={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
  dtype={5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']];offs=v.get('byteOffset',0)+a.get('byteOffset',0)
  return np.frombuffer(self.bin,dtype=dtype,count=a['count']*n,offset=offs).reshape(-1,n)
 def local(self):
  a=[]
  for n in self.nodes:
   m=np.eye(4)
   if 'matrix' in n:m=np.array(n['matrix']).reshape(4,4).T
   else:
    m[:3,:3]=R.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()@np.diag(n.get('scale',[1,1,1]))
    m[:3,3]=n.get('translation',[0,0,0])
   a.append(m)
  return np.array(a)
 def world(self,local):
  w=np.zeros_like(local);done=set()
  def rec(i):
   if i in done:return w[i]
   w[i]=rec(self.parents[i])@local[i] if i in self.parents else local[i]
   done.add(i);return w[i]
  for i in range(len(local)):rec(i)
  return w
 def channels(self,name,ts):
  a=self.anim[name];res={}
  for k in a['channels']:
   s=a['samplers'][k['sampler']];t=self.acc(s['input']).ravel();v=self.acc(s['output']);path=k['target']['path'];node=k['target']['node']
   x=np.clip(ts,t[0],t[-1])
   if len(t)==1:y=np.repeat(v,len(x),axis=0)
   elif s.get('interpolation','LINEAR')=='STEP':y=v[np.clip(np.searchsorted(t,x,side='right')-1,0,len(v)-1)]
   elif path=='rotation':y=Slerp(t,R.from_quat(v))(x).as_quat()
   else:y=np.stack([np.interp(x,t,v[:,j]) for j in range(v.shape[1])],axis=1)
   res[node,path]=y
  return res
 def poses(self,name,ts):
  c=self.channels(name,ts);result=[]
  for f in range(len(ts)):
   local=self.rest.copy()
   for i,n in enumerate(self.nodes):
    if (i,'rotation') in c or (i,'scale') in c:
     rot=c[i,'rotation'][f] if (i,'rotation') in c else n.get('rotation',[0,0,0,1])
     scale=c[i,'scale'][f] if (i,'scale') in c else n.get('scale',[1,1,1])
     local[i,:3,:3]=R.from_quat(rot).as_matrix()@np.diag(scale)
    if (i,'translation') in c:local[i,:3,3]=c[i,'translation'][f]
   result.append(self.world(local))
  return np.array(result)
 def skin(self,world):
  skin=self.d['skins'][0];j=skin['joints'];inv=self.acc(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
  m=next(n for n in self.nodes if n.get('skin')==0);prim=self.d['meshes'][m['mesh']]['primitives'][0];a=prim['attributes'];p=self.acc(a['POSITION']);jo=self.acc(a['JOINTS_0']);we=self.acc(a['WEIGHTS_0']);h=np.c_[p,np.ones(len(p))]
  mat=world[j]@inv
  posed=np.sum(np.einsum('vkij,vj->vki',mat[jo],h)*we[:,:,None],axis=1)
  return posed[:,:3]
def vec(p,g,a,b):
 v=p[:,g.names[b],:3,3]-p[:,g.names[a],:3,3];return v/np.linalg.norm(v,axis=1,keepdims=True)
def report(src,dst,prefix):
 result={}
 for name in ['Idle_Loop','Walk_Loop','Jog_Fwd_Loop']:
  a=src.anim[name];b=dst.anim[prefix+name]
  t=src.acc(a['samplers'][0]['input']).ravel();duration=max(dst.acc(s['input'])[-1,0] for s in b['samplers'])
  ps=src.poses(name,t);pt=dst.poses(prefix+name,t/t[-1]*duration)
  row={'source_samples':len(t),'source_duration':float(t[-1]),'target_duration':float(duration),'angles':{}}
  pairs=[('pelvis','spine_01'),('spine_01','spine_02'),('spine_02','spine_03'),('spine_03','neck_01'),('neck_01','Head')]
  for s in 'lr':
   pairs += [(a+'_'+s,b+'_'+s) for a,b in [('clavicle','upperarm'),('upperarm','lowerarm'),('lowerarm','hand'),('thigh','calf'),('calf','foot'),('foot','ball')]]
  for a,b in pairs:
   v=vec(ps,src,a,b);w=vec(pt,dst,a,b);angle=np.rad2deg(np.arccos(np.clip(np.sum(v*w,axis=1),-1,1)))
   row['angles'][a]=[round(float(np.mean(angle)),2),round(float(np.max(angle)),2)]
  for label,g,p in [('source',src,ps),('target',dst,pt)]:
   vert=g.skin(g.world(g.rest));footmask=(vert[:,1]<.12)
   feet=[]
   for w in p:
    v=g.skin(w)[footmask];feet.append([float(np.min(v[v[:,0]>0,1])) if np.any(v[:,0]>0) else 0,float(np.min(v[v[:,0]<0,1])) if np.any(v[:,0]<0) else 0])
   feet=np.array(feet)
   row[label+'_floor_range_m']=[round(float(np.min(feet)),4),round(float(np.max(np.min(feet,axis=1))),4)]
   row[label+'_floor_min_p05_m']=round(float(np.percentile(np.min(feet,axis=1),5)),4)
  result[name]=row
 return result
if __name__=='__main__':
 src=GLB(sys.argv[1]);dst=GLB(sys.argv[2]);r=report(src,dst,sys.argv[3]);print(json.dumps(r,indent=2))
