"""Read existing glTF humanoid skeleton and replace animation list in a copy.
No vertex, skin, inverse-bind, material or node changes."""
import json,struct,copy,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
ROLES=['pelvis','spine','chest','neck','head']+[b+'.'+s for s in ('L','R') for b in ('clavicle','upper_arm','forearm','hand','thigh','shin','foot')]
def read_glb(path):
 with open(path,'rb') as f:
  magic,version,size=struct.unpack('<4sII',f.read(12));l,t=struct.unpack('<II',f.read(8));j=json.loads(f.read(l));bl,bt=struct.unpack('<II',f.read(8));b=f.read(bl)
 assert magic==b'glTF' and version==2 and len(b)==bl and len(j['buffers'])==1
 return j,b
def local(n):
 if 'matrix' in n:return np.array(n['matrix'],float).reshape(4,4).T
 A=np.eye(4);A[:3,:3]=Rotation.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()@np.diag(n.get('scale',[1,1,1]));A[:3,3]=n.get('translation',[0,0,0]);return A
class Rig:
 def __init__(self,path,mapping=None):
  self.doc,self.buf=read_glb(path);self.nodes=self.doc['nodes'];self.parents={c:i for i,n in enumerate(self.nodes) for c in n.get('children',[])};self.names={n.get('name'):i for i,n in enumerate(self.nodes)}
  self.role={r:self.names[(mapping or {}).get(r,r)] for r in ROLES};self.joints=self.doc['skins'][0]['joints'];assert set(self.role.values())<=set(self.joints)
  self.rest={};self.local={i:local(n) for i,n in enumerate(self.nodes)}
  def calc(i):
   if i not in self.rest:self.rest[i]=calc(self.parents[i])@self.local[i] if i in self.parents else self.local[i]
   return self.rest[i]
  for i in range(len(self.nodes)):calc(i)
  self.restrot={i:Rotation.from_matrix(self.rest[i][:3,:3]) for i in self.rest}
  self.pos={r:self.rest[i][:3,3] for r,i in self.role.items()}
  p=self.pos;self.leg=np.mean([np.linalg.norm(p['thigh.'+s]-p['shin.'+s])+np.linalg.norm(p['shin.'+s]-p['foot.'+s]) for s in ('L','R')])
  self.order=[]
  def visit(i):
   self.order.append(i)
   for c in self.nodes[i].get('children',[]):visit(c)
  for i in range(len(self.nodes)):
   if i not in self.parents:visit(i)
 def save(self,path,times,rot,root):
  j=copy.deepcopy(self.doc);b=bytearray(self.buf);views=j['bufferViews'];acc=j['accessors'];anim={'name':'HRLX_Motion','samplers':[],'channels':[]}
  def array(a):
   a=np.ascontiguousarray(a,dtype='<f4');a=a.reshape(len(a),-1);b.extend(b'\0'*(-len(b)%4));start=len(b);raw=a.tobytes();b.extend(raw);idx=len(views);views.append({'buffer':0,'byteOffset':start,'byteLength':len(raw)});k=len(acc)
   acc.append({'bufferView':idx,'componentType':5126,'count':len(a),'type':{1:'SCALAR',3:'VEC3',4:'VEC4'}[a.shape[1]],'min':a.min(0).tolist(),'max':a.max(0).tolist()});return k
  t=array(times)
  def attach(i,key,values):
   k=len(anim['samplers']);anim['samplers'].append({'input':t,'output':array(values),'interpolation':'LINEAR'});anim['channels'].append({'sampler':k,'target':{'node':i,'path':key}})
  for idx,vals in rot.items():
   q=np.array(vals,float)
   for i in range(1,len(q)):
    if q[i]@q[i-1]<0:q[i]*=-1
   attach(idx,'rotation',q)
  attach(self.role['pelvis'],'translation',root)
  j['animations']=[anim];j['buffers'][0]['byteLength']=len(b)
  r=json.dumps(j,separators=(',',':')).encode();r+=b' '*(-len(r)%4);b.extend(b'\0'*(-len(b)%4))
  assert b[:len(self.buf)]==self.buf
  with open(path,'wb') as f:f.write(struct.pack('<4sII',b'glTF',2,12+8+len(r)+8+len(b)));f.write(struct.pack('<II',len(r),0x4e4f534a));f.write(r);f.write(struct.pack('<II',len(b),0x004e4942));f.write(b)
  out,bb=read_glb(path);assert out['meshes']==self.doc['meshes'] and out['skins']==self.doc['skins'] and out['nodes']==self.doc['nodes'] and bb[:len(self.buf)]==self.buf
