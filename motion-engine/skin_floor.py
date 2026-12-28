"""Exact sampled glTF linear-blend skinning floor check; original mesh remains untouched."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from support import floor_lifts

DTYPES={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
SIZES={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}

def accessor(rig,k):
 a=rig.doc['accessors'][k];v=rig.doc['bufferViews'][a['bufferView']]
 if a.get('sparse'):raise ValueError('Sparse skin accessor unsupported')
 dt=np.dtype(DTYPES[a['componentType']]);n=SIZES[a['type']]
 offset=v.get('byteOffset',0)+a.get('byteOffset',0)
 arr=np.ndarray((a['count'],n),dtype=dt,buffer=rig.buf,offset=offset,strides=(v.get('byteStride',n*dt.itemsize),dt.itemsize)).copy()
 if a.get('normalized') and dt.kind in 'iu':
  arr=arr.astype(float)/np.iinfo(dt).max
  if dt.kind=='i':arr=np.maximum(-1.,arr)
 return arr

class SkinEvaluator:
 def __init__(self,rig):
  self.rig=rig;self.parts=[];self.support_vertices={}
  for node in rig.nodes:
   if 'mesh' not in node or 'skin' not in node:continue
   skin=rig.doc['skins'][node['skin']];js=skin['joints']
   inv=accessor(rig,skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1) if 'inverseBindMatrices'in skin else np.repeat(np.eye(4)[None],len(js),axis=0)
   for p in rig.doc['meshes'][node['mesh']]['primitives']:
    attr=p['attributes']
    if not all(k in attr for k in ['POSITION','JOINTS_0','WEIGHTS_0']):continue
    xyz=accessor(rig,attr['POSITION']).astype(float)
    j=accessor(rig,attr['JOINTS_0']).astype(int);wt=accessor(rig,attr['WEIGHTS_0']).astype(float)
    if 'JOINTS_1'in attr and 'WEIGHTS_1'in attr:
     j=np.concatenate([j,accessor(rig,attr['JOINTS_1']).astype(int)],1);wt=np.concatenate([wt,accessor(rig,attr['WEIGHTS_1']).astype(float)],1)
    wt/=np.maximum(wt.sum(1,keepdims=True),1e-12)
    if np.any(j>=len(js)) or np.any(j<0):raise ValueError('Invalid joint indices')
    # Precompute homogeneous bind points and weight; no vertex positions will be changed.
    hom=np.c_[xyz,np.ones(len(xyz))]
    points=np.einsum('nvij,nj->nvi',inv[j],hom)*wt[:,:,None]
    self.parts.append((js,j,points))
    W=np.stack([rig.rest[node_id] for node_id in js])
    rest=np.einsum('nvij,nvj->nvi',W[j],points).sum(1)[:,:3]
    for role in ('foot.L','foot.R','hand.L','hand.R'):
     node_id=rig.role[role]
     if node_id not in js:continue
     select=(wt*(j==js.index(node_id))).sum(1)>.65
     if select.any():
      relative=rest[select]-rig.pos[role]
      self.support_vertices.setdefault(role,[]).append(relative)

  if not self.parts:raise ValueError('No supported skinned geometry')
 def contact_height(self,role,rotation,clearance=.001):
  clouds=self.support_vertices.get(role,[])
  if not clouds:return float(self.rig.pos[role][1]) if role.startswith('foot') else .035
  relative=np.concatenate(clouds);delta=rotation*self.rig.restrot[self.rig.role[role]].inv()
  return float(max(clearance,clearance-delta.apply(relative)[:,1].min()))
 def min_y(self,M):
  mn=np.inf
  for js,j,points in self.parts:
   rows=np.stack([M[k][1] for k in js])
   y=np.einsum('nvi,nvi->n',rows[j],points)
   mn=min(mn,float(y.min()))
  return mn

def matrices(rig,rot,root,i,alpha=0.):
 M={}
 for j in rig.order:
  A=rig.local[j].copy()
  if j in rot:
   q=np.asarray(rot[j])
   r=Rotation.from_quat(q[i]) if not alpha else Slerp([0,1],Rotation.from_quat(q[i:i+2]))([alpha])[0]
   A[:3,:3]=r.as_matrix()@np.diag(np.linalg.norm(A[:3,:3],axis=0))
  if j==rig.role['pelvis']:
   A[:3,3]=root[i] if not alpha else (1-alpha)*root[i]+alpha*root[i+1]
  p=rig.parents.get(j);M[j]=M[p]@A if p in M else A
 return M

def enforce_floor(rig,motion,clearance=.001,evaluator=None):
 e=evaluator or SkinEvaluator(rig);root=motion['root_local'];rot=motion['rot'];n=len(root)
 keys=np.array([e.min_y(matrices(rig,rot,root,i)) for i in range(n)])
 mid=np.array([e.min_y(matrices(rig,rot,root,i,.5)) for i in range(n-1)])
 # Applying equal root height translation to both ends raises their midpoint exactly.
 lift=floor_lifts(keys,clearance)
 needed=floor_lifts(mid,clearance)
 lift[:-1]=np.maximum(lift[:-1],needed);lift[1:]=np.maximum(lift[1:],needed)
 # Small smooth envelope above the hard minima, never lowers a required correction.
 for i in range(1,n):lift[i]=max(lift[i],lift[i-1]*.52)
 for i in range(n-2,-1,-1):lift[i]=max(lift[i],lift[i+1]*.52)
 parent=rig.parents.get(rig.role['pelvis'])
 for i,dy in enumerate(lift):
  if dy<=0:continue
  M=matrices(rig,rot,root,i);P=M[parent][:3,:3] if parent in M else np.eye(3)
  root[i]+=np.linalg.solve(P,[0,dy,0])
  for p in motion['joints'][i].values():p[1]+=float(dy)
 after=np.array([e.min_y(matrices(rig,rot,root,i)) for i in range(n)])
 aftermid=np.array([e.min_y(matrices(rig,rot,root,i,.5)) for i in range(n-1)])
 motion['floor_quality']={'checked_skinned_parts':len(e.parts),'samples':int(n+len(mid)),'min_y_before_m':float(min(keys.min(),mid.min())),'min_y_after_m':float(min(after.min(),aftermid.min())),'maximum_root_lift_m':float(lift.max()),'mean_root_lift_m':float(lift.mean()),'scope':'keyframes and midpoint samples of skinned geometry; not a collision/terrain solver'}
 return motion
