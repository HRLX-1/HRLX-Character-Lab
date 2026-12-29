import numpy as np,json,sys
from motion_compare import GLB
from scipy.sparse import coo_matrix
def data(g):
 sk=g.d['skins'][0];j=sk['joints'];m=next(n for n in g.nodes if n.get('skin')==0);pr=g.d['meshes'][m['mesh']]['primitives'][0];a=pr['attributes'];p=g.acc(a['POSITION']);jo=g.acc(a['JOINTS_0']);we=g.acc(a['WEIGHTS_0']);tri=g.acc(pr['indices']).reshape(-1,3);inv=g.acc(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
 # Weld by coordinates only for measuring duplicated glTF seam vertices.
 _,ix,mp=np.unique(np.rint(p/1e-6).astype(np.int64),axis=0,return_index=True,return_inverse=True)
 w=np.zeros((len(p),len(j)));np.add.at(w,(np.arange(len(p))[:,None],jo),we)
 edges=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
 return p,w,tri,edges,j,inv,ix,mp
def animation(g,j,inv,step=1):
 mats=[];labels=[]
 for name,a in g.anim.items():
  t=g.acc(a['samplers'][0]['input']).ravel()[::step]
  for i,w in enumerate(g.poses(name,t)):mats.append(w[j]@inv);labels.append((name,float(t[i])))
 return np.array(mats),labels
def deform(p,w,mats):
 h=np.c_[p,np.ones(len(p))];return np.einsum('fjab,vb,vj->fva',mats[:,:,:3,:],h,w,optimize=True)
def evaluate(p,w,tri,edges,mats,labels,regions=True):
 pose=deform(p,w,mats)
 lens=np.linalg.norm(p[edges[:,0]]-p[edges[:,1]],axis=1);valid=lens>1e-5
 ratios=np.linalg.norm(pose[:,edges[:,0]]-pose[:,edges[:,1]],axis=2)[:,valid]/lens[valid]
 emid=p[edges[valid]].mean(axis=1)
 def stat(r):
  return [float(np.percentile(r,99)),float(np.max(r)),int(np.sum(r>2)),float(np.percentile(r,1)),int(np.sum(r<.5))]
 result={}
 for name in sorted(set(n for n,t in labels)):
  mask=[i for i,(n,t) in enumerate(labels) if n==name];result[name]=stat(ratios[mask])
 if regions:
  mid=emid;parts={'shoulder':(abs(mid[:,0])>.12)&(abs(mid[:,0])<.25)&(mid[:,1]>1.18)&(mid[:,1]<1.40),'elbow':(abs(mid[:,0])>.23)&(abs(mid[:,0])<.35)&(mid[:,1]>1.02)&(mid[:,1]<1.18),'hip':(mid[:,1]>.72)&(mid[:,1]<.95)&(abs(mid[:,0])<.22),'knee':(mid[:,1]>.38)&(mid[:,1]<.59),'ankle':(mid[:,1]>.035)&(mid[:,1]<.15),'hand':(abs(mid[:,0])>.32)&(mid[:,1]<.94)}
  result['regions']={n:stat(ratios[:,mask]) for n,mask in parts.items()}
  worst=ratios.max(axis=0);idx=np.argsort(worst)[-12:][::-1]
  result['worst_edges']=[{'point':mid[i].tolist(),'stretch':float(worst[i]),'frame':labels[int(np.argmax(ratios[:,i]))]} for i in idx]
 return result,pose
if __name__=='__main__':
 g=GLB(sys.argv[1]);p,w,tri,e,j,inv,ix,mp=data(g);m,l=animation(g,j,inv)
 r,_=evaluate(p,w,tri,e,m,l);print(json.dumps(r,indent=2))
