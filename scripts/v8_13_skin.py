import numpy as np,json,sys
from scipy.sparse import coo_matrix
from scipy.optimize import minimize
from motion_compare import GLB
from skin_metrics import data,animation,evaluate
g=GLB(sys.argv[1]);p,w,tri,e,j,inv,ix,mp=data(g);m,l=animation(g,j,inv,step=3)
P=p[ix];W=w[ix];N=len(P)
E=np.unique(np.sort(mp[e],axis=1),axis=0);E=E[E[:,0]!=E[:,1]]
L=np.linalg.norm(P[E[:,0]]-P[E[:,1]],axis=1);E=E[L>1e-5];L=L[L>1e-5]
x=np.abs(P[:,0]);y=P[:,1]
# Only anatomical joint neighborhoods, not hands, head, feet or general torso.
rest=g.world(g.rest);lo=rest[g.names['spine_03'],1,3];hi=rest[g.names['Head'],1,3]
mask=(x<.22)&(y>lo-.10)&(y<hi-.015)
vary=np.where(mask)[0]
edge_mask=np.any(np.isin(E,vary),axis=1);Ee=E[edge_mask];L=L[edge_mask]
nodes=np.unique(Ee);rev=np.full(N,-1);rev[nodes]=np.arange(len(nodes));ee=rev[Ee];vv=rev[vary]
V=len(nodes);F=len(m);K=len(ee)
B=coo_matrix((np.r_[np.ones(K),-np.ones(K)],(np.tile(np.arange(K),2),np.r_[ee[:,0],ee[:,1]])),shape=(K,V)).tocsr()
ids=np.argsort(-W[nodes],axis=1)[:,:4]
# Allow previously absent anatomical influences, choosing candidates from nearby surface vertices.
from scipy.spatial import cKDTree
_,near=cKDTree(P).query(P[nodes],k=16)
prior=W[near].mean(axis=1)
for v in vv:
 ids[v]=np.argsort(-(W[nodes[v]]+.35*prior[v]))[:4]
w0=np.take_along_axis(W[nodes],ids,axis=1);w0/=w0.sum(axis=1,keepdims=True)
w0[vv]=.98*w0[vv]+.02/4
h=np.c_[P[nodes],np.ones(V)]
Q=np.einsum('fvkab,vb->fvka',m[:,ids,:3,:],h,optimize=True)
base=np.einsum('fvka,vk->fva',Q,w0)
# Weight gradient regularizer plus explicit position drift regularizer.
q0=np.log(np.maximum(w0[vv],1e-9));allowed=np.ones_like(w0[vv],dtype=bool)
edge_weight=np.clip(np.sqrt(L/np.median(L)),.2,2.)
nloss=F*K
def loss(z):
 z=z.reshape(-1,4);z=np.where(allowed,z,-50.);z-=z.max(axis=1,keepdims=True);ww=np.exp(z);ww/=ww.sum(axis=1,keepdims=True)
 w=w0.copy();w[vv]=ww
 pose=np.einsum('fvka,vk->fva',Q,w)
 diff=pose[:,ee[:,0]]-pose[:,ee[:,1]]
 d=np.sqrt(np.sum(diff*diff,axis=2)+1e-14)
 log=np.log(d/L[None,:])
 # Huber-like cost keeps small natural strains but emphasizes larger anomalies.
 val=np.sum(edge_weight[None,:]*(log**2+0.7*log**4))/nloss
 gd=(2*log+2.8*log**3)*edge_weight[None,:]/nloss
 edg=(gd/(d*d))[:,:,None]*diff
 pg=(B.T@edg.transpose(1,0,2).reshape(K,F*3)).reshape(V,F,3).transpose(1,0,2)
 dr=pose[:,vv]-base[:,vv]
 # penalize deviations in posed shape, approximately 3 cm scale; keep skin local.
 reg=.035*np.mean(np.sum(dr*dr,axis=-1))/(.03**2)
 pg[:,vv]+=.070*dr/(F*len(vv)*.03**2)
 dw=ww-w0[vv];regw=.18*np.mean(np.sum(dw*dw,axis=1))
 wg=np.einsum('fvka,fva->vk',Q[:,vv],pg[:,vv])+(.36/len(vv))*dw
 grad=ww*(wg-(wg*ww).sum(axis=1,keepdims=True));grad[~allowed]=0
 return val+reg+regw,grad.ravel()
print('optimization',len(vary),F,K,'initial',loss(q0.ravel())[0],flush=True)
res=minimize(loss,q0.ravel(),jac=True,method='L-BFGS-B',bounds=[(-20,8) if ok else (-20,-20) for ok in allowed.ravel()],options={'maxiter':65,'ftol':1e-9,'maxcor':6})
print('optimized',res.fun,res.nit,res.message,flush=True)
z=res.x.reshape(-1,4);z=np.where(allowed,z,-50.);z-=z.max(axis=1,keepdims=True);ww=np.exp(z);ww/=ww.sum(axis=1,keepdims=True)
new=W.copy();new[vary]=0
new[vary[:,None],ids[vv]]=ww
np.save(sys.argv[2],new[mp])
print('changed',np.sum(np.max(abs(new-W),axis=1)>.001),'max delta',np.max(abs(new-W)),flush=True)
r,_=evaluate(p,new[mp],tri,e,m,l);print(json.dumps(r,indent=2),flush=True)
