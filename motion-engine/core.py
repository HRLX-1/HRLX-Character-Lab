"""Pose cleaning and constraints independent of video, mesh and LLM."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation
def unit(v):
 v=np.asarray(v,float);n=np.linalg.norm(v)
 return v/max(n,1e-9)
def rotation_between(a,b):
 a=unit(a);b=unit(b);d=np.clip(a@b,-1,1);cross=np.cross(a,b)
 if d>1-1e-9:return Rotation.identity()
 if d< -1+1e-9:
  axis=unit(np.cross(a,np.eye(3)[np.argmin(abs(a))]));return Rotation.from_rotvec(axis*np.pi)
 return Rotation.from_rotvec(unit(cross)*np.arctan2(np.linalg.norm(cross),d))
def smooth_track(p,c,fps, sigma_seconds=.045):
 p=np.asarray(p,float);c=np.asarray(c,float);n=len(p);valid=(c>.35)&np.isfinite(p).all(1)
 if valid.sum()<2:raise ValueError('Insufficient visible observations')
 t=np.arange(n);out=np.stack([np.interp(t,t[valid],p[valid,k]) for k in range(p.shape[1])],1)
 # robust local median catches isolated outliers, not broad deliberate motion
 med=median_filter(out,size=(3,1),mode='nearest')
 dev=np.linalg.norm(out-med,axis=1);thr=max(np.median(dev)*6,.015)
 out[(dev>thr)&(c<.75)]=med[(dev>thr)&(c<.75)]
 return gaussian_filter1d(out,max(.35,sigma_seconds*fps),axis=0,mode='nearest')
def contact_runs(mask,min_frames=3):
 padded=np.r_[False,np.asarray(mask,bool),False].astype(int);changes=np.diff(padded)
 return [(int(a),int(b)) for a,b in zip(np.where(changes==1)[0],np.where(changes==-1)[0]) if b-a>=min_frames]
def ik_knee(h,target,pole,l1,l2):
 h=np.asarray(h);target=np.asarray(target);u=unit(target-h)
 if np.linalg.norm(u)<.5:u=np.array([0,-1,0.])
 d=np.clip(np.linalg.norm(target-h),abs(l1-l2)+1e-5,l1+l2-1e-5);a=h+u*d
 along=(l1*l1-l2*l2+d*d)/(2*d);height=np.sqrt(max(0,l1*l1-along*along))
 b=pole-h; b-=u*(b@u)
 if np.linalg.norm(b)<1e-6:b=np.cross(u,np.eye(3)[np.argmin(abs(u))])
 return h+u*along+unit(b)*height,a
def apply_corrections(p,c,pix,notes):
 for note in notes:
  f,j=note['frame'],note['joint']
  if not (0<=f<len(p) and 0<=j<33):raise ValueError('Correction index out of range')
  if 'world' in note:p[f,j]=np.asarray(note['world'],float)
  if 'pixel' in note:pix[f,j]=np.asarray(note['pixel'],float)
  c[f,j]=1
def frame_basis(across,up):
 x=unit(across);y=unit(up-x*(up@x));z=unit(np.cross(x,y))
 if np.linalg.norm(z)<.5:raise ValueError('Degenerate torso observation')
 return Rotation.from_matrix(np.stack([x,y,z],1))
