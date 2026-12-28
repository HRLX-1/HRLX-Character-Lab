"""Generic four-view inference, camera normalization and temporal hypothesis fusion.

All hypotheses are from the same video; no claim of calibrated multi-view depth.
"""
import numpy as np
from scipy.spatial.distance import cdist

PAIRS=[(1,4),(2,5),(3,6),(7,8),(9,10)]+[(i,i+1) for i in range(11,33,2)]
SWAP=np.arange(33)
for a,b in PAIRS: SWAP[a],SWAP[b]=b,a
BODY=np.arange(11,33)
BONES=[(11,12),(23,24),(11,23),(12,24),(11,13),(13,15),(12,14),(14,16),(23,25),(25,27),(24,26),(26,28)]

def mirror_pose(p):
 if p is None:return None
 pix=np.asarray(p['pixel'],float)[SWAP].copy();w=np.asarray(p['world'],float)[SWAP].copy()
 pix[:,0]=1-pix[:,0];w[:,0]*=-1
 return {'pixel':pix.tolist(),'world':w.tolist()}

def camera_correct(p,A,width,height):
 if p is None:return None
 pix=np.array(p['pixel'],float);w=np.array(p['world'],float)
 xy=np.c_[pix[:,:2]*[width,height],np.ones(33)]@np.asarray(A).T
 pix[:,:2]=xy[:,:2]/xy[:,2:]/[width,height]
 # Rotation of the image plane only. Camera pan/scale must not translate the hip-centred model.
 R=A[:2,:2];s=np.sqrt(abs(np.linalg.det(R)))
 if s>1e-6:w[:,:2]=w[:,:2]@(R/s).T
 return {'pixel':pix.tolist(),'world':w.tolist()}

def _cost(p,q,aspect):
 a,b=np.asarray(p['world']),np.asarray(q['world']);x,y=np.asarray(p['pixel']),np.asarray(q['pixel'])
 wa=np.maximum(.06,np.minimum(a[BODY,3],b[BODY,3]))
 wd=np.linalg.norm(a[BODY,:3]-b[BODY,:3],axis=1)
 pd=np.linalg.norm((x[BODY,:2]-y[BODY,:2])*[aspect,1],axis=1)
 return float(np.average(np.minimum(wd,.9)+1.4*np.minimum(pd,.5),weights=wa))

def fuse(tracks,fps,width,height):
 """Viterbi chooses a coherent whole-pose hypothesis; nearby consensus suppresses noisy joints."""
 n=len(tracks[0]);aspect=width/height
 if any(len(t)!=n for t in tracks):raise ValueError('Pass frame counts differ')
 choices=[];emissions=[];dev=[]
 for i in range(n):
  row=[(k,t[i]) for k,t in enumerate(tracks) if t[i] is not None]
  choices.append(row)
  costs=[]
  for k,p in row:
   a=np.asarray(p['world']);vis=np.mean(np.clip(a[BODY,3],0,1))
   # Prefer a complete pose near the consensus; one extreme pass should not dominate.
   diff=[_cost(p,q,aspect) for _,q in row]
   cost=float(np.median(diff))+.14*(1-vis)
   costs.append(cost)
  emissions.append(costs)
  if row:dev.append(float(np.median([_cost(p,q,aspect) for _,p in row for _,q in row])))
 out=[None]*n;selected=[None]*n
 i=0
 while i<n:
  if not choices[i]:i+=1;continue
  start=i; scores=np.asarray(emissions[i]); paths=[]
  while i+1<n and choices[i+1]:
   old=choices[i];i+=1;new=choices[i];trans=np.array([[_cost(p,q,aspect)+(.012 if k!=l else 0) for l,q in new] for k,p in old])
   v=scores[:,None]+.70*trans
   prev=np.argmin(v,axis=0);paths.append(prev);scores=np.asarray(emissions[i])+v[prev,np.arange(len(new))]
  j=int(np.argmin(scores))
  for f in range(i,start-1,-1):
   k,p=choices[f][j];selected[f]=k
   # Retain the selected 3-D hypothesis when other passes disagree; only blend locally close joints.
   wp=np.asarray(p['world'],float);pp=np.asarray(p['pixel'],float)
   ws=np.stack([q['world'] for _,q in choices[f]]);ps=np.stack([q['pixel'] for _,q in choices[f]])
   diff=np.linalg.norm(ws[:,:,:3]-wp[None,:,:3],axis=2)
   pd=np.linalg.norm((ps[:,:,:2]-pp[None,:,:2])*[aspect,1],axis=2)
   weights=np.clip(ws[:,:,3],.03,1)**2*np.exp(-.5*(diff/.085)**2-.5*(pd/.035)**2)
   denom=weights.sum(0);wp[:,:3]=np.sum(ws[:,:,:3]*weights[:,:,None],axis=0)/denom[:,None]
   pp[:,:3]=np.sum(ps[:,:,:3]*weights[:,:,None],axis=0)/denom[:,None]
   # A measured disagreement lowers confidence rather than hiding uncertainty.
   spread=np.sqrt(np.sum(weights*diff**2,axis=0)/denom)
   agree=np.mean((diff<.15)&(pd<.075),axis=0)
   conf=np.maximum(.04,np.max(ws[:,:,3]*(diff<.15),axis=0))*(.65+.35*agree)*np.exp(-spread/.25)
   wp[:,3]=pp[:,3]=conf
   out[f]={'world':wp.tolist(),'pixel':pp.tolist()}
   if f>start:j=int(paths[f-start-1][j])
  i+=1
 return out,{'passes':len(tracks),'selected_counts':{str(k):selected.count(k) for k in range(len(tracks))},'untracked_frames':selected.count(None),'disagreement_median':float(np.median(dev)) if dev else None,'disagreement_p90':float(np.percentile(dev,90)) if dev else None}

def camera_transforms(video,forward):
 """Background-only similarity transforms, with per-frame trustworthy-match indicators."""
 import cv2
 cap=cv2.VideoCapture(str(video));w=int(cap.get(3));h=int(cap.get(4));scale=min(1.,720/max(w,h))
 detector=cv2.SIFT_create(nfeatures=1200,contrastThreshold=.025)
 bf=cv2.BFMatcher();prev=None;A=np.eye(3);out=[];quality=[]
 for p in forward:
  ok,im=cap.read()
  if not ok:break
  gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
  if scale<1:gray=cv2.resize(gray,None,fx=scale,fy=scale)
  mask=np.full(gray.shape,255,np.uint8)
  if p:
   q=np.asarray(p['pixel']);valid=q[(q[:,3]>.3)&np.isfinite(q[:,:2]).all(1)]
   if len(valid)>5:
    xy=valid[:,:2]*[gray.shape[1],gray.shape[0]]
    lo=np.maximum(0,np.floor(xy.min(0)-.09*max(gray.shape))).astype(int)
    hi=np.minimum([gray.shape[1],gray.shape[0]],np.ceil(xy.max(0)+.09*max(gray.shape))).astype(int)
    if np.all(hi>lo):mask[lo[1]:hi[1],lo[0]:hi[0]]=0
  kp,des=detector.detectAndCompute(gray,mask)
  good=False;count=0
  if prev is not None and des is not None and prev[1] is not None and len(des)>2 and len(prev[1])>2:
   matches=bf.knnMatch(des,prev[1],k=2);m=[x[0] for x in matches if len(x)==2 and x[0].distance<.74*x[1].distance]
   if len(m)>=12:
    src=np.float32([kp[x.queryIdx].pt for x in m]);dst=np.float32([prev[0][x.trainIdx].pt for x in m])
    H,inl=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.5,maxIters=2000,confidence=.99)
    if H is not None and inl is not None:
     keep=inl.ravel().astype(bool);count=int(keep.sum());s=np.sqrt(abs(np.linalg.det(H[:,:2])))
     span=np.ptp(src[keep],axis=0) if count else np.zeros(2)
     if count>=12 and count/len(m)>=.45 and max(span)>.25*max(gray.shape) and .85<s<1.18 and np.linalg.norm(H[:,2])<.25*max(gray.shape):
      step=np.eye(3);step[:2]=H;step[:2,2]/=scale
      A=A@step;good=True
  out.append(A.copy());quality.append({'valid':good or prev is None,'inliers':count})
  prev=(kp,des)
 cap.release()
 if len(out)!=len(forward):raise ValueError('Camera frame count differs')
 return out,quality

def swap_labels(p):
 if p is None:return None
 return {k:(np.asarray(v)[SWAP].tolist() if k in ('pixel','world','stabilized_pixel') else v) for k,v in p.items()}

def repair_identity(poses,width,height):
 """Flag probable bilateral detector identity flips, not geometric mirroring."""
 out=list(poses);flags=[False]*len(poses);aspect=width/height;i=0
 while i<len(poses):
  if poses[i] is None:i+=1;continue
  start=i;scores=np.array([0.,.45]);paths=[]
  while i+1<len(poses) and poses[i+1] is not None:
   old=[poses[i],swap_labels(poses[i])];i+=1;new=[poses[i],swap_labels(poses[i])]
   cost=np.array([[_cost(a,b,aspect) for b in new] for a in old])
   # A persistent label reversal is possible, but must beat anatomical label prior.
   v=scores[:,None]+cost+np.array([[0,.025],[.025,0]])
   prev=np.argmin(v,axis=0);scores=v[prev,np.arange(2)]+[0,.016];paths.append(prev)
  j=int(np.argmin(scores))
  for f in range(i,start-1,-1):
   if j:out[f]=swap_labels(poses[f]);flags[f]=True
   if f>start:j=int(paths[f-start-1][j])
  i+=1
 return out,flags
