"""Generic conservative support detection and limb constraints."""
import numpy as np
from scipy.ndimage import median_filter,maximum_filter1d
from core import contact_runs,ik_knee

def supports(pic,confidence,fps,aspect,raw_pic=None):
 n=len(pic);out={};raw_pic=pic if raw_pic is None else raw_pic
 feet=pic[:,[29,30,31,32],1]
 # Robust lower image envelope: assumes a flat ground in a mostly stable view.
 floor=float(np.percentile(feet,92))
 body_span=max(.12,float(np.median(np.max(pic[:,[27,28,29,30,31,32],1],axis=1)-np.min(pic[:,[0,11,12],1],axis=1))))
 local_floor=maximum_filter1d(feet.max(1),size=max(3,round(fps*.60)),mode='nearest')
 local_floor=np.clip(local_floor,floor-.06*body_span,floor+.07*body_span)
 groups={'L':(29,31),'R':(30,32),'hand.L':(15,19),'hand.R':(16,20),'knee.L':(25,),'knee.R':(26,)}
 for name,ids in groups.items():
  p=pic[:,ids].mean(1);vis=np.min(confidence[:,ids],axis=1)
  vel=np.linalg.norm(np.gradient(p,axis=0)*[aspect,1],axis=1)*fps
  vel=median_filter(vel,size=3,mode='nearest')
  near=(.045 if len(name)==1 else .11 if name.startswith('knee') else .07)*body_span
  raw=raw_pic[:,ids].mean(1)
  in_view=((raw>=0)&(raw<=1)).all(1)
  mask=(abs(p[:,1]-local_floor)<near)&(vel<(.30 if len(name)==1 else .23)*body_span)&(vis>.40)&in_view
  if name.startswith('knee'):
   ankle=27 if name.endswith('L') else 28
   mask &= abs(pic[:,ankle,1]-p[:,1])<.17*body_span
  valid=np.zeros(n,bool)
  for a,b in contact_runs(mask,max(2,round(.065*fps))):valid[a:b]=True
  out[name]=valid
 return out

def project_limb(origin,target,pole,l1,l2):
 return ik_knee(origin,target,pole,l1,l2)

def floor_lifts(minima,clearance=.001):
 return np.maximum(0,clearance-np.asarray(minima,float))
