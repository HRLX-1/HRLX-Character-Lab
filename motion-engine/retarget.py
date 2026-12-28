"""Independent pose solver: confidence, measured torso axes, 2-bone IK, contacts."""
import numpy as np,json
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from core import unit,rotation_between,frame_basis,smooth_track,contact_runs,ik_knee,apply_corrections
def reconstruct(data,rig,corrections=()):
 fps=data['fps'];obs=data['frames'];n=len(obs)
 w=np.full((n,33,3),np.nan);px=np.full((n,33,2),np.nan);c=np.zeros((n,33))
 for i,o in enumerate(obs):
  if o:
   # camera world -> glTF: X screen right, Y up, Z toward viewer
   a=np.array(o['world']);w[i]=a[:,:3]*[1,-1,-1];c[i]=a[:,3];px[i]=np.array(o['pixel'])[:,:2]
 apply_corrections(w,c,px,corrections)
 clean=np.stack([smooth_track(w[:,j],c[:,j],fps) for j in range(33)],1)
 pic=np.stack([smooth_track(px[:,j],c[:,j],fps) for j in range(33)],1)
 h=(clean[:,23]+clean[:,24])/2;clean-=h[:,None]
 source_leg=np.median([np.linalg.norm(clean[:,h]-clean[:,k],axis=1)+np.linalg.norm(clean[:,k]-clean[:,a],axis=1) for h,k,a in [(23,25,27),(24,26,28)]])
 scale=rig.leg/source_leg;rel=clean*scale
 hip_px=pic[:,[23,24]].mean(1);floor_px=pic[:,[29,30,31,32],1].max(1)
 # derive camera mapping (no known human height); screen-based lateral/up movement and bounded contact estimates
 photolegs=np.median(np.linalg.norm(pic[:,[23,24]]-pic[:,[27,28]],axis=2),0)
 pxscale=rig.leg/max(float(np.median(photolegs)),.08)
 root=np.zeros((n,3));root[:,0]=(hip_px[:,0]-hip_px[0,0])*pxscale*data['width']/data['height'];root[:,1]=rig.pos['pelvis'][1]-(hip_px[:,1]-hip_px[0,1])*pxscale
 anchors={};masks={};targets={}
 for s,a,heel,toe in [('L',27,29,31),('R',28,30,32)]:
  f=(pic[:,heel]+pic[:,toe])/2;vel=np.linalg.norm(np.gradient(f,axis=0),axis=1)*fps
  # Stationary-camera indication: foot near lower image envelope + low screen speed.
  ground=np.percentile(f[:,1],85);mask=(vel<.07)&(f[:,1]>ground-.09)&(np.minimum(c[:,heel],c[:,toe])>.45)
  runs=contact_runs(mask,max(3,round(.12*fps)));mask=np.zeros(n,bool);tar=root+rel[:,a];anc=np.full((n,3),np.nan)
  for lo,hi in runs:
   if hi-lo<3:continue
   mask[lo:hi]=True;anchor=np.median(tar[lo:hi],axis=0);anchor[1]=rig.pos['foot.'+s][1]
   anc[lo:hi]=anchor
  masks[s]=mask;anchors[s]=anc
 # Root from planted feet is physically observable during contact. Blend transitions gently.
 for i in range(n):
  est=[anchors[s][i]-rel[i,a] for s,a in [('L',27),('R',28)] if masks[s][i]]
  if est:root[i]=np.mean(est,axis=0)
 root=gaussian_filter1d(root,.045*fps,axis=0,mode='nearest');poses=[];localrots={idx:[] for idx in rig.role.values()};rootlocal=[];alljoints=[]
 rest=rig.rest;rr=rig.restrot;pos=rig.pos;role=rig.role;idxrole={v:k for k,v in role.items()};slip={'L':[],'R':[]}
 refpel=frame_basis(pos['thigh.L']-pos['thigh.R'],pos['chest']-pos['pelvis'])
 refch=frame_basis(pos['upper_arm.L']-pos['upper_arm.R'],pos['chest']-pos['pelvis'])
 for i in range(n):
  a=rel[i];H=(a[23]+a[24])/2;S=(a[11]+a[12])/2
  # Whole-body real rotation with measured torso yaw/roll/pitch. Hip up estimated vertically separate from chest to avoid double-counting squat flexion.
  pelvic=frame_basis(a[23]-a[24],np.array([0.,1.,0.]))*refpel.inv()
  chest=frame_basis(a[11]-a[12],S-H)*refch.inv()
  desired={'pelvis':pelvic*rr[role['pelvis']],'spine':Rotation.from_rotvec((pelvic.inv()*chest).as_rotvec()*.55)*pelvic*rr[role['spine']],'chest':chest*rr[role['chest']]}
  # neck/head tilt from ears and nose, preserve torso twist at low confidence.
  headup=(a[7]+a[8])/2-S
  hd=rotation_between(chest.apply([0,1,0]),unit(headup))*chest
  desired['neck']=chest*rr[role['neck']];desired['head']=hd*rr[role['head']]
  M={};R={};Q={};T={}
  def setnode(j,q=None,t=None):
   par=rig.parents.get(j);P=M[par] if par in M else np.eye(4);pr=R[par] if par in R else Rotation.identity();A=rig.local[j].copy()
   if q is not None:
    lr=pr.inv()*q;sc=np.linalg.norm(A[:3,:3],axis=0);A[:3,:3]=lr.as_matrix()@np.diag(sc);Q[j]=lr.as_quat()
   if t is not None:
    A[:3,3]=np.linalg.solve(P[:3,:3],t-P[:3,3]);T[j]=A[:3,3]
   M[j]=P@A;R[j]=Rotation.from_matrix(M[j][:3,:3])
  # FK all nodes topological order; solve arms and legs against captured directions
  for j in rig.order:
   k=idxrole.get(j);q=desired.get(k);t=root[i] if k=='pelvis' else None
   if k:
    s=k[-1] if k.endswith(('.L','.R')) else None
    if s:
     sh,el,wr,hand,hp,kn,an,he,to=(11,13,15,19,23,25,27,29,31) if s=='L' else (12,14,16,20,24,26,28,30,32)
     par=rig.parents.get(j);base=R[par]*Rotation.from_matrix(rig.local[j][:3,:3])
     def aim(child,vec):
      restdir=pos[child]-pos[k];return rotation_between(base.apply(rr[j].inv().apply(restdir)),vec)*base
     if k.startswith('clavicle'):q=chest*rr[j]
     elif k.startswith('upper_arm'):q=aim('forearm.'+s,a[el]-a[sh])
     elif k.startswith('forearm'):q=aim('hand.'+s,a[wr]-a[el])
     elif k.startswith('hand'):
      v=a[hand]-a[wr]
      # hand direction uses forearm world axis as neutral; retain stable twist.
      q=rotation_between(base.apply(rr[j].inv().apply(pos[k]-pos['forearm.'+s])),v)*base
     elif k.startswith('thigh'):
      hip=M[par]@np.r_[rig.local[j][:3,3],1];hip=hip[:3]
      target=root[i]+a[an]
      if masks[s][i]:target=anchors[s][i]
      l1=np.linalg.norm(pos['shin.'+s]-pos[k]);l2=np.linalg.norm(pos['foot.'+s]-pos['shin.'+s])
      K,A=ik_knee(hip,target,root[i]+a[kn],l1,l2);targets[s]=(K,A);q=aim('shin.'+s,K-hip)
     elif k.startswith('shin'):
      K,A=targets[s];q=aim('foot.'+s,A-K)
     elif k.startswith('foot'):
      v=a[to]-a[he]
      # Use captured heel/toe direction relative to bind neutral forward vector.
      q=rotation_between([0,0,1],v)*rr[j]
   setnode(j,q,t)
  for ix in localrots:
   localrots[ix].append(Q.get(ix,Rotation.from_matrix(rig.local[ix][:3,:3]).as_quat()))
  rootlocal.append(T[role['pelvis']])
  joints={rig.nodes[j]['name']:M[j][:3,3].tolist() for j in rig.joints}
  alljoints.append(joints)
  poses.append({str(j):R[j].as_quat().tolist() for j in rig.joints})
  for s in slip:
   if masks[s][i]:slip[s].append(float(np.linalg.norm(np.array(joints[rig.nodes[role['foot.'+s]]['name']])-anchors[s][i])))
 return {'fps':fps,'times':np.arange(n)/fps,'rot':localrots,'root_local':np.array(rootlocal),'joints':alljoints,'global_rotations':poses,'contacts':{s:masks[s].tolist() for s in masks},'contact_error_m':{s:float(np.sqrt(np.mean(np.square(v)))) if v else None for s,v in slip.items()},'scale':scale,'source_world':clean.tolist(),'source_pixel':pic.tolist(),'confidence':c.tolist(),'low_confidence_fraction':float(np.mean(c[:,[11,12,13,14,15,16,23,24,25,26,27,28]]<.5))}
