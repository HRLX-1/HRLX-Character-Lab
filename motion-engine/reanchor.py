"""Re-solve planted limbs after skin-aware root adjustment, preserving end orientation."""
import numpy as np
from scipy.spatial.transform import Rotation
from core import rotation_between,ik_knee
from skin_floor import matrices

def restore_contacts(rig,motion,masks,anchors):
 rot=motion['rot'];root=motion['root_local'];n=len(root)
 role=rig.role;names={j:rig.nodes[j]['name'] for j in rig.joints}
 before=[];after=[]
 for i in range(n):
  if not any(m[i] for m in masks.values()):continue
  M=matrices(rig,rot,root,i)
  for s in ('L','R'):
   for label,upper,mid,end in [(s,'thigh.'+s,'shin.'+s,'foot.'+s),('hand.'+s,'upper_arm.'+s,'forearm.'+s,'hand.'+s)]:
    if not masks[label][i]:continue
    U,K,F=map(role.get,(upper,mid,end));origin=M[U][:3,3];pole=M[K][:3,3];current=M[F][:3,3];target=anchors[label][i]
    l1=np.linalg.norm(pole-origin);l2=np.linalg.norm(current-pole)
    if l1<1e-6 or l2<1e-6:continue
    before.append(float(np.linalg.norm(current-target)))
    Ktarget,Ftarget=ik_knee(origin,target,pole,l1,l2)
    endworld=Rotation.from_matrix(M[F][:3,:3])
    def orient(j,oldvec,newvec):
     nonlocal M
     world=rotation_between(oldvec,newvec)*Rotation.from_matrix(M[j][:3,:3]);parent=rig.parents.get(j)
     parentrot=Rotation.from_matrix(M[parent][:3,:3]) if parent in M else Rotation.identity()
     rot[j][i]=(parentrot.inv()*world).as_quat();M=matrices(rig,rot,root,i)
    orient(U,pole-origin,Ktarget-origin)
    orient(K,M[F][:3,3]-M[K][:3,3],Ftarget-Ktarget)
    parent=rig.parents.get(F);parentrot=Rotation.from_matrix(M[parent][:3,:3]) if parent in M else Rotation.identity()
    rot[F][i]=(parentrot.inv()*endworld).as_quat();M=matrices(rig,rot,root,i)
    after.append(float(np.linalg.norm(M[F][:3,3]-target)))
  motion['joints'][i]={names[j]:M[j][:3,3].tolist() for j in rig.joints}
  motion['global_rotations'][i]={str(j):Rotation.from_matrix(M[j][:3,:3]).as_quat().tolist() for j in rig.joints}
 motion['reanchor_quality']={'samples':len(before),'rms_before_m':float(np.sqrt(np.mean(np.square(before)))) if before else None,'rms_after_m':float(np.sqrt(np.mean(np.square(after)))) if after else None,'scope':'fixed-length two-bone IK before final skin floor check'}
 return motion

def support_scores(rig,motion,masks,anchors):
 errors={}
 for s,m in masks.items():
  if not m.any():continue
  role=('foot.'+s) if s in ('L','R') else ('shin.'+s[-1]) if s.startswith('knee.') else s
  name=rig.nodes[rig.role[role]]['name']
  v=np.asarray([f[name] for f in motion['joints']])
  errors[s]=float(np.sqrt(np.mean(np.sum((v[m]-anchors[s][m])**2,axis=1))))
 return errors

def choose_reanchor(before,after):
 """Only retain a second solve if average and worst group RMS do not degrade."""
 if not before:return False
 a=np.asarray(list(before.values()));b=np.asarray([after[k] for k in before])
 return bool(np.sqrt(np.mean(b*b))<=np.sqrt(np.mean(a*a))+1e-9 and b.max()<=a.max()+1e-9)
