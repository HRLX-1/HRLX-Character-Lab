"""Optional animation baking at an integer multiple of input cadence.

Interpolates existing samples, does not infer new video evidence.
"""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from skin_floor import matrices

def interpolation_grid(n,factor):
 if n<2 or not isinstance(factor,int) or factor<1:raise ValueError('Invalid subframe grid')
 return np.minimum(np.arange(n*factor)/factor,n-1)

def densify(rig,motion,factor):
 if factor==1:return motion
 n=len(motion['times']);source_fps=motion['fps'];grid=interpolation_grid(n,factor);original=np.arange(n)
 rot={j:Slerp(original,Rotation.from_quat(np.asarray(q)))(grid).as_quat() for j,q in motion['rot'].items()}
 root=np.stack([np.interp(grid,original,motion['root_local'][:,k]) for k in range(3)],1)
 joints=[];global_rot=[]
 for i in range(len(grid)):
  M=matrices(rig,rot,root,i)
  joints.append({rig.nodes[j]['name']:M[j][:3,3].tolist() for j in rig.joints})
  global_rot.append({str(j):Rotation.from_matrix(M[j][:3,:3]).as_quat().tolist() for j in rig.joints})
 motion.update({'fps':source_fps*factor,'source_fps':source_fps,'source_times':motion['times'].tolist(),'times':np.arange(len(grid))/(source_fps*factor),'rot':rot,'root_local':root,'joints':joints,'global_rotations':global_rot,'contacts':{k:np.repeat(v,factor).tolist() for k,v in motion['contacts'].items()},'subframe_factor':factor})
 return motion
