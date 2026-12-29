import sys,json,pathlib
import numpy as np
from motion_compare import GLB
from scipy.spatial.transform import Rotation as R
src=GLB(sys.argv[1]);g=GLB(sys.argv[2]);out=pathlib.Path(sys.argv[3])
names=['pelvis','spine_01','spine_02','spine_03','neck_01','Head','clavicle_l','clavicle_r','upperarm_l','upperarm_r']
def measure(o,world):
 q=world[:,[o.names[n] for n in names],:3][:,:,:,3];h=np.linalg.norm(q[:,5]-q[:,0],axis=1)
 seg=q[:,1:6]-q[:,:5];pitch=np.degrees(np.arctan2(seg[:,:,2],seg[:,:,1]))
 return {'segment_pitch_deg':pitch.tolist(),'head_forward_relative_to_pelvis':((q[:,5,2]-q[:,0,2])/h).tolist(),'shoulder_forward_relative_to_neck':(((q[:,8,2]+q[:,9,2])/2-q[:,4,2])/h).tolist(),'normalized_joint_positions':((q-q[:,0:1])/h[:,None,None]).tolist()}
result={'rest':{k:measure(o,o.world(o.rest)[None]) for k,o in [('source',src),('target',g)]}}
for n in ['Idle_Loop','Walk_Loop','Jog_Fwd_Loop']:
 t=np.linspace(0,max(src.acc(s['input'])[-1,0] for s in src.anim[n]['samplers']),9)
 a=src.poses(n,t);b=g.poses(next(k for k in g.anim if k.endswith(n)),t)
 result[n]={'times':t.tolist(),'source':measure(src,a),'target':measure(g,b)}
# SVG diagnostic: sagittal skeleton only, identical scale normalized to torso height.
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="720" viewBox="0 0 960 720"><rect width="960" height="720" fill="white"/>']
for row,n in enumerate(['Idle_Loop','Walk_Loop','Jog_Fwd_Loop']):
 for col,k in enumerate([0,2,4,6]):
  x=120+col*240;y=195+row*240
  svg.append(f'<text x="{x-105}" y="{y-170}" font-size="12">{n} {result[n]["times"][k]:.2f}s</text>')
  for key,color in [('source','#b88600'),('target','#2459a6')]:
   q=np.array(result[n][key]['normalized_joint_positions'][k]);pts=[(x+z*150,y-v*150) for _,v,z in q]
   for i,j in [(0,1),(1,2),(2,3),(3,4),(4,5),(3,6),(3,7),(6,8),(7,9)]:
    a,b=pts[i],pts[j];svg.append(f'<path d="M {a[0]} {a[1]} L {b[0]} {b[1]}" stroke="{color}" stroke-width="3" fill="none"/>')
   for a,b in pts:svg.append(f'<circle cx="{a}" cy="{b}" r="3" fill="{color}"/>')
svg.append('</svg>');out.with_suffix('.svg').write_text(''.join(svg));out.with_suffix('.json').write_text(json.dumps(result,indent=2))
for n in ['rest','Idle_Loop','Walk_Loop','Jog_Fwd_Loop']:
 a=result[n]['source'];b=result[n]['target'];print(n,json.dumps({'pitch_delta_mean_deg':np.mean(np.array(b['segment_pitch_deg'])-np.array(a['segment_pitch_deg']),axis=0).tolist(),'head_forward_delta':float(np.mean(np.array(b['head_forward_relative_to_pelvis'])-a['head_forward_relative_to_pelvis'])),'shoulder_forward_delta':float(np.mean(np.array(b['shoulder_forward_relative_to_neck'])-a['shoulder_forward_relative_to_neck']))}))
