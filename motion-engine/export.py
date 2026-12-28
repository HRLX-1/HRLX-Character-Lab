"""Standard BVH rotation tracks and inspectable motion JSON."""
import json,numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
def write_bvh(path,rig,motion):
 js=rig.joints;root=rig.role['pelvis'];par={j:rig.parents.get(j) for j in js};children={j:[k for k in js if par[k]==j] for j in js};out=['HIERARCHY'];order=[]
 def visit(j,d):
  tab='\t'*d;order.append(j);name=rig.nodes[j]['name'];p=par[j];off=(rig.rest[j][:3,3]-rig.rest[p][:3,3])*100 if p in js else np.zeros(3)
  out.extend([tab+('ROOT ' if j==root else 'JOINT ')+name,tab+'{',tab+'\tOFFSET '+' '.join(f'{x:.6f}' for x in off),tab+'\tCHANNELS '+('6 Xposition Yposition Zposition Zrotation Xrotation Yrotation' if j==root else '3 Zrotation Xrotation Yrotation')])
  for k in children[j]:visit(k,d+1)
  if not children[j]:
   end=off/max(np.linalg.norm(off),1e-8)*4;out.extend([tab+'\tEnd Site',tab+'\t{',tab+'\t\tOFFSET '+' '.join(f'{x:.6f}' for x in end),tab+'\t}'])
  out.append(tab+'}')
 visit(root,0);assert len(order)==len(js)
 out.extend(['MOTION',f'Frames: {len(motion["times"])}',f'Frame Time: {1/motion["fps"]:.9f}'])
 for n,frm in enumerate(motion['global_rotations']):
  delta={j:Rotation.from_quat(frm[str(j)])*rig.restrot[j].inv() for j in order}
  p=motion['joints'][n][rig.nodes[root]['name']];row=list(np.asarray(p)*100)
  for j in order:
   q=delta[par[j]].inv()*delta[j] if par[j] in delta else delta[j]
   row+=q.as_euler('ZXY',degrees=True).tolist()
  out.append(' '.join(f'{x:.6f}' for x in row))
 Path(path).write_text('\n'.join(out)+'\n')
def write_all(out,rig,motion):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 rig.save(out/'motion.glb',motion['times'],motion['rot'],motion['root_local']);write_bvh(out/'motion.bvh',rig,motion)
 data={k:v for k,v in motion.items() if k not in ('rot','root_local','global_rotations','times')};data['times']=motion['times'].tolist();data['local_rotations_xyzw']={rig.nodes[k]['name']:np.array(v).tolist() for k,v in motion['rot'].items()};data['root_local']=motion['root_local'].tolist();data['schema']='HRLX.motion.v1';data['coordinate_system']='glTF Y-up metres, +Z forward for frontal subject; camera-relative heading';data['review']='HOLD pending visual QA'
 data['edges']=[[rig.nodes[rig.parents[j]]['name'],rig.nodes[j]['name']] for j in rig.joints if rig.parents.get(j) in rig.joints and not rig.nodes[j]['name'].startswith('soft_')]
 Path(out/'motion.json').write_text(json.dumps(data,separators=(',',':')))
 print('frames',len(data['times']),'fps',data['fps'],'contact',data['contact_error_m'],'low-confidence fraction',data['low_confidence_fraction'])
