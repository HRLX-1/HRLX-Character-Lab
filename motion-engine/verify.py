"""Numerical gate: compare decoded GLB/BVH FK with independent JSON joints."""
import argparse,json,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from rig import read_glb,local
def verify(src,out):
 out=Path(out);s,sb=read_glb(src);g,b=read_glb(out/'motion.glb');d=json.loads((out/'motion.json').read_text())
 assert g['nodes']==s['nodes'] and g['skins']==s['skins'] and g['meshes']==s['meshes'] and b[:len(sb)]==sb
 def acc(k):
  a=g['accessors'][k];v=g['bufferViews'][a['bufferView']];n={'SCALAR':1,'VEC3':3,'VEC4':4}[a['type']];start=v.get('byteOffset',0)+a.get('byteOffset',0);return np.frombuffer(b,'<f4',a['count']*n,start).reshape(-1,n)
 anim=g['animations'][0];tracks={}
 for c in anim['channels']:
  sm=anim['samplers'][c['sampler']];times=acc(sm['input']).ravel();assert np.allclose(times,d['times'],atol=1e-5)
  tracks.setdefault(c['target']['node'],{})[c['target']['path']]=acc(sm['output'])
 parent={c:i for i,n in enumerate(g['nodes']) for c in n.get('children',[])}
 joints=g['skins'][0]['joints'];err=[];lengths={}
 for f,row in enumerate(d['joints']):
  memo={}
  def world(j):
   if j in memo:return memo[j]
   A=local(g['nodes'][j]);q=tracks.get(j,{})
   if 'rotation' in q:A[:3,:3]=Rotation.from_quat(q['rotation'][f]).as_matrix()@np.diag(np.linalg.norm(A[:3,:3],axis=0))
   if 'translation' in q:A[:3,3]=q['translation'][f]
   memo[j]=world(parent[j])@A if j in parent else A;return memo[j]
  for j in joints:
   name=g['nodes'][j]['name'];p=world(j)[:3,3];err.append(np.linalg.norm(p-np.array(row[name])))
   if parent.get(j) in joints:
    lengths.setdefault(name,[]).append(np.linalg.norm(p-world(parent[j])[:3,3]))
 max_error=float(max(err));assert max_error<.001,max_error
 # BVH parse hierarchy and compare its FK to same JSON, centimetres converted to metres
 lines=(out/'motion.bvh').read_text().splitlines();stack=[];nodes=[];cur=None;motion_index=lines.index('MOTION')
 for line in lines[:motion_index]:
  t=line.strip().split()
  if not t:continue
  if t[0] in ('ROOT','JOINT'):
   cur={'name':t[1],'parent':stack[-1] if stack else None};nodes.append(cur)
  elif t[0]=='End':cur=None
  elif t[0]=='{':stack.append(cur and cur['name']);cur=None
  elif t[0]=='}':stack.pop()
  elif t[0]=='OFFSET' and stack[-1] is not None:next(n for n in nodes if n['name']==stack[-1])['off']=np.array(t[1:],float)/100
 assert int(lines[motion_index+1].split()[-1])==len(d['times'])
 bvh_err=[]
 for row,fram in zip(lines[motion_index+3:],d['joints']):
  vals=np.array(row.split(),float);k=3;globalr={};p={}
  for node in nodes:
   name=node['name'];par=node['parent'];r=Rotation.from_euler('ZXY',vals[k:k+3],degrees=True);k+=3
   globalr[name]=globalr[par]*r if par else r;p[name]=p[par]+globalr[par].apply(node['off']) if par else vals[:3]/100
   bvh_err.append(np.linalg.norm(p[name]-np.array(fram[name])))
 assert max(bvh_err)<.001,max(bvh_err)
 report={'frames':len(d['times']),'fps':d['fps'],'GLB_FK_max_error_m':max_error,'BVH_FK_max_error_m':float(max(bvh_err)),'max_bone_length_variation_m':float(max(np.ptp(v) for v in lengths.values())),'original_mesh_nodes_skin_buffer_identical':True,'contact_anchor_RMS_m':d['contact_error_m'],'contact_counts':{k:sum(v) for k,v in d['contacts'].items()},'low_confidence_fraction':d['low_confidence_fraction'],'visual_review':'HOLD; numerical correctness is not motion-quality approval'}
 for key in ('floor_quality','contact_horizontal_error_m','contact_vertical_error_m','contact_error_sample_fps','quality_gate','hybrid_quality','reanchor_quality','source_fps','subframe_factor'):
  if key in d:report[key]=d[key]
 if 'capture_quality' in d:report['capture_quality']={k:v for k,v in d['capture_quality'].items() if k not in ('camera_transforms','camera_matches')}
 if 'floor_quality' in report:assert report['floor_quality']['min_y_after_m']>=-.00001,report['floor_quality']
 (out/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out');a=p.parse_args();verify(a.source,a.out)
