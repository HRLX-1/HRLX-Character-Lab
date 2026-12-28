"""Generic v0.2 retargeting; preserves input cadence and existing rig skin."""
import numpy as np
import copy
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from core import unit,rotation_between,frame_basis,smooth_track,contact_runs,apply_corrections
from support import supports,project_limb
from skin_floor import enforce_floor,SkinEvaluator
from subframes import densify
from reanchor import restore_contacts,support_scores,choose_reanchor

def _smooth_observations(data,corrections):
 obs=data['frames'];n=len(obs);fps=data['fps']
 w=np.full((n,33,3),np.nan);p=np.full((n,33,2),np.nan);raw=p.copy();c=np.zeros((n,33))
 for i,o in enumerate(obs):
  if o:
   a=np.asarray(o['world']);w[i]=a[:,:3]*[1,-1,-1];c[i]=a[:,3]
   p[i]=np.asarray(o.get('stabilized_pixel',o['pixel']))[:,:2];raw[i]=np.asarray(o['pixel'])[:,:2]
 apply_corrections(w,c,p,corrections)
 # Missing or inconsistent landmarks are interpolated from both sides.
 # Very low visibility on nonessential facial/finger points falls back to a nearby observed point.
 fallback={0:7,1:0,2:0,3:0,4:0,5:0,6:0,7:11,8:12,9:0,10:0,17:15,18:16,19:15,20:16,21:15,22:16,29:27,30:28,31:27,32:28}
 def clean_track(a,j):
  if np.sum((c[:,j]>.35)&np.isfinite(a[:,j]).all(1))>=2:return smooth_track(a[:,j],c[:,j],fps,.023)
  if j not in fallback:raise ValueError(f'Insufficient observations for essential joint {j}')
  return clean_track(a,fallback[j])
 return np.stack([clean_track(w,j) for j in range(33)],1),np.stack([clean_track(p,j) for j in range(33)],1),np.stack([clean_track(raw,j) for j in range(33)],1),c

def _basis(x,y,previous):
 try:return frame_basis(x,y)
 except ValueError:return previous

def _orient_foot(a,an,he,to,rest):
 # Forward axis comes from heel-to-toe, vertical axis from ankle to estimated sole.
 z=unit(a[to]-a[he]);u=unit(a[an]-(a[to]+a[he])*.5);x=unit(np.cross(u,z));y=unit(np.cross(z,x))
 if min(np.linalg.norm(x),np.linalg.norm(y),np.linalg.norm(z))<.5:return rest
 return Rotation.from_matrix(np.stack([x,y,z],1))*rest

def _limb_target(a,origin,mid,end,length,base):
 d=np.linalg.norm(a[mid]-a[origin])+np.linalg.norm(a[end]-a[mid])
 if d<1e-5:return base,base
 fac=length/d
 return base+(a[end]-a[origin])*fac,base+(a[mid]-a[origin])*fac

def hybrid_xy(world,pic,confidence,fps,aspect,raw_pic=None):
 """Fit a robust camera scale and combine measured 2-D silhouette with model depth."""
 w=np.asarray(world,float).copy();p=(np.asarray(pic,float)-np.asarray(pic)[:,[23,24]].mean(1)[:,None])*[aspect,-1]
 w-=w[:,[23,24]].mean(1)[:,None]
 pairs=np.array([(11,12),(23,24),(11,23),(12,24),(11,13),(13,15),(12,14),(14,16),(23,25),(25,27),(24,26),(26,28)])
 a,b=pairs.T;pd=np.linalg.norm(p[:,a]-p[:,b],axis=2);wd=np.linalg.norm(w[:,a,:2]-w[:,b,:2],axis=2)
 ratio=wd/np.maximum(pd,1e-6)
 valid=(pd>.025)&(wd>.04)&(np.minimum(confidence[:,a],confidence[:,b])>.55)&np.isfinite(ratio)
 global_scale=float(np.median(ratio[valid])) if valid.any() else 1.
 # Bounded reliability relative to the robust clip estimate, not a fixed subject height.
 valid&=(ratio>global_scale*.45)&(ratio<global_scale*2.2)
 local=np.array([np.median(ratio[i,valid[i]]) if valid[i].sum()>=3 else global_scale for i in range(len(w))])
 scale=gaussian_filter1d(local,max(.35,.12*fps),mode='nearest')
 image_xy=p*scale[:,None,None]
 weights=np.clip((confidence-.25)/.55,0,1)*.78
 if raw_pic is not None:
  inside=((raw_pic>=0)&(raw_pic<=1)).all(2);weights*=np.where(inside,1.,.2)
 w[:,:,:2]=(1-weights[:,:,None])*w[:,:,:2]+weights[:,:,None]*image_xy
 return w,{'image_scale_m_per_height':global_scale,'mean_image_weight':float(weights[:,11:33].mean()),'source':'confidence-weighted stabilized image XY, inferred model Z'}
def reconstruct_advanced(data,rig,corrections=(),skin_floor=True,subframes=1):
 fps=data['fps'];n=len(data['frames']);aspect=data['width']/data['height']
 clean,pic,raw,c=_smooth_observations(data,corrections)
 hip=(clean[:,23]+clean[:,24])/2;clean-=hip[:,None]
 clean,hybrid_quality=hybrid_xy(clean,pic,c,fps,aspect,raw)
 for note in corrections:
  if 'world' in note:clean[note['frame'],note['joint']]=np.asarray(note['world'])-hip[note['frame']]
 lengths=np.stack([np.linalg.norm(clean[:,h]-clean[:,k],axis=1)+np.linalg.norm(clean[:,k]-clean[:,a],axis=1) for h,k,a in [(23,25,27),(24,26,28)]])
 source_leg=float(np.median(lengths));scale=rig.leg/max(source_leg,1e-5);rel=clean*scale
 hip_px=pic[:,[23,24]].mean(1)
 photo=np.stack([np.linalg.norm((pic[:,h]-pic[:,k])*[aspect,1],axis=1)+np.linalg.norm((pic[:,k]-pic[:,a])*[aspect,1],axis=1) for h,k,a in [(23,25,27),(24,26,28)]])
 pxscale=rig.leg/max(float(np.percentile(photo,75)),.08)
 root=np.zeros((n,3));root[:,0]=(hip_px[:,0]-hip_px[0,0])*pxscale*aspect
 root[:,1]=rig.pos['pelvis'][1]-(hip_px[:,1]-hip_px[0,1])*pxscale
 masks=supports(pic,c,fps,aspect,raw)
 ids={'L':27,'R':28,'hand.L':15,'hand.R':16,'knee.L':25,'knee.R':26}
 rolemap={'L':'foot.L','R':'foot.R','hand.L':'hand.L','hand.R':'hand.R','knee.L':'shin.L','knee.R':'shin.R'}
 heights={s:rig.pos['foot.'+s][1] for s in ('L','R')}
 heights.update({k:float(np.mean(list(heights.values()))*.60) for k in ids if k not in heights})
 evaluator=SkinEvaluator(rig) if skin_floor else None
 support_y={k:np.full(n,v) for k,v in heights.items()}
 if evaluator:
  for s,an,he,to in [('L',27,29,31),('R',28,30,32)]:
   fn='foot.'+s
   for i in np.where(masks[s])[0]:
    q=_orient_foot(rel[i],an,he,to,rig.restrot[rig.role[fn]])
    support_y[s][i]=evaluator.contact_height(fn,q)
 # Calibrate vertical reference from reliable supports, not an assumption that frame 0 is standing.
 candidates=[]
 for s,j in ids.items():
  if masks[s].any():candidates.extend((support_y[s][masks[s]]-rel[masks[s],j,1]-root[masks[s],1]).tolist())
 if candidates:root[:,1]+=float(np.median(candidates))
 anchors={}
 for s,j in ids.items():
  anc=np.full((n,3),np.nan)
  for lo,hi in contact_runs(masks[s],2):
   target=root[lo:hi]+rel[lo:hi,j];anchor=np.median(target,axis=0);anc[lo:hi]=anchor;anc[lo:hi,1]=support_y[s][lo:hi]
  anchors[s]=anc
 # Anchor-based root correction, localized to contact intervals; flight retains tracked trajectory.
 delta=np.zeros_like(root);weight=np.zeros(n)
 for i in range(n):
  vals=[];weights=[]
  for s,j in ids.items():
   if masks[s][i]:
    vals.append(anchors[s][i]-rel[i,j]-root[i]);weights.append(1. if s in ('L','R') else .65)
  if vals:delta[i]=np.average(vals,axis=0,weights=weights);weight[i]=1
 sigma=max(.35,.035*fps);den=gaussian_filter1d(weight,sigma);num=gaussian_filter1d(delta,sigma,axis=0)
 root+=num/np.maximum(den[:,None],.45);root=gaussian_filter1d(root,max(.35,.018*fps),axis=0,mode='nearest')
 rr=rig.restrot;pos=rig.pos;role=rig.role;idxrole={v:k for k,v in role.items()}
 refpel=frame_basis(pos['thigh.L']-pos['thigh.R'],pos['chest']-pos['pelvis'])
 refch=frame_basis(pos['upper_arm.L']-pos['upper_arm.R'],pos['chest']-pos['pelvis'])
 oldpel=refpel;oldch=refch
 localrots={ix:[] for ix in role.values()};rootlocal=[];alljoints=[];poses=[]
 for i,a in enumerate(rel):
  H=(a[23]+a[24])/2;S=(a[11]+a[12])/2;torso=unit(S-H)
  # Pelvis and shoulders have independent measured bilateral axes. Estimate sagittal pelvis tilt.
  up=unit(.73*torso+.27*np.array([0.,1.,0.]))
  oldpel=_basis(a[23]-a[24],up,oldpel);oldch=_basis(a[11]-a[12],torso,oldch)
  pelvic=oldpel*refpel.inv();chest=oldch*refch.inv()
  spine=pelvic*Rotation.from_rotvec((pelvic.inv()*chest).as_rotvec()*.55)
  headup=(a[7]+a[8])/2-S
  hd=rotation_between(chest.apply([0,1,0]),headup)*chest if np.linalg.norm(headup)>.02 else chest
  desired={'pelvis':pelvic*rr[role['pelvis']],'spine':spine*rr[role['spine']],'chest':chest*rr[role['chest']],'neck':chest*rr[role['neck']],'head':hd*rr[role['head']]}
  M={};R={};Q={};T={};targets={}
  for j in rig.order:
   k=idxrole.get(j);par=rig.parents.get(j);P=M[par] if par in M else np.eye(4);pr=R[par] if par in R else Rotation.identity()
   A=rig.local[j].copy();q=desired.get(k);t=root[i] if k=='pelvis' else None
   if k and k.endswith(('.L','.R')):
    s=k[-1];sh,el,wr,hand,hp,kn,an,he,to=(11,13,15,19,23,25,27,29,31) if s=='L' else (12,14,16,20,24,26,28,30,32)
    base=pr*Rotation.from_matrix(A[:3,:3]);origin=(P@np.r_[A[:3,3],1])[:3]
    def aim(child,vec):
     rd=rr[j].inv().apply(pos[child]-pos[k])
     return rotation_between(base.apply(rd),vec)*base if np.linalg.norm(vec)>1e-6 else base
    if k.startswith('clavicle'):q=chest*rr[j]
    elif k.startswith('upper_arm'):
     l1=np.linalg.norm(pos['forearm.'+s]-pos[k]);l2=np.linalg.norm(pos['hand.'+s]-pos['forearm.'+s])
     target,pole=_limb_target(a,sh,el,wr,l1+l2,origin)
     if masks['hand.'+s][i]:target=anchors['hand.'+s][i]
     E,W=project_limb(origin,target,pole,l1,l2);targets['arm.'+s]=(E,W);q=aim('forearm.'+s,E-origin)
    elif k.startswith('forearm'):
     E,W=targets['arm.'+s];q=aim('hand.'+s,W-E)
    elif k.startswith('hand'):
     v=a[hand]-a[wr];q=rotation_between(base.apply(rr[j].inv().apply(pos[k]-pos['forearm.'+s])),v)*base if np.linalg.norm(v)>.008 else base
    elif k.startswith('thigh'):
     l1=np.linalg.norm(pos['shin.'+s]-pos[k]);l2=np.linalg.norm(pos['foot.'+s]-pos['shin.'+s])
     target,pole=_limb_target(a,hp,kn,an,l1+l2,origin)
     if masks[s][i]:target=anchors[s][i]
     if masks['knee.'+s][i]:pole=anchors['knee.'+s][i]
     K,F=project_limb(origin,target,pole,l1,l2);targets['leg.'+s]=(K,F);q=aim('shin.'+s,K-origin)
    elif k.startswith('shin'):
     K,F=targets['leg.'+s];q=aim('foot.'+s,F-K)
    elif k.startswith('foot'):
     q=_orient_foot(a,an,he,to,rr[j]) if min(c[i,[an,he,to]])>.3 else base
   if q is not None:
    lr=pr.inv()*q;A[:3,:3]=lr.as_matrix()@np.diag(np.linalg.norm(A[:3,:3],axis=0));Q[j]=lr.as_quat()
   if t is not None:A[:3,3]=np.linalg.solve(P[:3,:3],t-P[:3,3]);T[j]=A[:3,3]
   M[j]=P@A;R[j]=Rotation.from_matrix(M[j][:3,:3])
  for j in localrots:localrots[j].append(Q.get(j,Rotation.from_matrix(rig.local[j][:3,:3]).as_quat()))
  rootlocal.append(T[role['pelvis']]);alljoints.append({rig.nodes[j]['name']:M[j][:3,3].tolist() for j in rig.joints});poses.append({str(j):R[j].as_quat().tolist() for j in rig.joints})
 motion={'fps':fps,'times':np.arange(n)/fps,'rot':{j:np.asarray(v) for j,v in localrots.items()},'root_local':np.array(rootlocal),'joints':alljoints,'global_rotations':poses,'contacts':{s:m.tolist() for s,m in masks.items()},'scale':scale,'source_world':clean.tolist(),'source_pixel':raw.tolist(),'stabilized_pixel':pic.tolist(),'confidence':c.tolist(),'low_confidence_fraction':float(np.mean(c[:,[11,12,13,14,15,16,23,24,25,26,27,28]]<.5)), 'capture_quality':data.get('capture_quality',{}),'profile':'advanced-v0.2','hybrid_quality':hybrid_quality}
 source_root_y=np.asarray([f[rig.nodes[rig.role['pelvis']]['name']][1] for f in motion['joints']])
 if skin_floor:
  enforce_floor(rig,motion,evaluator=evaluator)
  initial_floor=motion['floor_quality'].copy()
  before=support_scores(rig,motion,masks,anchors)
  if before:
   saved={k:copy.deepcopy(motion[k]) for k in ('rot','root_local','joints','global_rotations','floor_quality')}
   restore_contacts(rig,motion,masks,anchors)
   enforce_floor(rig,motion,evaluator=evaluator)
   after=support_scores(rig,motion,masks,anchors)
   keep=choose_reanchor(before,after)
   if not keep:motion.update(saved)
   motion['reanchor_quality'].update({'accepted':keep,'final_before_by_group_m':before,'candidate_after_by_group_m':after})
 if subframes>1:
  densify(rig,motion,subframes)
  if skin_floor:enforce_floor(rig,motion,evaluator=evaluator)
 alljoints=motion['joints'][::subframes]
 if skin_floor:
  motion['floor_quality']['initial_floor_pass']=initial_floor
  dy=np.asarray([f[rig.nodes[rig.role['pelvis']]['name']][1] for f in alljoints])-source_root_y
  motion['floor_quality']['max_total_root_lift_on_source_keys_m']=float(dy.max())
 err={};horizontal={};vertical={}
 for s,m in masks.items():
  name=rig.nodes[role[rolemap[s]]]['name'];v=np.array([f[name] for f in alljoints])
  residual=v[m]-anchors[s][m]
  err[s]=float(np.sqrt(np.mean(np.sum(residual**2,axis=1)))) if m.any() else None
  horizontal[s]=float(np.sqrt(np.mean(np.sum(residual[:,[0,2]]**2,axis=1)))) if m.any() else None
  vertical[s]=float(np.sqrt(np.mean(residual[:,1]**2))) if m.any() else None
 motion['contact_error_m']=err;motion['contact_horizontal_error_m']=horizontal;motion['contact_vertical_error_m']=vertical;motion['contact_error_sample_fps']=fps
 bad=(c[:,[11,12,13,14,15,16,23,24,25,26,27,28]]<.5)
 motion['quality_gate']={'source_frames':n,'manual_corrections':len(corrections),'frames_with_low_confidence_core_joint':int(bad.any(1).sum()),'max_low_confidence_run_frames':max([b-a for j in range(bad.shape[1]) for a,b in contact_runs(bad[:,j],1)] or [0]),'review_required':True,'depth_is_estimated':True}
 return motion
