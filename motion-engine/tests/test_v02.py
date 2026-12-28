import unittest
import numpy as np
from fusion import mirror_pose, fuse, camera_correct
from support import supports, project_limb, floor_lifts

class Fusion(unittest.TestCase):
 def pose(self):
  a=np.zeros((33,4));a[:,0]=np.linspace(.1,.8,33);a[:,1]=.4;a[:,2]=np.linspace(-.2,.2,33);a[:,3]=.95
  return {'pixel':a.tolist(),'world':a.tolist()}
 def test_mirror_involution(self):
  p=self.pose(); q=mirror_pose(mirror_pose(p))
  self.assertTrue(np.allclose(q['pixel'],p['pixel']));self.assertTrue(np.allclose(q['world'],p['world']))
 def test_camera_translation_removed(self):
  a=self.pose(); b=self.pose(); b['pixel']=(np.array(b['pixel'])+[.1,.2,0,0]).tolist()
  c=camera_correct(b,np.array([[1,0,-100],[0,1,-100],[0,0,1.]]),1000,500)
  self.assertTrue(np.allclose(c['pixel'],a['pixel']))
 def test_fusion_missing_and_one_bad_pass(self):
  p=self.pose(); bad=self.pose(); bad['world'][25][0]+=2
  tracks=[[p,p,p],[p,bad,p],[p,None,p],[p,p,p]]
  out,qa=fuse(tracks,30,512,910)
  self.assertEqual(len(out),3); self.assertLess(abs(out[1]['world'][25][0]-p['world'][25][0]),.05)
  self.assertIn('disagreement_median',qa)
 def test_all_missing_remains_missing(self):
  p=self.pose();out,_=fuse([[p,None,p]]*4,30,512,910)
  self.assertIsNone(out[1])

class Support(unittest.TestCase):
 def test_static_vs_airborne(self):
  n=24;p=np.zeros((n,33,2));p[:,:,1]=.4;c=np.ones((n,33))
  p[:,[27,28,29,30,31,32],1]=.9
  p[8:16,[27,28,29,30,31,32],1]=.7
  p[:,[15,16,19,20],1]=.5
  s=supports(p,c,30,1.0)
  self.assertTrue(s['L'][3]);self.assertFalse(s['L'][12]);self.assertFalse(s['hand.L'].any())
 def test_hand_near_floor(self):
  p=np.zeros((30,33,2));p[:,:,1]=.4;c=np.ones((30,33))
  p[:,[27,28,29,30,31,32],1]=.9;p[6:20,[15,19],1]=.895
  s=supports(p,c,30,1.)
  self.assertTrue(s['hand.L'][12]);self.assertFalse(s['hand.R'].any())
 def test_limb_lengths_and_pole(self):
  k,a=project_limb(np.array([0.,1.,0]),np.array([0.,.2,0]),np.array([0,.6,.3]),.45,.45)
  self.assertAlmostEqual(np.linalg.norm(k-[0,1,0]),.45,places=6);self.assertAlmostEqual(np.linalg.norm(a-k),.45,places=6);self.assertGreater(k[2],0)
 def test_floor_only_lifts(self):
  lift=floor_lifts(np.array([.01,-.02,.03,-.005]),.001)
  self.assertTrue(np.all(lift>=0));self.assertTrue(np.all(np.array([.01,-.02,.03,-.005])+lift>=.001-1e-9))
 def test_contact_rejects_offscreen(self):
  p=np.zeros((24,33,2));p[:,:,1]=.4;c=np.ones((24,33))
  p[:,[27,28,29,30,31,32],1]=1.15
  s=supports(p,c,30,1.);self.assertFalse(s['L'].any())
class Identity(unittest.TestCase):
 def test_single_swapped_pose_is_repaired(self):
  from fusion import repair_identity,swap_labels
  p=Fusion().pose();out,flags=repair_identity([p,p,swap_labels(p),p,p],512,910)
  self.assertTrue(flags[2]);self.assertTrue(np.allclose(out[2]['world'],p['world']))

class Interpolation(unittest.TestCase):
 def test_cadence_and_original_samples(self):
  from subframes import interpolation_grid
  grid=interpolation_grid(5,4)
  self.assertEqual(len(grid),20);self.assertTrue(np.allclose(grid[::4],np.arange(5)))
  self.assertEqual(grid[-1],4)

class Hybrid(unittest.TestCase):
 def test_visible_image_guides_camera_world_xy(self):
  from advanced import hybrid_xy
  n=8;p=np.zeros((n,33,2));w=np.zeros((n,33,3));c=np.ones((n,33))
  for j,v in {11:[-.2,.45],12:[.2,.45],23:[-.1,0],24:[.1,0],13:[-.3,.25],14:[.3,.25],15:[-.4,.05],16:[.4,.05],25:[-.12,-.4],26:[.12,-.4],27:[-.1,-.8],28:[.1,-.8]}.items():
   w[:,j,:2]=v;p[:,j]=np.asarray(v)*[.5,-.5]+[.5,.5]
  w[:,15,0]=-.10
  improved,qa=hybrid_xy(w,p,c,30,1.)
  self.assertLess(improved[3,15,0],-.25);self.assertTrue(np.allclose(improved[:,:,2],w[:,:,2]))

class Quality(unittest.TestCase):
 def test_reanchor_gate_rejects_worse_worst_contact(self):
  from reanchor import choose_reanchor
  self.assertFalse(choose_reanchor({'foot':.04,'hand':.10},{'foot':.01,'hand':.11}))
  self.assertTrue(choose_reanchor({'foot':.04,'hand':.10},{'foot':.03,'hand':.09}))
