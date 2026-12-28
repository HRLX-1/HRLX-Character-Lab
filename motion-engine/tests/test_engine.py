import unittest,numpy as np
from core import smooth_track, rotation_between, ik_knee, contact_runs, apply_corrections
class Core(unittest.TestCase):
 def test_smooth_missing(self):
  t=np.arange(20.); p=np.stack([t,t*0,t*0],1); p[4:7]=999
  c=np.ones(20);c[4:7]=0
  out=smooth_track(p,c,30); self.assertLess(np.max(np.abs(out[:,0]-t)),1.)
 def test_opposite_vectors(self):
  self.assertTrue(np.allclose(rotation_between([1,0,0],[-1,0,0]).apply([1,0,0]),[-1,0,0],atol=1e-6))
 def test_ik_fixed_lengths(self):
  h=np.array([0.,1,0]); ankle=np.array([.1,.3,.1])
  k,a=ik_knee(h,ankle,np.array([0,.6,.2]),.42,.43)
  self.assertAlmostEqual(np.linalg.norm(k-h),.42,places=6);self.assertAlmostEqual(np.linalg.norm(a-k),.43,places=6)
 def test_contact_runs(self):
  self.assertEqual(contact_runs([0,1,1,1,0,1,0],min_frames=3),[(1,4)])
 def test_correction(self):
  p=np.zeros((8,33,3));c=np.ones((8,33));pix=np.zeros((8,33,2))
  apply_corrections(p,c,pix,[{"frame":3,"joint":27,"world":[1,2,3],"pixel":[.4,.5]}])
  self.assertTrue(np.allclose(p[3,27],[1,2,3]));self.assertTrue(np.allclose(pix[3,27],[.4,.5]))
if __name__=='__main__':unittest.main()
