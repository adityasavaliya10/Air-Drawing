import sys
import time
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from air_drawing import App, SmoothPoint

def hand(x,y=180,pinched=False):
    p=np.tile([float(x),330.],(21,1))
    p[9]=[x,230]; p[8]=[x,y]; p[4]=[x+(15 if pinched else 80),y]
    return p

class DrawingTests(unittest.TestCase):
    def test_instant_colour_persists_after_tracking_loss(self):
        app=App()
        stamp=time.perf_counter()
        app.process((stamp,[hand(50,20)],8))
        self.assertEqual(app.colour_name,'GREEN')
        app.expire(stamp+1)
        app.process((stamp+1.1,[hand(300)],8))
        self.assertEqual(app.colour_name,'GREEN')
        app.process((stamp+1.13,[hand(170,20)],8))
        self.assertEqual(app.colour_name,'BLUE')
        self.assertFalse(app.erase)
    def test_short_tracking_gap_keeps_line(self):
        app=App(); stamp=time.perf_counter()
        app.process((stamp,[hand(100)],8))
        app.process((stamp+.033,[hand(110)],8))
        app.process((stamp+.066,[],8))
        app.expire(stamp+.08)
        app.process((stamp+.10,[hand(135)],8))
        self.assertTrue(app.mask[180,120]>0)
    def test_pinch_and_long_loss_lift_pen(self):
        app=App(); stamp=time.perf_counter()
        app.process((stamp,[hand(100)],8)); app.process((stamp+.033,[hand(110)],8))
        app.process((stamp+.066,[hand(110,pinched=True)],8))
        self.assertIsNone(app.states[0].last)
        app.expire(stamp+1)
        self.assertFalse(app.states[0].visible)
    def test_black_erase_and_clear(self):
        app=App(); app.select('BLACK'); app.segment((100,100),(200,100))
        self.assertEqual(app.mask[100,150],255)
        self.assertTrue(np.all(app.ink[100,150]==0))
        app.select('ERASE'); app.segment((150,80),(150,120))
        self.assertEqual(app.mask[100,150],0)
        app.select('CLEAR'); self.assertFalse(app.mask.any())
    def test_visible_camera_and_only_six_tools(self):
        app=App(); frame=app.display(np.full((480,640,3),100,np.uint8),30)
        self.assertTrue(np.all(frame[300,300]==100))
        self.assertEqual([b[0] for b in app.buttons],['GREEN','BLUE','BLACK','RED','CLEAR','ERASE'])
    def test_smoothing_is_finite_and_moves_toward_target(self):
        f=SmoothPoint(); f.update((0,0),1)
        p=f.update((100,100),1.033)
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue((p>0).all() and (p<=100).all())

if __name__=='__main__': unittest.main()
