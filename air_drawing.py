"""Air Drawing: four colours, immediate hover selection, clear and erase.
Python 3.11; install requirements.txt, then run python air_drawing.py.
"""
import argparse
import itertools
import math
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

W, H = 640, 480
BAR = 52
GRACE = .22
WINDOW = 'Air Drawing'
TOOLS = [('GREEN', (45, 215, 55)), ('BLUE', (245, 105, 25)),
         ('BLACK', (0, 0, 0)), ('RED', (40, 40, 245)),
         ('CLEAR', (65, 65, 75)), ('ERASE', (65, 65, 75))]

class SmoothPoint:
    def __init__(self):
        self.p = self.raw = self.stamp = None
        self.velocity = np.zeros(2)
    @staticmethod
    def alpha(cutoff, dt):
        return 1 / (1 + 1 / (2 * math.pi * cutoff * dt))
    def update(self, point, stamp):
        point = np.asarray(point, dtype=float)
        if self.p is None:
            self.p = point.copy(); self.raw = point.copy(); self.stamp = stamp
            return self.p.copy()
        dt = float(np.clip(stamp-self.stamp, .001, .25))
        self.velocity += self.alpha(1.5, dt) * ((point-self.raw)/dt-self.velocity)
        self.p += self.alpha(5.5+.045*np.linalg.norm(self.velocity), dt)*(point-self.p)
        self.raw = point.copy(); self.stamp = stamp
        return self.p.copy()

class State:
    def __init__(self):
        self.palm = None; self.seen = -1
        self.filter = SmoothPoint(); self.last = self.cursor = None
        self.pinched = False; self.hover = None; self.visible = False
    def lift(self, reset=False):
        self.last = None
        if reset: self.filter = SmoothPoint()

def assign(states, palms, stamp):
    old = [i for i,s in enumerate(states) if s.palm is not None and stamp-s.seen <= GRACE]
    n = min(len(old), len(palms)); choices = {}
    if n:
        for slots in itertools.permutations(old, n):
            for indices in itertools.permutations(range(len(palms)), n):
                pairs = tuple(sorted(zip(slots, indices)))
                choices[pairs] = sum(np.linalg.norm(states[s].palm-palms[i]) for s,i in pairs)
    matches = {}; used = set()
    if choices:
        for slot,i in min(choices, key=choices.get):
            if np.linalg.norm(states[slot].palm-palms[i]) <= 145:
                matches[i] = slot; used.add(slot)
    for i in range(len(palms)):
        if i in matches: continue
        available = [s for s in range(len(states)) if s not in used]
        if not available: continue
        slot = min(available, key=lambda s: states[s].seen)
        states[slot] = State(); matches[i] = slot; used.add(slot)
    return matches

class Webcam:
    def __init__(self, index):
        self.lock = threading.Lock(); self.latest = None; self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, args=(index,), daemon=True)
        self.thread.start()
    def run(self, index):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform=='win32' else cv2.CAP_ANY)
        try:
            if not cap.isOpened():
                raise RuntimeError('Cannot open webcam. Close other camera apps or try --camera 1.')
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
            cap.set(cv2.CAP_PROP_FPS, 30); cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            failures = 0
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    failures += 1
                    if failures >= 15: raise RuntimeError('Webcam stopped responding.')
                    self.stop.wait(.02); continue
                failures = 0
                frame = cv2.flip(frame, 1)
                if frame.shape[:2] != (H,W): frame = cv2.resize(frame, (W,H))
                with self.lock: self.latest = (time.perf_counter(), frame)
        except Exception as exc: self.error = str(exc)
        finally: cap.release()
    def get(self):
        with self.lock: return self.latest

class Tracker:
    def __init__(self, camera, count, width):
        self.camera = camera; self.count = count; self.width = width
        self.lock = threading.Lock(); self.latest = None; self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
    def run(self):
        try:
            with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=self.count,
                    model_complexity=0, min_detection_confidence=.55, min_tracking_confidence=.5) as model:
                previous = -1
                while not self.stop.is_set():
                    item = self.camera.get()
                    if item is None or item[0] == previous:
                        self.stop.wait(.002); continue
                    stamp, frame = item; previous = stamp
                    small = cv2.resize(frame, (self.width, round(H*self.width/W)), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB); rgb.flags.writeable = False
                    started = time.perf_counter(); result = model.process(rgb)
                    elapsed = (time.perf_counter()-started)*1000
                    hands = [np.array([(p.x*W,p.y*H) for p in hand.landmark])
                             for hand in (result.multi_hand_landmarks or [])]
                    with self.lock: self.latest = (stamp, hands, elapsed)
        except Exception as exc: self.error = str(exc)
    def get(self):
        with self.lock: return self.latest

class App:
    def __init__(self, count=2):
        self.states = [State() for _ in range(count)]
        self.ink = np.zeros((H,W,3), np.uint8); self.mask = np.zeros((H,W), np.uint8)
        self.colour_name = 'RED'; self.colour = TOOLS[3][1]; self.erase = False; self.enabled = True
        self.last_result = -1; self.ai_fps = self.model_ms = 0.
        self.buttons = [(name, colour, (round(i*W/6)+4,5,round((i+1)*W/6)-4,44))
                        for i,(name,colour) in enumerate(TOOLS)]
    def lift_all(self):
        for s in self.states: s.lift()
    def hit(self,x,y):
        return next((name for name,_,(x1,y1,x2,y2) in self.buttons
                     if x1<=x<=x2 and y1<=y<=y2), None)
    def select(self,name):
        if name=='CLEAR':
            self.ink.fill(0); self.mask.fill(0); self.lift_all()
        elif name=='ERASE':
            if not self.erase: self.lift_all()
            self.erase = True
        else:
            for label,colour in TOOLS[:4]:
                if label==name:
                    if self.colour_name!=label or self.erase: self.lift_all()
                    self.colour_name=label; self.colour=colour; self.erase=False; return
    def mouse(self,event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            name=self.hit(x,y)
            if name: self.select(name)
    def segment(self,a,b):
        width=32 if self.erase else 5; value=0 if self.erase else 255
        pa=tuple(int(round(v*16)) for v in a); pb=tuple(int(round(v*16)) for v in b)
        cv2.line(self.mask,pa,pb,value,width,cv2.LINE_8,4)
        if not self.erase: cv2.line(self.ink,pa,pb,self.colour,width,cv2.LINE_8,4)
        point=tuple(int(round(v)) for v in b)
        cv2.circle(self.mask,point,width//2,value,-1)
        if not self.erase: cv2.circle(self.ink,point,width//2,self.colour,-1)
    def process(self,item):
        stamp,hands,self.model_ms=item
        if stamp==self.last_result: return
        if self.last_result>0:
            fps=1/max(stamp-self.last_result,.001)
            self.ai_fps=fps if not self.ai_fps else .85*self.ai_fps+.15*fps
        self.last_result=stamp
        for s in self.states: s.visible=False
        palms=[np.mean(p[[0,5,9,13,17]],axis=0) for p in hands]
        matches=assign(self.states,palms,stamp)
        for i,p in enumerate(hands):
            if i not in matches: continue
            s=self.states[matches[i]]; gap=stamp-s.seen if s.seen>=0 else float('inf')
            s.visible=True; s.palm=palms[i]; s.seen=stamp
            raw=np.clip(p[8],(0,0),(W-1,H-1)); x,y=map(int,raw)
            ratio=np.linalg.norm(p[8]-p[4])/max(np.linalg.norm(p[0]-p[9]),1.)
            s.pinched=bool(ratio < (.39 if s.pinched else .26))
            if y<BAR:
                s.lift(True); s.cursor=(x,y); tool=self.hit(x,y)
                if tool is not None and tool!=s.hover: self.select(tool)
                s.hover=tool; continue
            if s.hover is not None: s.lift(True)
            s.hover=None
            if gap>GRACE: s.lift(True)
            smooth=s.filter.update(raw,stamp); s.cursor=tuple(map(int,smooth))
            if not (self.enabled and not s.pinched and BAR<=smooth[1]<H-24):
                s.lift(); continue
            current=tuple(map(float,smooth))
            if s.last is None: s.last=current; continue
            distance=math.dist(current,s.last)
            if distance>220 or (gap>.10 and distance>145):
                s.lift(True); s.last=current; continue
            self.segment(s.last,current); s.last=current
    def expire(self,now):
        for s in self.states:
            if s.seen>=0 and now-s.seen>GRACE:
                s.lift(True); s.visible=False; s.hover=None
    def display(self,frame,camera_fps):
        cv2.copyTo(self.ink,self.mask,frame); frame[:BAR]=(25,25,30)
        for name,colour,(x1,y1,x2,y2) in self.buttons:
            cv2.rectangle(frame,(x1,y1),(x2,y2),colour,-1)
            selected=(name=='ERASE' and self.erase) or (name==self.colour_name and not self.erase)
            if selected: cv2.rectangle(frame,(x1,y1),(x2,y2),(255,255,255),2)
            text=(15,15,15) if name=='GREEN' else (255,255,255)
            cv2.putText(frame,name,(x1+12,y1+25),0,.46,text,1,cv2.LINE_AA)
        for s in self.states:
            if not s.visible or s.cursor is None: continue
            paused=s.pinched or not self.enabled or s.cursor[1]<BAR
            cv2.circle(frame,s.cursor,8,(255,255,255),2,cv2.LINE_AA)
            cv2.circle(frame,s.cursor,5,(230,230,230) if paused else self.colour,2,cv2.LINE_AA)
        frame[-24:]=(25,25,30)
        text=f'{"ERASE" if self.erase else self.colour_name} | CAM {camera_fps:.0f} FPS | AI {self.ai_fps:.0f} FPS / {self.model_ms:.0f}ms | {"ON" if self.enabled else "PAUSED"}'
        cv2.putText(frame,text,(8,H-8),0,.38,(230,255,230),1,cv2.LINE_AA)
        return frame
    def save(self):
        out=Path(__file__).resolve().parent/'saved_drawings'; out.mkdir(exist_ok=True)
        name=datetime.now().strftime('AirDrawing_%Y%m%d_%H%M%S_%f')
        white=np.full_like(self.ink,255); cv2.copyTo(self.ink,self.mask,white)
        transparent=cv2.cvtColor(self.ink,cv2.COLOR_BGR2BGRA); transparent[:,:,3]=self.mask
        for suffix,image in [('.png',white),('_transparent.png',transparent)]:
            ok,data=cv2.imencode('.png',image)
            if not ok: raise RuntimeError('PNG encoding failed.')
            data.tofile(str(out/(name+suffix)))
        print('Saved:',out)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--hands',type=int,choices=[1,2],default=2)
    parser.add_argument('--tracking-width',type=int,choices=[256,320,480,640],default=320)
    args=parser.parse_args()
    if not hasattr(mp,'solutions'): raise RuntimeError('Install mediapipe==0.10.21 using requirements.txt.')
    cv2.setNumThreads(2)
    app=App(args.hands)
    cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL|cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW,960,720); cv2.setMouseCallback(WINDOW,app.mouse)
    camera=Webcam(args.camera); tracker=Tracker(camera,args.hands,args.tracking_width)
    started=time.perf_counter(); last_camera=-1; camera_fps=0.; fullscreen=False
    print('Hover: GREEN / BLUE / BLACK / RED / CLEAR / ERASE. Pinch stops ink.')
    print('SPACE pause; F fullscreen; S save; Q or Escape exit. CLEAR cannot be undone.')
    try:
        while True:
            now=time.perf_counter()
            if camera.error: raise RuntimeError(camera.error)
            if tracker.error: raise RuntimeError(tracker.error)
            item=camera.get(); fresh=False
            if item:
                stamp,raw=item; frame=raw.copy(); fresh=now-stamp<.35
                if last_camera>0 and stamp!=last_camera:
                    fps=1/max(stamp-last_camera,.001)
                    camera_fps=fps if not camera_fps else .85*camera_fps+.15*fps
                last_camera=stamp
            else:
                frame=np.zeros((H,W,3),np.uint8)
                cv2.putText(frame,'Opening webcam...',(180,240),0,.7,(255,255,255),2)
                if now-started>12: raise RuntimeError('No webcam frames. Try --camera 1.')
            result=tracker.get()
            if fresh and result is not None and now-result[0]<.3: app.process(result)
            app.expire(now)
            if not fresh: app.lift_all()
            cv2.imshow(WINDOW,app.display(frame,camera_fps))
            delay=max(1,int((1/30-(time.perf_counter()-now))*1000))
            key=cv2.waitKey(delay)&255
            if key in (27,ord('q')) or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1: break
            if key==32: app.enabled=not app.enabled; app.lift_all()
            elif key==ord('s'):
                try: app.save()
                except Exception as exc: print('Save failed:',exc)
            elif key==ord('f'):
                fullscreen=not fullscreen
                cv2.setWindowProperty(WINDOW,cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    finally:
        tracker.stop.set(); camera.stop.set()
        tracker.thread.join(timeout=2); camera.thread.join(timeout=1)
        cv2.destroyAllWindows()

if __name__=='__main__': main()
