"""Bounded sensor delivery synchronization; no cross-stream absence guarantee."""
from collections import deque
import threading
import time
from .initialization import CollisionRecorder


class FrameFence:
    def __init__(self,capacity=64):
        self.frames=deque(maxlen=capacity);self.condition=threading.Condition();self.closed=False

    def record(self,sample):
        with self.condition:
            self.frames.append(int(sample.frame));self.condition.notify_all()

    def wait(self,frame,timeout):
        with self.condition:
            delivered=self.condition.wait_for(lambda:self.closed or int(frame) in self.frames,timeout)
            if self.closed:raise RuntimeError('Sensor frame fence closed')
            if not delivered:raise RuntimeError('IMU sensor frame %s delivery timeout'%frame)

    def close(self):
        with self.condition:self.closed=True;self.condition.notify_all()


class SynchronizedCollisionRecorder(CollisionRecorder):
    def __init__(self):
        super().__init__()
        self.lock=threading.RLock();self.condition=threading.Condition(self.lock)
        self.finalized_frame=-1;self.late_error=None

    def record(self,event):
        with self.condition:
            super().record(event)
            if self.start_frame is not None and self.start_frame<int(event.frame)<=self.finalized_frame:
                self.late_error='Collision frame %d arrived after finalized frame %d; episode data is invalid'%(event.frame,self.finalized_frame)
            self.condition.notify_all()

    def check_late(self):
        with self.lock:
            if self.late_error:raise RuntimeError(self.late_error)
            if any(e['other_type'].startswith(('vehicle.','walker.')) for e in self.initialization_events):
                raise RuntimeError('Dynamic initialization contact arrived late; episode data is invalid')

    def wait_callbacks(self,seconds):
        deadline=time.monotonic()+seconds
        with self.condition:
            while time.monotonic()<deadline and self.late_error is None:
                self.condition.wait(deadline-time.monotonic())
            self.check_late()

    def finalize(self,frame,grace=0):
        deadline=time.monotonic()+grace
        with self.condition:
            while time.monotonic()<deadline and self.late_error is None:
                self.condition.wait(deadline-time.monotonic())
            self.check_late()
            collided=any(e['frame']<=frame for e in self.driving_events)
            self.finalized_frame=max(self.finalized_frame,int(frame))
            return collided
