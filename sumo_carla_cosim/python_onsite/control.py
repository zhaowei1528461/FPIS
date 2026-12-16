"""Original brake LUT selection, front-wheel feedforward and fixed LQR gains."""
import csv
import math
from pathlib import Path
from .geometry import clamp


class BrakeLUT:
    def __init__(self,path):
        with Path(path).open(newline='',encoding='utf-8-sig') as file:
            reader=csv.reader(file)
            next(reader)
            self.rows=[tuple(float(v) for v in row[:3]) for row in reader if len(row)>=3]
        if not self.rows or any(not all(math.isfinite(v) for v in row) for row in self.rows):
            raise ValueError('Empty or invalid brake LUT')

    def pressure(self,speed,deceleration):
        if deceleration<=0:
            return 0.0
        close=[r for r in self.rows if abs(r[0]-speed)<=.1]
        if close:
            return max(0.0,min(close,key=lambda r:abs(r[2]-deceleration))[1])
        return max(0.0,min(self.rows,key=lambda r:abs(r[2]-deceleration)+.1*abs(r[0]-speed))[1])


class LongitudinalControl:
    def __init__(self,lut,config):
        self.lut,self.config=lut,config
        self.integral=0.0

    def pressure(self,speed,target):
        if speed<1:
            self.integral=0.0
        self.integral=clamp(self.integral+target-speed,-5,5)
        acceleration=clamp(target-speed+.0002*self.integral,
                           -self.config.max_deceleration,self.config.max_acceleration)
        return self.lut.pressure(speed,-acceleration) if acceleration<-.05 else 0.0


def feedforward(speed,curvature,config):
    cf,cr,lf,lr=config.cornering_front,config.cornering_rear,config.lf,config.lr
    return math.degrees(curvature*(cf*cr*(lf+lr)**2+(cr*lr-cf*lf)*config.mass*speed**2)/(cf*cr*(lf+lr)))


def lqr_feedback(ed,ed_dot,ephi,ephi_dot):
    return -(ephi*50.0142+ephi_dot*.1093+ed*10*1.2018+ed_dot*.0013)


class SteeringFilter:
    def __init__(self):
        self.values=[]
        self.last_output=self.raw_input=self.smoothed_output=0.0
        self.rate_limited=False

    def update(self,value,seconds,dt,max_rate_deg_s=0.0):
        count=max(1,int(round(seconds/dt)))
        if not self.values:
            self.values=[0.0]*count
        self.values=(self.values+[value])[-count:]
        self.raw_input=value
        self.smoothed_output=sum((i+1)*v for i,v in enumerate(self.values))/(len(self.values)*(len(self.values)+1)/2)
        output=self.smoothed_output
        if max_rate_deg_s>0:
            output=clamp(output,self.last_output-max_rate_deg_s*dt,self.last_output+max_rate_deg_s*dt)
        self.rate_limited=abs(output-self.smoothed_output)>1e-9
        self.last_output=output
        return output
