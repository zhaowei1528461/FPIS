"""Per-source-frame risk; predictions never feed back into the controller."""
import math
import numpy as np
from .geometry import clamp
from .risk_prediction import MapCtraPredictor,ego_prediction
from .risk_cost import TrajectoryRiskEvaluator


class TrajectoryRisk:
    def __init__(self,settings,weight,map_data,planner_horizon=5.):
        settings.validate()
        if settings.horizon_s>planner_horizon+1e-8:raise ValueError('Risk horizon exceeds planner horizon')
        if not math.isfinite(weight) or not 0<=weight<=1:raise ValueError('Invalid trajectory risk weight')
        self.settings,self.weight=settings,weight
        self.times=np.arange(1,int(round(settings.horizon_s/settings.dt_s))+1)*settings.dt_s
        self.predictor=MapCtraPredictor(map_data,settings)
        self.evaluator=TrajectoryRiskEvaluator()

    def compute(self,controller,decision,frame,*,predictions_out=None):
        ego,details=ego_prediction(controller,decision,frame.ego,self.times)
        predictions=[];diagnostics=[]
        for ob in sorted(frame.obstacles,key=lambda item:item.id):
            prediction,info=self.predictor.predict(ob,self.times)
            predictions.append(prediction);diagnostics.append(info)
        raw=float(self.evaluator.total_costs(ego,predictions)) if predictions else 0.
        if not math.isfinite(raw):raise ValueError('Nonfinite trajectory risk evaluator output at source frame %s'%frame.frame)
        if predictions_out is not None:
            predictions_out.extend(predictions)
        return dict(raw_risk=raw,weighted_risk=clamp(self.weight*raw,0.,1.),source_frame=frame.frame,
            source_time_s=frame.sim_time,horizon_s=self.settings.horizon_s,dt_s=self.settings.dt_s,
            npc_count=len(predictions),map_matched_count=sum(bool(d['lane_sequence']) for d in diagnostics),
            map_fallback_count=sum(bool(d['fallback_reason']) for d in diagnostics),npcs=diagnostics,**details)
