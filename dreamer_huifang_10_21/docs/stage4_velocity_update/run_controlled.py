"""Controlled production-code velocity-space check on8 fixed train windows."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'embodied/envs'))
from trajectory_dataset import TrajectoryDataset
from trajectory_training import normalizer_payload
from trajectory_diffusion import make_model, collate_samples
from trajectory_metrics import displacement_metrics, constant_velocity, states_from_xy, motion_valid
from audit_trajectory_motion import motion_details


def main():
    output = ROOT/'docs/stage4_velocity_update/controlled_production_1024'
    if output.exists():
        raise ValueError('New output required')
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    ds = TrajectoryDataset(ROOT/'docs/window_preparation/real_single_episode_final/windows/window_dataset_manifest.json',
                           'train', limit=8, seed=0)
    batch = collate_samples([ds[i] for i in range(len(ds))])
    cfg = dict(history=11, future=30, dt=.2, base_dim=16, dim_mults=[1,2], condition_dim=32,
               diffusion_steps=100, beta_schedule='cosine', prediction_type='v_prediction', trajectory_space='velocity')
    model = make_model(cfg, normalizer_payload(ds.normalizer))
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    gt = batch['future_xy'].numpy()*ds.normalizer.std[:2]+ds.normalizer.mean[:2]
    cv = constant_velocity(batch['meta'], 30, .2)
    report = {'scope':'fixed8 train windows only; not validation', 'model_config':cfg,
              'cv':displacement_metrics(cv[:,None],gt), 'probes':{}}
    for step in range(1025):
        if step in (0,32,128,512,1024):
            model.eval()
            with torch.no_grad():
                pred = model.sample(batch['condition'],num_samples=4,method='ddim',steps=20,seed=0)
            xy = pred.numpy()*ds.normalizer.std[:2]+ds.normalizer.mean[:2]
            metrics = displacement_metrics(xy,gt)
            ok, peaks = 0, {'jerk':[],'initial_velocity_jump':[],'accel':[]}
            for i,meta in enumerate(batch['meta']):
                for world in ds.xy_to_world(pred[i].numpy(),meta):
                    states = states_from_xy(world,meta['target_anchor_world'],.2)
                    ok += int(motion_valid(states,.2))
                    details,_ = motion_details(states,.2)
                    peaks['jerk'].append(details['max_jerk'])
                    peaks['accel'].append(details['max_accel'])
                    peaks['initial_velocity_jump'].append(details['initial_velocity_jump_m_per_s'])
            metrics['motion_valid_rate'] = ok/(len(ds)*4)
            metrics['peak_p95'] = {key:float(np.quantile(values,.95)) for key,values in peaks.items()}
            report['probes'][str(step)] = metrics
            (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
            print('[step=%d] ADE=%.4f motion=%.3f jerk95=%.3f' % (step,metrics['mean_ADE_m'],metrics['motion_valid_rate'],metrics['peak_p95']['jerk']),flush=True)
        if step == 1024:
            break
        model.train();optimizer.zero_grad(set_to_none=True)
        loss = model.training_loss(batch['condition'],batch['future_xy'],batch['future_mask'])
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        if (step+1)%128==0:
            print('[opt=%d] loss=%.5f' % (step+1,float(loss.detach())),flush=True)
    torch.save({'diagnostic_only':True,'model_config':cfg,'state_dict':model.state_dict()},output/'model.pt')


if __name__ == '__main__':
    main()
