"""Controlled diagnostic experiment; no production code or data changes."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'embodied/envs'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trajectory_dataset import TrajectoryDataset
from trajectory_training import normalizer_payload
from trajectory_diffusion import make_model, collate_samples
from trajectory_metrics import states_from_xy
from audit_trajectory_motion import motion_details
from diagnose_sampling import probe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--steps', type=int, default=1024)
    p.add_argument('--weights', type=float, nargs=3, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('New output required')
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    ds = TrajectoryDataset(ROOT/'docs/window_preparation/real_single_episode_final/windows/window_dataset_manifest.json',
                           'train', limit=8, seed=0)
    batch = collate_samples([ds[i] for i in range(len(ds))])
    cfg = dict(history=11, future=30, dt=.2, base_dim=16, dim_mults=[1, 2],
               condition_dim=32, diffusion_steps=100, beta_schedule='cosine', prediction_type='v_prediction')
    model = make_model(cfg, normalizer_payload(ds.normalizer))
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    scales = [5., 5., 15.]
    report = {'scope': 'fixed eight TRAIN windows, not independent validation', 'weights': args.weights,
              'scales': scales, 'base': 'v_prediction', 'probes': {}}
    for step in range(args.steps+1):
        if step in (0, 128, 512, args.steps):
            result = probe(model, batch, ds)
            sample = model.sample(batch['condition'], num_samples=4, method='ddim', steps=20, seed=0)
            j, a, initial = [], [], []
            for i, meta in enumerate(batch['meta']):
                for xy in ds.xy_to_world(sample[i].numpy(), meta):
                    peaks, _ = motion_details(states_from_xy(xy, meta['target_anchor_world'], .2), .2)
                    j.append(peaks['max_jerk']); a.append(peaks['max_accel']); initial.append(peaks['initial_velocity_jump_m_per_s'])
            result['motion_peaks_p95'] = dict(jerk=float(np.quantile(j,.95)), accel=float(np.quantile(a,.95)),
                                             initial_velocity_jump=float(np.quantile(initial,.95)))
            report['probes'][str(step)] = result
            (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
            print('[step=%d] ADE=%.4f motion=%.3f jerk95=%.2f' % (step, result['ddim_20']['mean_ADE_m'],
                  result['ddim_20']['motion_valid_rate'], result['motion_peaks_p95']['jerk']), flush=True)
        if step == args.steps:
            break
        model.train()
        opt.zero_grad(set_to_none=True)
        t = torch.randint(model.num_steps, (len(ds),))
        noise = torch.randn_like(batch['future_xy'])
        base = model.training_loss(batch['condition'], batch['future_xy'], batch['future_mask'], t=t, noise=noise)
        noisy = model.q_sample(batch['future_xy'], t, noise)
        prediction = model.denoiser(noisy, t, batch['condition'])
        clean, _ = model._prediction_to_start_and_noise(noisy, t, prediction)
        error = (clean-batch['future_xy'])*model.denoiser.condition_encoder.state_std[:2]
        terms = []
        for weight, scale in zip(args.weights, scales):
            error = (error-torch.cat((torch.zeros_like(error[:, :1]), error[:, :-1]), dim=1))/.2
            terms.append(weight*F.smooth_l1_loss(error/scale, torch.zeros_like(error)))
        loss = base+sum(terms)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if (step+1) % 128 == 0:
            print('[opt=%d] loss=%.5f base=%.5f' % (step+1, float(loss.detach()), float(base.detach())), flush=True)
    torch.save({'diagnostic_only': True, 'config': cfg, 'state_dict': model.state_dict()}, args.output/'model.pt')


if __name__ == '__main__':
    main()
