"""Read-only diagnosis: oracle sampler and fixed-batch learning, not validation.

Production modules and canonical artifacts are never modified. Oracle probes
intentionally know labels and test sampler algebra only; they are not a model.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'embodied/envs'))
from trajectory_dataset import TrajectoryDataset
from trajectory_training import SyntheticTrajectoryDataset, normalizer_payload
from trajectory_diffusion import make_model, TrajectoryDiffusion, collate_samples
from trajectory_metrics import displacement_metrics, constant_velocity, states_from_xy, motion_valid


class OracleDenoiser(nn.Module):
    def __init__(self, labels, prediction_type):
        super().__init__()
        self.register_buffer('labels', labels)
        self.prediction_type = prediction_type

    def encode_condition(self, condition):
        return torch.arange(len(self.labels), dtype=self.labels.dtype, device=self.labels.device)[:, None]

    def predict_noise(self, noisy, times, context):
        labels = self.labels[context[:, 0].long()]
        bar = self.bars[times, None, None]
        noise = (noisy-bar.sqrt()*labels)/(1-bar).sqrt()
        return noise if self.prediction_type == 'epsilon' else bar.sqrt()*noise-(1-bar).sqrt()*labels


@torch.no_grad()
def probe(model, batch, dataset):
    result = {}
    model.eval()
    truth = batch['future_xy'].numpy()*dataset.normalizer.std[:2]+dataset.normalizer.mean[:2]
    cv = constant_velocity(batch['meta'], model.future, dataset.config['dt'])
    result['constant_velocity'] = displacement_metrics(cv[:, None], truth)
    generator = torch.Generator().manual_seed(123)
    noise = torch.randn(batch['future_xy'].shape, generator=generator)
    result['noise_and_x0_errors_by_t'] = {}
    for t in sorted(set([0, model.num_steps//4, model.num_steps//2, model.num_steps*3//4,
                         model.num_steps-2, model.num_steps-1])):
        times = torch.full((len(truth),), t, dtype=torch.long)
        noisy = model.q_sample(batch['future_xy'], times, noise)
        prediction = model.denoiser(noisy, times, batch['condition'])
        bar = model.alpha_bars[t]
        x0, epsilon = model._prediction_to_start_and_noise(noisy, times, prediction)
        result['noise_and_x0_errors_by_t'][str(t)] = {
            'alpha_bar': float(bar), 'epsilon_MSE': float(((epsilon-noise)**2).mean()),
            'x0_RMSE_normalized': float(((x0-batch['future_xy'])**2).mean().sqrt()),
            'epsilon_error_amplification': float(((1-bar)/bar).sqrt())}
    for method, steps in [('ddim', 20), ('ddim', model.num_steps), ('ddpm', model.num_steps)]:
        started = time.perf_counter()
        prediction = model.sample(batch['condition'], num_samples=4, method=method, steps=steps, seed=0)
        local = prediction.numpy()*dataset.normalizer.std[:2]+dataset.normalizer.mean[:2]
        metrics = displacement_metrics(local, truth)
        valid = 0
        for i, metadata in enumerate(batch['meta']):
            world = dataset.xy_to_world(prediction[i].numpy(), metadata)
            for candidate in world:
                states = states_from_xy(candidate, metadata['target_anchor_world'], dataset.config['dt'])
                valid += int(motion_valid(states, dataset.config['dt']))
        metrics.update(max_abs_normalized_xy=float(prediction.abs().max()),
                       motion_valid_rate=valid/(len(truth)*4),
                       elapsed_seconds=time.perf_counter()-started)
        result[method+'_'+str(steps)] = metrics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-manifest')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=1024)
    parser.add_argument('--prediction-type', choices=('epsilon', 'v_prediction'), default='epsilon')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Diagnostic output must be new')
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    dataset = (TrajectoryDataset(args.dataset_manifest, 'train', limit=8, seed=0)
               if args.dataset_manifest else SyntheticTrajectoryDataset('train', limit=8, seed=0))
    batch = collate_samples([dataset[i] for i in range(len(dataset))])
    originals = [ROOT/'embodied/envs'/name for name in ('trajectory_diffusion.py', 'trajectory_dataset.py', 'trajectory_denoiser.py')]
    originals += [Path(args.dataset_manifest)] if args.dataset_manifest else []
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in originals}
    config = dict(history=11, future=30, dt=.2, base_dim=16, dim_mults=[1, 2],
                  condition_dim=32, diffusion_steps=100, beta_schedule='cosine', prediction_type=args.prediction_type)
    model = make_model(config, normalizer_payload(dataset.normalizer))
    oracle = TrajectoryDiffusion(OracleDenoiser(batch['future_xy'].clone(), args.prediction_type), config)
    oracle.denoiser.register_buffer('bars', oracle.alpha_bars.clone())
    oracle_errors = {}
    for method, steps in [('ddim', 20), ('ddim', 100), ('ddpm', 100)]:
        actual = oracle.sample(batch['condition'], num_samples=4, method=method, steps=steps, seed=0)
        error = float((actual-batch['future_xy'][:, None]).abs().max())
        oracle_errors[method+'_'+str(steps)] = error
        assert error < 1e-4, oracle_errors
    result = {'oracle_label_access': 'Only in analytic sampler-algebra probe, never in learned conditions.',
              'oracle_max_abs_errors_normalized': oracle_errors,
              'data_source': 'single_episode_fixed_train_batch' if args.dataset_manifest else 'synthetic_fixed_train_batch',
              'independent_validation': False, 'fixed_batch_size': len(dataset),
              'model_config': config,
              'window_config': dataset.config, 'normalizer': normalizer_payload(dataset.normalizer),
              'label_normalized_min': float(batch['future_xy'].min()),
              'label_normalized_max': float(batch['future_xy'].max()), 'probes': {}}
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    points = {0, 32, 128, 256, 512, args.steps}
    for step in range(args.steps+1):
        if step in points:
            result['probes'][str(step)] = probe(model, batch, dataset)
            (args.output/'diagnosis.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
            view = result['probes'][str(step)]['ddim_20']
            print('[fixed-batch step=%d] ADE=%.3f minADE=%.3f motion=%.3f' % (
                  step, view['mean_ADE_m'], view['minADE_m'], view['motion_valid_rate']), flush=True)
        if step == args.steps:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model.training_loss(batch['condition'], batch['future_xy'], batch['future_mask'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if (step+1) % 128 == 0:
            print('[optimization step=%d] loss=%.6f' % (step+1, float(loss.detach())), flush=True)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == expected for p, expected in before.items())
    result['production_and_manifest_hashes_unchanged'] = before
    result['environment'] = {'python': sys.version.split()[0], 'numpy': np.__version__, 'torch': str(torch.__version__), 'device': 'cpu'}
    (args.output/'diagnosis.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print('Report: '+str(args.output/'diagnosis.json'), flush=True)


if __name__ == '__main__':
    main()
