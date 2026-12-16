"""Read-only motion/road/coverage audit of generated and recorded trajectories.

Uses the same provisional checks as evaluation. Original recorded states,
reconstructed recorded positions, and constant velocity calibrate the checks.
No model weights, source data, thresholds or training code are changed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

try:
    from .trajectory_dataset import TrajectoryDataset
    from .trajectory_training import load_checkpoint, choose_device, write_json
    from .trajectory_diffusion import collate_samples, to_device
    from .trajectory_metrics import (displacement_metrics, constant_velocity,
                                    states_from_xy, motion_valid, PROVISIONAL_LIMITS)
    from .prepare_trajectory_windows import _hash
except ImportError:
    from trajectory_dataset import TrajectoryDataset
    from trajectory_training import load_checkpoint, choose_device, write_json
    from trajectory_diffusion import collate_samples, to_device
    from trajectory_metrics import (displacement_metrics, constant_velocity,
                                   states_from_xy, motion_valid, PROVISIONAL_LIMITS)
    from prepare_trajectory_windows import _hash


def motion_details(states, dt):
    velocity = states[:, 2:4]
    acceleration = np.diff(velocity, axis=0)/dt
    anchor_accel = states[0, 5]*np.array([np.cos(states[0, 4]), np.sin(states[0, 4])])
    jerk = np.diff(np.vstack((anchor_accel, acceleration)), axis=0)/dt
    speed = np.linalg.norm(velocity[1:], axis=-1)
    tangent = np.stack((np.cos(states[1:, 4]), np.sin(states[1:, 4])), axis=-1)
    longitudinal = np.sum(acceleration*tangent, axis=-1)
    lateral = np.abs(velocity[1:, 0]*acceleration[:, 1]-velocity[1:, 1]*acceleration[:, 0])/np.maximum(speed, 1e-6)
    yaw_rate = np.arctan2(np.sin(np.diff(states[:, 4])), np.cos(np.diff(states[:, 4])))/dt
    peaks = {'max_speed': float(np.max(speed)),
             'max_accel': float(max(0., np.max(longitudinal))),
             'max_decel': float(max(0., -np.min(longitudinal))),
             'max_jerk': float(np.max(np.linalg.norm(jerk, axis=-1))),
             'max_yaw_rate': float(np.max(np.abs(yaw_rate))),
             'max_lateral_accel': float(np.max(lateral))}
    failures = [key for key, value in peaks.items() if value > PROVISIONAL_LIMITS[key]+1e-7]
    if bool(not failures) != motion_valid(states, dt):
        raise RuntimeError('Diagnostic breakdown differs from the production motion check')
    peaks['initial_velocity_jump_m_per_s'] = float(np.linalg.norm(velocity[1]-velocity[0]))
    # Exclude anchor-dependent intervals to distinguish initial joining from
    # noise throughout the predicted trajectory (when at least4 points exist).
    peaks['interior_jerk_after_first_3_intervals'] = float(np.max(np.linalg.norm(jerk[3:], axis=-1))) if len(jerk) > 3 else None
    return peaks, failures


class Summary:
    def __init__(self):
        self.total = self.valid = self.road_checked = self.road_valid = 0
        self.failures, self.peaks = Counter(), {}
        self.worst = None

    def add(self, states, dt, metadata, road):
        peaks, failures = motion_details(states, dt)
        self.total += 1
        self.valid += int(not failures)
        self.failures.update(failures)
        for key, value in peaks.items():
            if value is not None:
                self.peaks.setdefault(key, []).append(value)
        if self.worst is None or peaks['max_jerk'] > self.worst['peaks']['max_jerk']:
            self.worst = {'episode_id': metadata['episode_id'], 'target_id': metadata['target_id'],
                          'window_index': metadata['window_index'], 'failures': failures, 'peaks': peaks}
        reference = metadata['position_reference']
        if road is not None and reference in ('center', 'front_bumper_center'):
            center = states.copy()
            if reference == 'front_bumper_center':
                center[:, :2] -= .5*center[:, 6:7]*np.stack((np.cos(center[:, 4]), np.sin(center[:, 4])), axis=-1)
            self.road_checked += 1
            self.road_valid += int(road.footprint_valid(center))

    def report(self):
        return {'trajectories': self.total, 'motion_valid_rate': self.valid/self.total if self.total else None,
                'violation_counts': dict(self.failures),
                'peak_p95': {key: float(np.quantile(values, .95)) for key, values in self.peaks.items()},
                'road_checked_samples': self.road_checked,
                'road_valid_rate': self.road_valid/self.road_checked if self.road_checked else None,
                'worst_jerk_case': self.worst}


@torch.no_grad()
def audit(model, dataset, args, device):
    model.eval()
    sources = {key: Summary() for key in ('predicted', 'recorded_states', 'recorded_xy_reconstructed', 'constant_velocity')}
    episodes, parents, metric_sums = set(), set(), Counter()
    dt, future = dataset.config['dt'], dataset.config['future']
    for number, start in enumerate(range(0, len(dataset), args.batch_size)):
        samples = [dataset[i] for i in range(start, min(start+args.batch_size, len(dataset)))]
        batch = to_device(collate_samples(samples), device)
        sampled = model.sample(batch['condition'], num_samples=args.samples, method='ddim',
                               steps=args.sampling_steps, seed=args.seed+number).cpu().numpy()
        prediction = sampled*dataset.normalizer.std[:2]+dataset.normalizer.mean[:2]
        truth = batch['future_xy'].cpu().numpy()*dataset.normalizer.std[:2]+dataset.normalizer.mean[:2]
        baseline = constant_velocity(batch['meta'], future, dt)
        metrics = displacement_metrics(prediction, truth)
        cv_metrics = displacement_metrics(baseline[:, None], truth)
        metrics.update(constant_velocity_ADE_m=cv_metrics['mean_ADE_m'], constant_velocity_FDE_m=cv_metrics['mean_FDE_m'])
        metric_sums.update({key: value*len(samples) for key, value in metrics.items()})
        for i, metadata in enumerate(batch['meta']):
            episodes.add(metadata['episode_id'])
            parents.add(metadata['parent_group_id'])
            row = dataset.row(metadata['dataset_index'])
            grid = dataset._grid(metadata['episode_id'])
            target = grid.npc_ids.index(metadata['target_id'])
            offset = row['start_grid_index']+dataset.config['history']
            recorded = np.vstack((metadata['target_anchor_world'], grid.npcs[offset:offset+future, target]))
            real_xy = dataset.xy_to_world(samples[i]['future_xy'], metadata)
            cv_xy = dataset.xy_to_world((baseline[i]-dataset.normalizer.mean[:2])/dataset.normalizer.std[:2], metadata)
            loaded_map = dataset.maps.load(metadata['source_cfg'])
            road = loaded_map[0] if loaded_map else None
            for name, states in [('recorded_states', recorded),
                 ('recorded_xy_reconstructed', states_from_xy(real_xy, metadata['target_anchor_world'], dt)),
                 ('constant_velocity', states_from_xy(cv_xy, metadata['target_anchor_world'], dt))]:
                sources[name].add(states, dt, metadata, road)
            for xy in dataset.xy_to_world(sampled[i], metadata):
                sources['predicted'].add(states_from_xy(xy, metadata['target_anchor_world'], dt), dt, metadata, road)
        print('[audit %s %d/%d]' % (dataset.split, start+len(samples), len(dataset)), file=sys.stderr, flush=True)
    entries = [entry for entry in dataset.entries.values() if entry['split'] == dataset.split]
    return {'coverage': {'selected_windows': len(dataset), 'selected_episodes': len(episodes),
             'selected_parent_groups': len(parents), 'full_split_episodes': len(entries),
             'full_split_parent_groups': len(set(e['parent_group_id'] for e in entries)),
             'full_split_windows': dataset.manifest['split_window_counts'][dataset.split]},
            'metrics': {key: value/len(dataset) for key, value in metric_sums.items()},
            'sources': {key: value.report() for key, value in sources.items()},
            'target_selection': 'fixed training hash at epoch0' if dataset.split == 'train' else 'closest complete target at anchor'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--dataset-manifest', required=True)
    parser.add_argument('--split-manifest')
    parser.add_argument('--input-root')
    parser.add_argument('--map-root')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--train-limit', type=int, default=128, help='0 skips the train audit')
    parser.add_argument('--val-limit', type=int, default=32, help='0 skips the val audit')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--sampling-steps', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args(argv)
    try:
        if (min(args.train_limit, args.val_limit) < 0 or not (args.train_limit or args.val_limit)
                or min(args.batch_size, args.samples) < 1):
            raise ValueError('Invalid audit counts')
        if args.output.exists():
            raise ValueError('Audit output must be a new file')
        torch.set_num_threads(1)
        device = choose_device(args.device)
        model, checkpoint = load_checkpoint(args.checkpoint, device)
        if checkpoint['dataset_source'] != 'recorded_sumo':
            raise ValueError('This audit requires a recorded SUMO dataset')
        reports = {}
        for split, limit in [('train', args.train_limit), ('val', args.val_limit)]:
            if not limit:
                continue
            dataset = TrajectoryDataset(args.dataset_manifest, split, input_root=args.input_root,
                split_manifest=args.split_manifest, map_root=args.map_root, seed=checkpoint['seed'],
                max_neighbors=checkpoint['training_options']['max_neighbors'], limit=limit)
            if dataset.fingerprint != checkpoint['dataset_fingerprint']:
                raise ValueError('Audit dataset fingerprint differs from checkpoint')
            if not len(dataset):
                raise ValueError('Requested audit split is empty; use a limit of0 to skip it')
            reports[split] = audit(model, dataset, args, device)
        result = {'exit_code': 0, 'checkpoint': str(Path(args.checkpoint).resolve()),
                  'checkpoint_sha256': _hash(args.checkpoint), 'device': str(device),
                  'checkpoint_epoch': checkpoint['epoch'], 'optimization_steps': checkpoint['optimization_steps'],
                  'prediction_type': model.prediction_type, 'samples_per_window': args.samples,
                  'trajectory_space': model.trajectory_space,
                  'motion_limits': PROVISIONAL_LIMITS, 'splits': reports, 'simulation_verified': False,
                  'notes': ['Violation counts overlap; each failed trajectory may violate multiple thresholds.',
                            'Recorded positions and constant velocity use the same state reconstruction as generated candidates.',
                            'Train target choices are frozen at epoch0 for this audit; optimization varies targets each epoch.',
                            'Road checks use current bound geometry; map identity at recording is not certified.',
                            'All motion limits are provisional and are not calibrated per vehicle type.']}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
        compact = {key: value for key, value in result.items() if key != 'splits'}
        compact['report_path'] = str(args.output.resolve())
        compact['splits'] = {name: dict(report, sources={key: {k: v for k, v in source.items() if k != 'worst_jerk_case'}
                               for key, source in report['sources'].items()}) for name, report in reports.items()}
    except (ImportError, ValueError, KeyError, OSError, RuntimeError) as error:
        compact = {'exit_code': 1, 'error': type(error).__name__+': '+str(error)}
    print(json.dumps(compact, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return compact['exit_code']


if __name__ == '__main__':
    sys.exit(main())
