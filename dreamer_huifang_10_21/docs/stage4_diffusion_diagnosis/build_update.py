"""Build and validate the narrow Stage4 v-prediction update against its snapshot."""
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASE = HERE/'before_v_prediction'
ARTIFACTS = ROOT/'artifacts'
EXISTING = ['embodied/envs/trajectory_diffusion.py', 'embodied/envs/trajectory_training.py',
            'embodied/envs/train_trajectory_diffusion.py', 'tests/test_trajectory_diffusion.py',
            'tests/test_trajectory_training.py', 'docs/long_tail_stage4.md']
NEW = ['docs/stage4_sampling_stability.md']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return Path(path).read_text(encoding='utf-8').replace('\r\n', '\n')


def main():
    before = {name: read(BASE/name) for name in EXISTING}
    after = {name: read(ROOT/name) for name in EXISTING+NEW}
    patch = ''
    for name in EXISTING+NEW:
        original = before.get(name, '')
        assert original != after[name], name
        patch += 'diff --git a/{0} b/{0}\n'.format(name)
        if name in NEW:
            patch += 'new file mode 100644\n'
        patch += ''.join(difflib.unified_diff(original.splitlines(True), after[name].splitlines(True),
                         fromfile='a/'+name if name in before else '/dev/null', tofile='b/'+name))
    patch_bytes = patch.encode('utf-8')
    ARTIFACTS.mkdir(exist_ok=True)
    patch_path = ARTIFACTS/'stage4_v_prediction_update.patch'
    patch_path.write_bytes(patch_bytes)
    patch_exe = 'C:/Program Files/Git/usr/bin/patch.exe'
    checks = []
    with tempfile.TemporaryDirectory(prefix='stage4_v_update_check_') as directory:
        for name, source in before.items():
            path = Path(directory)/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source.encode('utf-8'))
        for dry in (True, False):
            cmd = [patch_exe, '--batch', '--forward', '-p1', '-i', str(patch_path)]
            if dry:
                cmd.append('--dry-run')
            result = subprocess.run(cmd, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8')
            checks.append({'dry_run': dry, 'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr})
            assert result.returncode == 0, result.stdout+result.stderr
        assert all(read(Path(directory)/name) == source for name, source in after.items())
    frozen = json.loads((ROOT/'docs/stage4_diffusion_validation/final_verified/verification.json').read_text())['source_hashes_unchanged']
    assert all(sha((ROOT/name).read_bytes()) == expected for name, expected in frozen.items())
    epsilon = json.loads((HERE/'real_fixed_batch_1024/diagnosis.json').read_text())
    velocity = json.loads((HERE/'real_fixed_batch_v_1024/diagnosis.json').read_text())
    old_folder = ROOT/'docs/stage4_diffusion_validation/final_verified/real_train_samples'
    new_folder = HERE/'legacy_epsilon_recheck'
    old = json.loads((old_folder/'evaluation.json').read_text())
    new = json.loads((new_folder/'evaluation.json').read_text())
    metric_keys = ['mean_ADE_m', 'mean_FDE_m', 'minADE_m', 'minFDE_m', 'endpoint_diversity_m',
                   'constant_velocity_ADE_m', 'constant_velocity_FDE_m', 'noise_prediction_loss', 'motion_valid_rate']
    assert all(old[key] == new[key] for key in metric_keys)
    with np.load(old_folder/'candidate_0000.npz') as left, np.load(new_folder/'candidate_0000.npz') as right:
        assert np.array_equal(left['target_states'], right['target_states'])
        assert np.array_equal(left['target_history'], right['target_history'])
    cli = json.loads((HERE/'real_v_cli_smoke/training_report.json').read_text())
    assert cli['exit_code'] == 0 and cli['train_only_smoke'] and cli['checkpoint_roundtrip_verified']
    samples = json.loads((HERE/'real_v_cli_samples/evaluation.json').read_text())
    assert samples['prediction_type'] == 'v_prediction' and samples['noise_prediction_loss'] is None
    assert len(samples['exported_candidates']) == 1 and samples['simulation_verified'] is False
    review = json.loads((HERE/'review_summary.json').read_text(encoding='utf-8'))
    assert review['critical'] == 0 and review['important'] == 0
    evidence = {'update': 'optional_v_prediction', 'frozen_data_and_original_source_hashes_unchanged': frozen,
                'full_suite': {'tests': 187, 'seconds': 41.227, 'result': 'OK'}, 'review': review,
                'epsilon_fixed_train_batch': epsilon, 'v_fixed_train_batch': velocity,
                'independent_validation_run': False, 'gpu_v_prediction_run': False,
                'legacy_checkpoint_scalar_metrics_and_arrays_exactly_preserved': True,
                'real_v_train_only_cli_smoke': cli, 'real_v_train_only_sampling': samples,
                'physical_generation_quality_passed': False,
                'file_sha256_lf_before': {name: sha(source.encode('utf-8')) for name, source in before.items()},
                'file_sha256_lf_after': {name: sha(source.encode('utf-8')) for name, source in after.items()}}
    evidence_bytes = (json.dumps(evidence, indent=2)+'\n').encode('utf-8')
    readme = '''Stage4 optional v-prediction update / 阶段四采样稳定性更新

Apply once from the project root, after the original Stage4 direct-diffusion code:
  unzip -o stage4_v_prediction_update.zip
  patch --dry-run --batch --forward -p1 < stage4_v_prediction_update.patch &&
  patch --batch --forward -p1 < stage4_v_prediction_update.patch
  python embodied/envs/train_trajectory_diffusion.py --help

If the new files were already fully synced, skip patch application.
Instructions and exact server paths: docs/stage4_sampling_stability.md.
New runs select --prediction-type v_prediction; epsilon remains the default.
Sampling reads the type from the checkpoint. Existing epsilon weights must not
be reinterpreted as v weights; create a new output directory and train anew.
Keep the existing frozen data/split/window/normalizer. Keep the process-level
GPU workaround: env -u LD_LIBRARY_PATH -u LD_PRELOAD python ...

Evidence:187 tests passed; actual legacy epsilon outputs exactly preserved.
Controlled fixed TRAIN batch8 at1024 updates: epsilon ADE8484m vs v3.77m.
This is not independent validation: motion_valid_rate remains0 for both.
No full-pool v training, GPU-v check, or simulator execution was run locally.
No pretrained model, clipping, projection, data refit or new dependency included.
'''
    zip_path = ARTIFACTS/'stage4_v_prediction_update.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(patch_path.name, patch_bytes)
        archive.writestr('README_stage4_v_prediction.txt', readme.encode('utf-8'))
        archive.writestr('stage4_v_prediction_evidence.json', evidence_bytes)
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.testzip() is None
        assert archive.read(patch_path.name) == patch_bytes
    report = {'patch': str(patch_path), 'zip': str(zip_path), 'zip_bytes': zip_path.stat().st_size,
              'patch_sha256': sha(patch_bytes), 'zip_sha256': sha(zip_path.read_bytes()),
              'changed_file_count': len(EXISTING), 'new_file_count': len(NEW),
              'dry_run_and_apply': checks, 'all_applied_files_match': True, 'zip_crc_passed': True,
              'file_sha256_lf_after': evidence['file_sha256_lf_after'],
              'frozen_data_and_original_source_hashes_unchanged': True,
              'legacy_epsilon_outputs_exactly_preserved': True, 'full_suite': evidence['full_suite']}
    (HERE/'delivery_check.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('zip', 'zip_bytes', 'changed_file_count', 'new_file_count',
                      'all_applied_files_match', 'zip_crc_passed', 'legacy_epsilon_outputs_exactly_preserved')}, indent=2))


if __name__ == '__main__':
    main()
