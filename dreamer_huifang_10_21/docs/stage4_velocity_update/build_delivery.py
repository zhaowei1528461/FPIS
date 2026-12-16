"""Package the optional velocity-space update against the deployed v baseline."""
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
EXISTING = ['embodied/envs/trajectory_diffusion.py','embodied/envs/train_trajectory_diffusion.py',
            'embodied/envs/trajectory_training.py','embodied/envs/audit_trajectory_motion.py',
            'tests/test_trajectory_diffusion.py','tests/test_trajectory_training.py','docs/long_tail_stage4.md']
NEW = ['embodied/envs/trajectory_codec.py','tests/test_trajectory_codec.py','docs/stage4_velocity_space.md']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return Path(path).read_text(encoding='utf-8').replace('\r\n','\n')


def main():
    before = {name:read(HERE/'before'/name) for name in EXISTING}
    after = {name:read(ROOT/name) for name in EXISTING+NEW}
    patch = ''
    for name in EXISTING+NEW:
        original = before.get(name,'')
        assert original != after[name],name
        patch += 'diff --git a/{0} b/{0}\n'.format(name)
        if name in NEW:
            patch += 'new file mode 100644\n'
        patch += ''.join(difflib.unified_diff(original.splitlines(True),after[name].splitlines(True),
                       fromfile='a/'+name if name in before else '/dev/null',tofile='b/'+name))
    patch_bytes = patch.encode('utf-8')
    artifact = ROOT/'artifacts/stage4_velocity_space_update.patch'
    artifact.write_bytes(patch_bytes)
    checks = []
    with tempfile.TemporaryDirectory(prefix='stage4_velocity_patch_') as directory:
        for name,source in before.items():
            path=Path(directory)/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(source.encode())
        for dry in (True,False):
            cmd=['C:/Program Files/Git/usr/bin/patch.exe','--batch','--forward','-p1','-i',str(artifact)]
            if dry:
                cmd.append('--dry-run')
            result=subprocess.run(cmd,cwd=directory,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8')
            checks.append({'dry_run':dry,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
            assert result.returncode==0,result.stdout+result.stderr
        assert all(read(Path(directory)/name)==source for name,source in after.items())
    frozen=json.loads((ROOT/'docs/stage4_diffusion_validation/final_verified/verification.json').read_text())['source_hashes_unchanged']
    assert all(sha((ROOT/name).read_bytes())==expected for name,expected in frozen.items())
    comparisons=[(ROOT/'docs/stage4_diffusion_validation/final_verified/real_train_samples',HERE/'legacy_epsilon'),
                 (ROOT/'docs/stage4_diffusion_diagnosis/real_v_cli_samples',HERE/'legacy_position_v')]
    metric_keys=['mean_ADE_m','mean_FDE_m','minADE_m','minFDE_m','endpoint_diversity_m',
                 'constant_velocity_ADE_m','constant_velocity_FDE_m','noise_prediction_loss','motion_valid_rate']
    for old,new in comparisons:
        left=json.loads((old/'evaluation.json').read_text());right=json.loads((new/'evaluation.json').read_text())
        assert all(left[key]==right[key] for key in metric_keys)
        with np.load(old/'candidate_0000.npz') as a,np.load(new/'candidate_0000.npz') as b:
            assert np.array_equal(a['target_states'],b['target_states']) and np.array_equal(a['target_history'],b['target_history'])
    controlled=json.loads((HERE/'controlled_production_1024/report.json').read_text())
    assert controlled['probes']['1024']['motion_valid_rate']>0
    cli=json.loads((HERE/'velocity_cli_smoke/training_report.json').read_text())
    sampled=json.loads((HERE/'velocity_cli_samples/evaluation.json').read_text())
    audited=json.loads((HERE/'velocity_cli_audit.json').read_text())
    assert cli['exit_code']==0 and cli['train_only_smoke'] and cli['checkpoint_roundtrip_verified']
    assert sampled['trajectory_space']=='velocity' and sampled['prediction_type']=='v_prediction'
    assert all(audited['splits']['train']['metrics'][key]==sampled[key] for key in audited['splits']['train']['metrics'])
    review=json.loads((HERE/'review_summary.json').read_text())
    assert review['critical']==review['important']==0
    evidence={'update':'optional_integrated_velocity_space','full_suite':{'tests':194,'seconds':48.985,'result':'OK'},
              'review':review,'server_user_supplied_audit':json.loads((HERE/'server_motion_audit_excerpt.json').read_text()),
              'controlled_fixed_train_batch':controlled,'real_local_train_only_cli':cli,'real_local_train_only_samples':sampled,
              'actual_legacy_epsilon_and_position_v_outputs_exactly_preserved':True,
              'source_data_and_original_code_hashes_unchanged':frozen,
              'held_out_velocity_validation_run_locally':False,'gpu_velocity_mode_run_locally':False,
              'simulator_verified':False,'full_generation_quality_accepted':False,
              'file_sha256_lf_before':{name:sha(source.encode()) for name,source in before.items()},
              'file_sha256_lf_after':{name:sha(source.encode()) for name,source in after.items()}}
    readme='''Stage4 optional integrated velocity trajectory update

Prerequisite: the deployed Stage4 v-prediction code plus motion audit script.
If all current source files were synced, skip patch application. Otherwise:
  unzip -o stage4_velocity_space_update.zip
  patch --dry-run --batch --forward -p1 < stage4_velocity_space_update.patch &&
  patch --batch --forward -p1 < stage4_velocity_space_update.patch
  python embodied/envs/train_trajectory_diffusion.py --help

Exact current server paths and commands: docs/stage4_velocity_space.md.
New training selects BOTH --prediction-type v_prediction --trajectory-space velocity.
Public inputs/outputs remain normalized future x/y[B,F,2] and[B,K,F,2].
Existing frozen xy/vx/vy statistics and recorded target anchor are reused;
no refit, new data split, clipping, threshold change, or pretrained model.
New velocity mode requires complete future masks. Old position mode is the
default for old configs/checkpoints, including epsilon and position-v models.
Start a new training directory; old weights cannot be relabeled as velocity.
GPU process workaround remains: env -u LD_LIBRARY_PATH -u LD_PRELOAD python ...

Evidence:194 tests passed; both actual old checkpoint outputs exactly preserved.
Fixed8 TRAIN windows at1024 updates: production velocity ADE0.507m/motion37.5%,
position-v ADE3.768m/motion0. This is not independent validation or SUMO validity.
User server train128/val32 each cover only1 parent group; fulltrain has108
and fullval14 groups. The next command keeps the original128/32 windows for
a controlled representation comparison. Broader parent coverage follows.
GPU velocity mode, full-pool quality and independent realval remain unverified locally.
'''
    zip_path=ROOT/'artifacts/stage4_velocity_space_update.zip'
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr(artifact.name,patch_bytes)
        z.writestr('README_stage4_velocity_space.txt',readme.encode('utf-8'))
        z.writestr('stage4_velocity_space_evidence.json',(json.dumps(evidence,indent=2)+'\n').encode())
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None and z.read(artifact.name)==patch_bytes
    report={'zip':str(zip_path),'zip_bytes':zip_path.stat().st_size,'zip_sha256':sha(zip_path.read_bytes()),
            'patch_sha256':sha(patch_bytes),'changed_files':len(EXISTING),'new_files':len(NEW),
            'dry_run_and_apply':checks,'all_applied_files_match':True,'zip_crc_passed':True,
            'frozen_data_unchanged':True,'legacy_checkpoints_outputs_equal':True,'full_suite':evidence['full_suite'],
            'file_sha256_lf_after':evidence['file_sha256_lf_after']}
    (HERE/'delivery_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('zip','zip_bytes','changed_files','new_files','all_applied_files_match','zip_crc_passed')},indent=2))


if __name__=='__main__':
    main()
