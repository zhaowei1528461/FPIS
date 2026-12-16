"""Install the Nanhu adapter with targeted, backed-up Dreamer registration edits."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import re
import shutil

DEFAULT_COSIM='''    cosim:
      project_dir: ''
      config_file: examples/nanhu_rl_env.json
      backend: carla
      host: 127.0.0.1
      port: 2000
      eval_port: 3000
      port_stride: 10
      dashboard: True
      dashboard_port: 8765
      open_browser: False
'''

PRESET='''
nanhu_cosim:
  task: cosim_nanhu
  envs.amount: 2
  envs.parallel: process
  envs.restart: False
  wrapper.length: 0
  wrapper.checks: True
  replay: uniform
  danger_posttrain.enabled: False
  encoder.mlp_keys: 'state|route'
  encoder.cnn_keys: '$^'
  decoder.mlp_keys: 'state|route'
  decoder.cnn_keys: '$^'
  run.script: train_eval
  run.eval_every: 10000
  run.eval_initial: False
  run.eval_reuse_train: True
  run.policy_timing: True
'''


def _shared_config(yaml):
    defaults=re.search(r'(?ms)^defaults:\n.*?(?=^\S|\Z)',yaml)
    if defaults is None:raise ValueError('Cannot identify defaults configuration')
    block=defaults.group()
    for key in ('eval_reuse_train','policy_timing'):
        if re.search(r'(?m)^    '+key+':',block):continue
        run=re.search(r'(?m)^  run:[ \t]*$',block)
        if run:
            block=block[:run.end()]+'\n    '+key+': False'+block[run.end():]
        else:block=block.replace('defaults:\n','defaults:\n  run:\n    '+key+': False\n',1)
    yaml=yaml[:defaults.start()]+block+yaml[defaults.end():]
    preset=re.search(r'(?ms)^nanhu_cosim:\n.*?(?=^\S|\Z)',yaml)
    block=preset.group()
    block=re.sub(r'(?m)^  envs\.amount: 1[ \t]*$', '  envs.amount: 2',block)
    for key in ('eval_reuse_train','policy_timing'):
        if not re.search(r'(?m)^  run\.'+key+':',block):block=block.rstrip()+'\n  run.'+key+': True\n\n'
    return yaml[:preset.start()]+block+yaml[preset.end():]


def _shared_source_changes(root,payload,changes):
    edits=json.loads((payload/'shared_eval_edits.json').read_text(encoding='utf-8'))
    for edit in edits:
        if edit['path'] not in ('train.py','embodied/run/train_eval.py','embodied/core/parallel.py'):
            raise ValueError('Unexpected shared evaluation patch target')
        path=root/edit['path']
        code=(changes[path].decode('utf-8') if path in changes else path.read_text(encoding='utf-8-sig'))
        old,new=edit['old'],edit['new']
        if code.count(old)==1:code=code.replace(old,new,1)
        elif new not in code:raise ValueError('Cannot identify Dreamer integration insertion point in '+str(path))
        changes[path]=code.encode('utf-8')


def install(dreamer_root,payload_root=None):
    root=Path(dreamer_root).resolve()
    payload=Path(payload_root or Path(__file__).resolve().parent/'integrations/dreamer').resolve()
    train=root/'train.py';configs=root/'configs.yaml'
    if not train.is_file() or not configs.is_file() or not (root/'embodied/envs').is_dir():
        raise ValueError('Expected Dreamer root containing train.py, configs.yaml and embodied/envs')
    code=train.read_text(encoding='utf-8-sig');yaml=configs.read_text(encoding='utf-8-sig')
    if re.search(r'''(?m)^[ \t]*['"]cosim['"]\s*:''',code):
        if 'embodied.envs.nanhu_cosim:NanhuCosim' not in code:
            raise ValueError('A different cosim registry already exists; refusing to overwrite it')
    else:
        matches=list(re.finditer(r'''(?m)^([ \t]*)['"]sumo['"]\s*:.*$''',code))
        if len(matches)!=1:raise ValueError('Cannot identify the unique SUMO registry insertion point')
        match=matches[0]
        code=code[:match.end()]+"\n"+match.group(1)+"'cosim': 'embodied.envs.nanhu_cosim:NanhuCosim',"+code[match.end():]
    if not re.search(r'(?m)^    cosim:\s*$',yaml):
        match=re.search(r'(?m)^    sumo:\s*$',yaml)
        if match is None:raise ValueError('Cannot identify defaults.env.sumo insertion point')
        yaml=yaml[:match.start()]+DEFAULT_COSIM+yaml[match.start():]
    if not re.search(r'(?m)^nanhu_cosim:\s*$',yaml):yaml=yaml.rstrip()+'\n\n'+PRESET
    yaml=_shared_config(yaml)
    changes={train:code.encode('utf-8'),configs:yaml.encode('utf-8')}
    _shared_source_changes(root,payload,changes)
    for name in ('embodied/envs/nanhu_cosim.py','embodied/run/shared_eval.py','embodied/run/policy_timing.py',
                 'tests/test_nanhu_cosim_env.py','tests/test_shared_eval.py','tests/test_policy_timing.py',
                 'tests/test_parallel_cleanup.py'):
        source=payload/name
        if not source.is_file():raise ValueError('Missing integration payload: '+str(source))
        changes[root/name]=source.read_bytes()
    changes={path:data for path,data in changes.items() if not path.is_file() or path.read_bytes()!=data}
    if not changes:return dict(changed=[],backup=None)
    backup=root/'docs/nanhu_env_integration_backup'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    backup.mkdir(parents=True)
    for path in changes:
        if path.is_file():
            target=backup/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
    for path,data in changes.items():
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_name(path.name+'.nanhu-install.tmp')
        temporary.write_bytes(data);temporary.replace(path)
    return dict(changed=[str(path.relative_to(root)) for path in changes],backup=str(backup))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dreamer-root',type=Path,default=Path(__file__).resolve().parent.parent/'dreamer_huifang_10_21')
    args=parser.parse_args()
    import json
    print(json.dumps(install(args.dreamer_root),indent=2))


if __name__=='__main__':main()
