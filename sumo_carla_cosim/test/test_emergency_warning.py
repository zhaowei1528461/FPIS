"""Trigger real SUMO hard braking; preserve other warnings and vehicle motion."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

BASE=Path(__file__).resolve().parents[1]


class EmergencyWarningTests(unittest.TestCase):
    def test_real_sumo_hard_braking_is_suppressed_without_hiding_other_warnings(self):
        binary=shutil.which('sumo')
        if not binary:
            candidate=Path('C:/Program Files (x86)/Eclipse/Sumo/bin/sumo.exe')
            if candidate.is_file():binary=str(candidate)
        if not binary:self.skipTest('SUMO binary is not installed')
        code=r'''
import json,sys,types
sys.modules['carla']=types.ModuleType('carla')
from cosim.sumo_compat import load_sumo_tools
sumolib,traci=load_sumo_tools()
sumolib.checkBinary=lambda name:sys.argv[2]
if sys.argv[3]=='baseline':
    original=traci.start
    def baseline(command,*args,**kwargs):
        command=list(command)
        command[command.index('--emergencydecel.warning-threshold')+1]='1.1'
        return original(command,*args,**kwargs)
    traci.start=baseline
from cosim.sumo_simulation import SumoSimulation
simulation=SumoSimulation(sys.argv[1],.1)
trajectory=[]
try:
    traci.route.add('brake_route',['13'])
    traci.vehicle.add('brake_probe','brake_route',departPos='5',departSpeed='0')
    traci.simulationStep()
    traci.vehicle.setSpeedMode('brake_probe',0)
    for speed in [20,0,20,0,20,0]:
        traci.vehicle.setSpeed('brake_probe',speed)
        traci.simulationStep()
        trajectory.append([traci.vehicle.getSpeed('brake_probe'),list(traci.vehicle.getPosition('brake_probe'))])
finally:simulation.close()
print('TRAJECTORY='+json.dumps(trajectory))
'''
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            # This unused type intentionally generates a different warning.
            (folder/'types.rou.xml').write_text('<routes><vType id="other_warning" decel="4.5" emergencyDecel="1"/></routes>')
            config=ET.Element('configuration');inputs=ET.SubElement(config,'input')
            ET.SubElement(inputs,'net-file',value=str(BASE.parent/'nanhu_map/nanhu.net.xml'))
            ET.SubElement(inputs,'route-files',value=str(folder/'types.rou.xml'))
            cfg=folder/'probe.sumocfg';ET.ElementTree(config).write(cfg,encoding='utf-8',xml_declaration=True)
            outputs=[]
            for mode in ('baseline','production'):
                result=subprocess.run([sys.executable,'-c',code,str(cfg),binary,mode],cwd=BASE,
                    capture_output=True,encoding='utf-8',errors='replace',timeout=30,
                    env=dict(os.environ,PYTHONIOENCODING='utf-8'))
                self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
                outputs.append(result)
            baseline,fixed=outputs
            self.assertIn('performs emergency braking',baseline.stderr)
            self.assertNotIn('performs emergency braking',fixed.stderr)
            self.assertIn("for vType 'other_warning'",fixed.stderr)
            def trajectory(result):
                return json.loads(next(line.split('=',1)[1] for line in result.stdout.splitlines() if line.startswith('TRAJECTORY=')))
            self.assertEqual(trajectory(baseline),trajectory(fixed))
