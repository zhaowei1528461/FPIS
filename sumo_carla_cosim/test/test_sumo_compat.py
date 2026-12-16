"""Use the real TraCI encoder against a simulated legacy protocol boundary."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


class SumoCompatibilityTests(unittest.TestCase):
    def client(self,error=None):
        import types
        import traci
        from traci._vehicle import VehicleDomain
        class Connection:
            def __init__(self):
                self.calls=[]
            def _sendCmd(self,command,variable,identifier,format,*values):
                self.calls.append((format,values))
                if error:
                    raise traci.exceptions.TraCIException(error)
                if values[0]>6:
                    raise traci.exceptions.TraCIException('MoveToXY vehicle should obtain: edgeID, lane, x, y, angle and optionally keepRouteFlag.')
        connection=Connection()
        domain=VehicleDomain()
        domain._setConnection(connection)
        return types.SimpleNamespace(vehicle=domain,constants=traci.constants,
            exceptions=traci.exceptions),connection

    def test_legacy_server_receives_six_compound_values(self):
        from cosim.sumo_compat import move_to_xy
        client,connection=self.client()
        move_to_xy(client,'ego',10,20,90)
        self.assertEqual(connection.calls[-1],('tsidddb',(6,'',0,10,20,90,2)))

    def test_unrelated_traci_error_is_not_retried(self):
        from cosim.sumo_compat import move_to_xy
        client,connection=self.client("Vehicle 'ego' is not known")
        with self.assertRaisesRegex(client.exceptions.TraCIException,'not known'):
            move_to_xy(client,'ego',10,20,90)
        self.assertEqual(len(connection.calls),1)

    def test_legacy_connection_reuses_compatible_form_on_next_frame(self):
        from cosim.sumo_compat import move_to_xy
        client,connection=self.client()
        move_to_xy(client,'ego',10,20,90)
        move_to_xy(client,'ego',11,20,90)
        self.assertEqual([values[0] for _,values in connection.calls],[7,6,6])

    def test_sumo_home_tools_precede_other_installed_traci(self):
        package=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            tools=root/'sumo'/'tools'
            wrong=root/'other'
            for folder,marker in ((tools,'correct'),(wrong,'wrong')):
                for name in ('traci','sumolib'):
                    destination=folder/name
                    destination.mkdir(parents=True)
                    (destination/'__init__.py').write_text('MARKER=%r\n'%marker,encoding='utf-8')
            code='from cosim.sumo_compat import load_sumo_tools; a,b=load_sumo_tools(); assert a.MARKER==b.MARKER=="correct", (a.__file__,b.__file__)'
            env=dict(os.environ,SUMO_HOME=str(root/'sumo'),PYTHONPATH=str(wrong)+os.pathsep+str(package))
            result=subprocess.run([sys.executable,'-c',code],cwd=directory,env=env,
                capture_output=True,encoding='utf-8',errors='replace')
            self.assertEqual(result.returncode,0,result.stderr)
