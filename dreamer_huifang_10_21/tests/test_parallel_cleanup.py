from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import embodied


class Resource:
    def __init__(self,path):self.path=path
    def ping(self):return True
    def fail(self):raise RuntimeError('step failed')
    def close(self):
        with open(self.path,'a') as stream:stream.write('closed\n')


class ParallelCleanupTests(unittest.TestCase):
    def test_closing_unused_worker_does_not_construct_an_environment(self):
        def fail():raise AssertionError('Unexpected environment construction')
        env=embodied.Parallel(fail,'process')
        env.close();env.close()

    def test_normal_process_shutdown_closes_remote_resources_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'closed.txt'
            env=embodied.Parallel(lambda:Resource(str(path)),'process')
            self.assertTrue(env.ping()())
            env.close();env.close()
            self.assertEqual(path.read_text(),'closed\n')

    def test_failed_remote_call_closes_resources_before_reporting_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'closed.txt'
            env=embodied.Parallel(lambda:Resource(str(path)),'process')
            self.assertTrue(env.ping()())
            try:
                with self.assertRaisesRegex(Exception,'step failed'):env.fail()()
                self.assertEqual(path.read_text(),'closed\n')
            finally:
                try:env.close()
                except Exception:pass
