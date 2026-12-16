import os
import unittest
from uuid import uuid4

from platform_core import Platform
from storage import RedisStore
from test_platform import task_request


@unittest.skipUnless(os.environ.get("NANHU_TEST_REDIS_URL"), "set NANHU_TEST_REDIS_URL for real Redis")
class RedisIntegrationTests(unittest.TestCase):
    def test_lost_notification_is_recovered_from_committed_task_version(self):
        url = os.environ["NANHU_TEST_REDIS_URL"]
        namespace = "nanhu-test:" + uuid4().hex
        sender = RedisStore(url, namespace, namespace + ".")
        receiver = RedisStore(url, namespace, namespace + ".")
        backend = Platform(sender, "vehicle-1", "test_6_15")
        agent = Platform(receiver, "vehicle-1", "test_6_15")
        self.addCleanup(lambda: self.clear_namespace(sender, namespace))
        task_id = backend.create(task_request())["task_id"]
        with receiver.listen("xpcontrolchannel") as sub:
            self.assertIsNone(sub.get_message(timeout=2))
            running = backend.command(task_id, "start")
            notice = sub.get_message(timeout=2)
            self.assertIn(running["task_id"], notice["data"])
        stopped = backend.command(task_id, "stop")
        with receiver.listen("xpcontrolchannel"):
            self.assertEqual(agent.current()["seq"], stopped["seq"])
            self.assertEqual(agent.current()["desired"], "STOPPED")
        self.assertTrue(agent.status(stopped, "VEHICLE", "CANCELLED"))
        self.assertTrue(agent.status(stopped, "CARLA", "CANCELLED"))
        self.assertEqual(backend.snapshot(task_id)["status"], "CANCELLED")

    @staticmethod
    def clear_namespace(store, namespace):
        keys = list(store.client.scan_iter(namespace + ":*"))
        if keys:
            store.client.delete(*keys)
