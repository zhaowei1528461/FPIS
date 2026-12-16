import logging
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

LOG = logging.getLogger(__name__)


def carla_listening(carla):
    try:
        with socket.create_connection((carla["host"], carla["port"]), timeout=0.5):
            return True
    except OSError:
        return False


class SimulationServices:
    """Reuse existing services; manage only processes started by this launcher."""
    def __init__(self, settings):
        self.settings = settings
        self.processes = []

    def __enter__(self):
        return self

    def ensure(self, name, ready):
        if ready():
            return
        spec = self.settings.get(name) or {}
        command = spec.get("command")
        if not command:
            raise RuntimeError(f"{name} is unreachable. Set server.{name}.command or start the existing service.")

        cwd = Path(spec["cwd"]).expanduser() if spec.get("cwd") else None
        process = subprocess.Popen(command, cwd=cwd, start_new_session=os.name == "posix")
        self.processes.append((name, process))
        LOG.info("Started %s (pid %s)", name, process.pid)
        deadline = time.monotonic() + spec.get("startup_timeout", 60)
        while time.monotonic() < deadline:
            if ready():
                return
            if process.poll() is not None:
                raise RuntimeError(f"{name} exited with code {process.returncode}")
            time.sleep(0.5)
        raise RuntimeError(f"Timed out waiting for {name}")

    @staticmethod
    def stop_process(process):
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
        elif process.poll() is None:
            process.terminate()
        else:
            return
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    return
            else:
                process.kill()
            process.wait()

    def __exit__(self, exc_type, exc, traceback):
        for name, process in reversed(self.processes):
            try:
                self.stop_process(process)
            except OSError as error:
                LOG.error("Could not stop %s: %s", name, error)
