"""Manage the vehicle's local SSH forwards when configured."""
import socket
import subprocess
import time
from contextlib import contextmanager
from urllib.parse import urlsplit


def valid_port(value, field):
    if type(value) is not int or not 1 <= value <= 65535:
        raise ValueError(f"{field} must be a port between 1 and 65535")
    return value


def ssh_forward_command(settings, redis_url, web_url):
    local_ports = []
    forwards = []
    endpoints = (("redis.url", redis_url, ("redis", "rediss"), "remote_redis_port"),
                 ("agent.web_url", web_url, ("http", "https"), "remote_web_port"))
    for field, url, schemes, remote in endpoints:
        endpoint = urlsplit(url or "")
        if endpoint.scheme not in schemes or endpoint.hostname != "127.0.0.1":
            raise ValueError(f"{field} must use 127.0.0.1 when SSH forwards are managed by the Agent")
        local = valid_port(endpoint.port, field)
        remote_port = valid_port(settings.get(remote), f"ssh.{remote}")
        local_ports.append(local)
        forwards.extend(("-L", f"127.0.0.1:{local}:127.0.0.1:{remote_port}"))
    if len(set(local_ports)) != len(local_ports):
        raise ValueError("Redis and Web require different local forwarded ports")
    host = settings.get("host")
    user = settings.get("user")
    for name, value in (("host", host), ("user", user)):
        if not isinstance(value, str) or not value or any(char.isspace() for char in value) or "@" in value:
            raise ValueError(f"Invalid ssh.{name}")
    port = valid_port(settings.get("port", 22), "ssh.port")
    arguments = ["ssh", "-NT", "-o", "ExitOnForwardFailure=yes",
                 "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8",
                 "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
                 "-p", str(port), *forwards, "--", f"{user}@{host}"]
    return arguments, tuple(local_ports)


def port_listens(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.25):
            return True
    except OSError:
        return False


@contextmanager
def vehicle_tunnel(settings, redis_url, web_url):
    if settings is None:
        yield None
        return
    command, ports = ssh_forward_command(settings, redis_url, web_url)
    for port in ports:
        if port_listens(port):
            raise RuntimeError(f"Local port {port} is already in use. Close the old tunnel or reuse it with ssh=null.")
    process = subprocess.Popen(command)
    try:
        deadline = time.monotonic() + 60
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"SSH forwarding exited with code {process.returncode}")
            if all(port_listens(port) for port in ports):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("SSH forwarding did not start within 60 seconds")
            time.sleep(0.1)
        yield process
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
