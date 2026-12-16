import csv
import json
import math
import socket
import time
from pathlib import Path
from config import SUBSCRIBER


HOST = SUBSCRIBER["host"]
PORT = SUBSCRIBER["port"]
CSV_PATH = Path(SUBSCRIBER["csv_path"])
DEFAULT_ALT = SUBSCRIBER["default_alt"]
DEFAULT_THROTTLE = SUBSCRIBER["default_throttle"]
DEFAULT_STEER = SUBSCRIBER["default_steer"]
DEFAULT_BRAKE = SUBSCRIBER["default_brake"]
MAX_SLEEP_SEC = SUBSCRIBER["max_sleep_sec"]
HEARTBEAT_INTERVAL_SEC = SUBSCRIBER["heartbeat_interval_sec"]
RECONNECT_INTERVAL_SEC = SUBSCRIBER["reconnect_interval_sec"]


def recv_json_line(sock, buffer):
    while "\n" not in buffer:
        data = sock.recv(65535)
        if not data:
            raise ConnectionError("Server closed the connection")
        buffer += data.decode("utf-8")

    line, buffer = buffer.split("\n", 1)
    return json.loads(line), buffer


def send_json_line(sock, payload):
    sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))


def wait_for_start_command(sock):
    recv_buffer = ""

    while True:
        heartbeat = {
            "type": "heartbeat",
            "status": "online",
            "timestamp": time.time(),
        }
        send_json_line(sock, heartbeat)
        print("heartbeat sent")

        sock.settimeout(HEARTBEAT_INTERVAL_SEC)
        try:
            response, recv_buffer = recv_json_line(sock, recv_buffer)
        except socket.timeout:
            continue
        finally:
            sock.settimeout(None)

        if response.get("type") == "control" and response.get("command") == "start":
            print("received start command")
            return recv_buffer


def connect_and_wait_for_start():
    while True:
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

        try:
            client.connect((HOST, PORT))
            print(f"Connected to {HOST}:{PORT}")
            recv_buffer = wait_for_start_command(client)
            return client, recv_buffer
        except OSError as exc:
            client.close()
            print(f"connect failed: {exc}, retry in {RECONNECT_INTERVAL_SEC:.1f}s")
            time.sleep(RECONNECT_INTERVAL_SEC)


def to_float(row, key, default=0.0):
    value = row.get(key, "")
    if value is None or value == "":
        return float(default)
    return float(value)


def iter_messages(csv_path):
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        previous_ros_time = None

        for row_index, row in enumerate(reader, start=1):
            lat_raw = row.get("latitude")
            lon_raw = row.get("longitude")

            if not lat_raw or not lon_raw:
                continue

            ros_time = to_float(row, "ros_time_sec", 0.0)
            yaw = to_float(row, "yaw", 0.0)
            vx = to_float(row, "vx", 0.0)
            vy = to_float(row, "vy", 0.0)
            speed = math.sqrt(vx * vx + vy * vy)

            msg = {
                "lat": float(lat_raw),
                "lon": float(lon_raw),
                "alt": DEFAULT_ALT,
                "yaw": yaw,
                "speed": speed,
                "throttle": DEFAULT_THROTTLE,
                "steer": DEFAULT_STEER,
                "brake": DEFAULT_BRAKE,
            }

            if previous_ros_time is None:
                sleep_sec = 0.0
            else:
                sleep_sec = max(0.0, min(ros_time - previous_ros_time, MAX_SLEEP_SEC))

            previous_ros_time = ros_time
            yield row_index, sleep_sec, msg


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

    client, recv_buffer = connect_and_wait_for_start()

    try:
        for row_index, sleep_sec, msg in iter_messages(CSV_PATH):
            if sleep_sec > 0.0:
                time.sleep(sleep_sec)

            while True:
                try:
                    msg["type"] = "ego_state"
                    send_json_line(client, msg)
                    response, recv_buffer = recv_json_line(client, recv_buffer)
                    break
                except (ConnectionError, OSError) as exc:
                    print(f"connection lost: {exc}, reconnecting...")
                    try:
                        client.close()
                    except OSError:
                        pass
                    client, recv_buffer = connect_and_wait_for_start()

            if response.get("type") != "traffic_state":
                print(f"unexpected response: {response}")
                continue

            traffic = response.get("background_traffic", [])

            print(
                f"row={row_index} "
                f"lat={msg['lat']:.8f} lon={msg['lon']:.8f} "
                f"yaw={msg['yaw']:.3f} speed={msg['speed']:.3f} sleep={sleep_sec:.3f} "
                f"traffic_n={len(traffic)}"
            )

            for vehicle in traffic[:5]:
                print(
                    f"  npc id={vehicle.get('id')} "
                    f"lat={vehicle.get('lat', 0.0):.8f} "
                    f"lon={vehicle.get('lon', 0.0):.8f} "
                    f"heading_deg={float(vehicle.get('heading_deg', vehicle.get('yaw', 0.0))):.3f} "
                    f"speed={float(vehicle.get('speed', 0.0)):.3f}"
                )
    finally:
        try:
            client.close()
        except OSError:
            pass


if __name__ == "__main__":
    main()
