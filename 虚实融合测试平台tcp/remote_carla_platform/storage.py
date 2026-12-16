import json
import time
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, field
from threading import RLock


@dataclass
class Update:
    result: object = None
    writes: dict = field(default_factory=dict)
    events: tuple = ()
    history: tuple = ()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class MemoryStore:
    def __init__(self):
        self.values = {}
        self.logs = defaultdict(deque)
        self.lock = RLock()

    def get(self, key):
        with self.lock:
            return deepcopy(self.values.get(key))

    def clock_ms(self):
        return time.time_ns() // 1_000_000

    def atomic(self, keys, operation):
        with self.lock:
            update = operation({key: deepcopy(self.values.get(key)) for key in keys})
            self.values.update(deepcopy(update.writes))
            for key, value, limit in update.history:
                log = self.logs[key]
                log.append(deepcopy(value))
                while len(log) > limit:
                    log.popleft()
            return deepcopy(update.result)

    def history(self, key, limit):
        with self.lock:
            return deepcopy(list(self.logs[key])[-limit:])

    def listen(self, *channels):
        return None


class RedisStore:
    def __init__(self, url, prefix, channel_prefix):
        import redis

        self.client = redis.Redis.from_url(
            url, decode_responses=True, socket_connect_timeout=1, socket_timeout=1,
            health_check_interval=15,
        )
        self.watch_error = redis.WatchError
        self.connection_error = redis.ConnectionError
        self.prefix = prefix + ":"
        self.channel_prefix = channel_prefix

    def get(self, key):
        raw = self.client.get(self.prefix + key)
        return json.loads(raw) if raw is not None else None

    def clock_ms(self):
        seconds, micros = self.client.time()
        return seconds * 1000 + micros // 1000

    def atomic(self, keys, operation):
        with self.client.pipeline() as pipe:
            for _ in range(16):
                try:
                    pipe.watch(*(self.prefix + key for key in keys))
                    data = pipe.mget([self.prefix + key for key in keys])
                    values = {key: json.loads(raw) if raw is not None else None
                              for key, raw in zip(keys, data)}
                    update = operation(values)
                    pipe.multi()
                    for key, value in update.writes.items():
                        pipe.set(self.prefix + key, encode(value))
                    for key, value, limit in update.history:
                        pipe.rpush(self.prefix + key, encode(value))
                        pipe.ltrim(self.prefix + key, -limit, -1)
                    for channel, value in update.events:
                        pipe.publish(self.channel_prefix + channel, encode(value))
                    pipe.execute()
                    return update.result
                except self.watch_error:
                    continue
        raise self.connection_error("Could not commit task state after concurrent Redis updates")

    def history(self, key, limit):
        return [json.loads(value) for value in self.client.lrange(self.prefix + key, -limit, -1)]

    def listen(self, *channels):
        subscription = self.client.pubsub(ignore_subscribe_messages=True)
        try:
            subscription.subscribe(*(self.channel_prefix + name for name in channels))
        except BaseException:
            subscription.close()
            raise
        return subscription
