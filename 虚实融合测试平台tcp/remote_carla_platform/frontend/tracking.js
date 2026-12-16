const metersPerDegree = 111320;

function validPosition(actor) {
  return actor && Number.isFinite(actor.longitude) && Number.isFinite(actor.latitude);
}

function continuous(previous, next) {
  const seconds = (next.timestamp - previous.timestamp) / 1000;
  if (previous.epoch !== next.epoch || seconds <= 0 || seconds > 0.8) return false;
  const distance = metersPerDegree * Math.hypot(
    (next.longitude - previous.longitude) * Math.cos(next.latitude * Math.PI / 180),
    next.latitude - previous.latitude,
  );
  // A reported speed spike must not turn a position jump into a continuous trail.
  const speed = Math.min(35, Math.max(previous.speed || 0, next.speed || 0));
  return distance <= 3 + seconds * (speed + 4);
}

export class TrailStore {
  constructor(limit) {
    this.limit = limit;
    this.tracks = new Map();
    this.visible = new Set();
    this.seq = 0;
  }

  push(frame, actors) {
    if (!frame || !Number.isFinite(frame.timestamp) || frame.seq <= this.seq) return;
    this.seq = frame.seq;
    const visible = new Set();
    const epoch = (frame.scene ?? "") + ":" + frame.command_seq;
    for (const actor of actors.filter(validPosition)) {
      const id = String(actor.id) + ":" + (actor.sumo_id ?? "");
      const track = this.tracks.get(id) ?? [];
      const last = track[track.length - 1];
      const point = {...actor, timestamp:frame.timestamp, epoch};
      point.breakBefore = !last || !this.visible.has(id) || !continuous(last, point);
      if (last && !point.breakBefore && last.longitude === point.longitude && last.latitude === point.latitude) {
        track[track.length - 1] = {...point, breakBefore:last.breakBefore};
      } else {
        track.push(point);
      }
      if (track.length > this.limit) track.shift();
      this.tracks.delete(id);
      this.tracks.set(id, track);
      visible.add(id);
    }
    this.visible = visible;
    while (this.tracks.size > 100) this.tracks.delete(this.tracks.keys().next().value);
  }

  paths(since = -Infinity, activeOnly = false) {
    const paths = [];
    for (const [id, track] of this.tracks) {
      if (activeOnly && !this.visible.has(id)) continue;
      let segment = [];
      for (const point of track) {
        if (point.timestamp < since) continue;
        if (point.breakBefore) {
          if (segment.length > 1) paths.push(segment);
          segment = [];
        }
        segment.push([point.longitude, point.latitude]);
      }
      if (segment.length > 1) paths.push(segment);
    }
    return paths;
  }
}

const playbackDelayMs = 220;
const retainedMotionMs = 1000;

function playbackTime(entry, now) {
  return now - entry.offset - playbackDelayMs;
}

function interpolate(entry, now) {
  const at = playbackTime(entry, now);
  const {samples} = entry;
  const nextIndex = samples.findIndex(sample => sample.timestamp >= at);
  if (nextIndex === -1) return samples.at(-1);
  if (nextIndex === 0) return samples[0];
  const start = samples[nextIndex - 1], target = samples[nextIndex];
  const ratio = (at - start.timestamp) / (target.timestamp - start.timestamp);
  const headingDelta = (target.heading - start.heading + 540) % 360 - 180;
  return {
    ...target,
    longitude: start.longitude + (target.longitude - start.longitude) * ratio,
    latitude: start.latitude + (target.latitude - start.latitude) * ratio,
    heading: (start.heading + headingDelta * ratio + 360) % 360,
  };
}

export class MotionBuffer {
  constructor() {
    this.entries = new Map();
  }

  push(actors, now) {
    const incoming = new Map();
    for (const actor of actors.filter(validPosition)) {
      const id = actor.channel + ":" + actor.id + ":" + (actor.sumo_id ?? "");
      const previous = this.entries.get(id);
      const last = previous?.samples.at(-1);
      const observedOffset = now - actor.timestamp;
      if (actor.historical || !last || last.epoch !== actor.epoch) {
        incoming.set(id, {samples:[actor], offset:observedOffset});
      } else if (last.timestamp >= actor.timestamp) {
        incoming.set(id, previous);
      } else if (continuous(last, actor)) {
        previous.samples.push(actor);
        while (previous.samples.length > 2 &&
               previous.samples[1].timestamp < actor.timestamp - retainedMotionMs) {
          previous.samples.shift();
        }
        // Reduce an initially late clock anchor gradually. Longer packet delays leave the playhead alone.
        const adjustment = (actor.timestamp - last.timestamp) * .04;
        previous.offset = Math.max(previous.offset - adjustment, Math.min(previous.offset, observedOffset));
        incoming.set(id, previous);
      } else {
        incoming.set(id, {samples:[actor], offset:observedOffset});
      }
    }
    this.entries = incoming;
  }

  read(now) {
    return [...this.entries.values()].map(entry => interpolate(entry, now));
  }

  moving(now) {
    return [...this.entries.values()].some(entry => {
      const at = playbackTime(entry, now);
      return entry.samples.some((sample, i) => i > 0 && sample.timestamp > at &&
        (sample.longitude !== entry.samples[i - 1].longitude ||
         sample.latitude !== entry.samples[i - 1].latitude ||
         sample.heading !== entry.samples[i - 1].heading));
    });
  }
}

export class FeedRate {
  constructor() {
    this.epoch = null;
    this.frames = [];
    this.lastSeq = null;
  }

  observe(frame, now) {
    const epoch = frame ? frame.task_id + ":" + frame.command_seq + ":" + (frame.scene ?? "") : null;
    if (epoch !== this.epoch) {
      this.epoch = epoch;
      this.frames = [];
      this.lastSeq = null;
    }
    if (frame && (this.lastSeq === null || frame.seq > this.lastSeq)) {
      this.frames.push({arrival:now, timestamp:frame.timestamp, simFrame:frame.sim_frame});
      this.lastSeq = frame.seq;
    }
    while (this.frames.length && this.frames[0].arrival < now - 3000) this.frames.shift();
    const first = this.frames[0], last = this.frames.at(-1);
    if (!first || now - first.arrival < 600 || first === last) return {};
    const receiveHz = 1000 * (this.frames.length - 1) / (now - first.arrival);
    const steps = last.simFrame - first.simFrame;
    const interval = last.timestamp - first.timestamp;
    const simHz = steps >= 0 && interval > 0 ? 1000 * steps / interval : undefined;
    return {receiveHz, simHz};
  }
}
