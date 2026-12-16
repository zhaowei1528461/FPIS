import assert from "node:assert/strict";
import {test} from "node:test";
import {FeedRate, MotionBuffer} from "../frontend/tracking.js";

function actor(timestamp, longitude, changes = {}) {
  return {id:"ego", channel:"ego", epoch:"test:1", latitude:30, longitude,
    timestamp, speed:6, heading:56, ...changes};
}

test("motion follows sample time across irregular packet arrivals", () => {
  const track = new MotionBuffer();
  const packets = [[1000,0], [1100,135], [1200,205], [1300,370], [1400,435]];
  let cursor = 0;
  let previous = null;
  for (let now = 300; now <= 490; now += 10) {
    while (cursor < packets.length && packets[cursor][1] <= now) {
      const [stamp, arrival] = packets[cursor++];
      track.push([actor(stamp, 114 + (stamp - 1000) * 1e-8)], arrival);
    }
    const [current] = track.read(now);
    if (previous !== null) {
      assert.ok(Math.abs(current.longitude - previous - 1e-7) < 1e-11,
        "packet jitter must not change animation speed on a straight trajectory");
    }
    previous = current.longitude;
  }
});

test("motion holds the latest sample and resets across gaps and task changes", () => {
  const track = new MotionBuffer();
  track.push([actor(1000,114,{heading:359})], 0);
  track.push([actor(1100,114.000004,{heading:1})], 100);
  const [midpoint] = track.read(270);
  assert.ok(midpoint.heading < 1 || midpoint.heading > 359);
  assert.equal(track.read(1000)[0].longitude, 114.000004);
  assert.equal(track.moving(1000), false);
  track.push([actor(2300,114.000007)], 1300);
  assert.equal(track.read(1300)[0].longitude, 114.000007);
  track.push([actor(2400,114.000009,{epoch:"test:2"})],1400);
  assert.equal(track.read(1400)[0].longitude,114.000009);
  track.push([],1410);
  assert.deepEqual(track.read(1410),[]);
});

test("page rate counts only new snapshots and simulation rate uses the source clock", () => {
  const feed = new FeedRate();
  let frame;
  for (let i = 0; i <= 10; i++) {
    frame = {task_id:"one", command_seq:1, seq:2*i+1, timestamp:1000+100*i, sim_frame:20+2*i};
    feed.observe(frame,100*i);
    if (i < 10) feed.observe(frame,100*i+20);
  }
  assert.deepEqual(feed.observe(frame,1000),{receiveHz:10,simHz:20});
  assert.deepEqual(feed.observe({...frame,task_id:"two"},1100),{});
});
