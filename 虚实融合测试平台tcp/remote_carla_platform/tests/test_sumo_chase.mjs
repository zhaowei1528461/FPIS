import assert from "node:assert/strict";
import {test} from "node:test";
import {readFileSync} from "node:fs";
import {buildScene, guidance, matchLane, ribbon} from "../frontend/sumo-geometry.js";

const local = ([lon, lat]) => [(lon - 114.33163) * 111320 * Math.cos(30.51374 * Math.PI / 180),
  (lat - 30.51374) * 111320];
const file = name => JSON.parse(readFileSync(new URL("../" + name, import.meta.url), "utf8"));
const scene = buildScene(file("frontend/map.geojson"), local);
const {start} = file("config.sumo.json").scenario;
const here = local([start.longitude, start.latitude]);
const heading = 56 * Math.PI / 180;

test("Nanhu start matches an eastbound lane with shared and outside edges", () => {
  const match = matchLane(scene, here);
  assert.ok(match.distance < .5);
  assert.ok(Math.abs(match.heading - heading) < .05);
  for (const kind of ["dash", "white", "yellow"]) assert.ok(scene.lines.some(line => line.kind === kind));
  assert.equal(matchLane(scene, [500, 500]), null);
});

test("both traffic islands use closed inner edges and stay free of tall scenery", () => {
  assert.equal(scene.islands.length, 2);
  for (const [x,y,r] of [[50,41,24],[-73,-42,10]]) {
    const island = scene.islands.find(({center:[a,b]}) => Math.hypot(a-x,b-y) < 2);
    assert.ok(island);
    assert.deepEqual(island.ring[0],island.ring.at(-1));
    assert.ok(island.ring.every(([a,b]) => Math.abs(Math.hypot(a-x,b-y)-r) < 3));
    assert.ok(scene.scenery.every(({point:[a,b]}) => Math.hypot(a-x,b-y) > r));
  }
  assert.ok(scene.lines.some(l => l.kind === "curb" && l.points.every(p => p[2] > 0)));
});

test("lane preview stops at a fork and never guesses the opposite direction", () => {
  const lanes = [
    {center:[[0,0], [0,10]], half:2, next:[]},
    {center:[[0,10], [0,20]], half:2, next:[]},
  ];
  lanes[0].next = [lanes[1]];
  lanes[1].next = [{}, {}];
  const result = guidance({lanes}, [0,3], 0);
  assert.equal(result.label, "车道参考");
  assert.deepEqual(result.points.at(-1), [0,20]);
  assert.equal(guidance({lanes}, [0,3], Math.PI), null);
});

test("use forward plans in priority order without drawing past or disconnected routes", () => {
  const global = [[0,-50],[0,-2],[0,10],[3,21]];
  const plan = [[.2,1],[.2,1],[1,7], [2,13]];
  const result = guidance(scene, [0,0], 0, plan, global);
  assert.equal(result.label, "局部规划");
  assert.deepEqual(result.points.at(-1), [2,13]);
  const fallback = guidance(scene, [0,0], 0, [], global);
  assert.equal(fallback.label, "全局规划");
  assert.ok(fallback.points.every(p => p[1] >= 0));
  assert.equal(guidance(scene, [50,0], 0, null, global), null);
  assert.equal(guidance(scene, [0,0], 0, null, [...global].reverse()), null);
});

test("ribbon width uses meters through turns and repeated samples", () => {
  const {left,right} = ribbon([[0,0],[0,0],[0,6],[4,9]], .9);
  assert.equal(left.length, 3);
  left.forEach(([x,y], i) => assert.ok(Math.abs(Math.hypot(x-right[i][0], y-right[i][1]) - 1.8) < 1e-8));
});
