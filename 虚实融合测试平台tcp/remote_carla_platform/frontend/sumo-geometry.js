// Local coordinates are east/north in meters. Headings are clockwise from north.
const length = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const mix = (a, b, t) => [a[0] + (b[0]-a[0])*t, a[1] + (b[1]-a[1])*t];
const direction = (a, b) => Math.atan2(b[0]-a[0], b[1]-a[1]);

function nearest(points, [x,y], heading) {
  let best = null;
  for (let i = 1; i < points.length; i++) {
    const [ax,ay] = points[i-1], dx = points[i][0]-ax, dy = points[i][1]-ay;
    const d2 = dx*dx + dy*dy;
    if (d2 < .0001) continue;
    const t = Math.max(0, Math.min(1, ((x-ax)*dx + (y-ay)*dy)/d2));
    const px = ax+t*dx, py = ay+t*dy;
    const distance = Math.hypot(x-px, y-py);
    if (best && best.distance <= distance) continue;
    const angle = Math.atan2(dx,dy);
    if (heading != null && Math.cos(angle-heading) <= 0) continue;
    best = {i, point:[px,py], heading:angle, distance};
  }
  return best;
}

export function matchLane(scene, point, heading) {
  let best = null;
  for (const lane of scene.lanes) {
    const match = nearest(lane.center, point, heading);
    if (match && match.distance <= lane.half + .35 && (!best || match.distance < best.distance)) {
      best = {...match, lane};
    }
  }
  return best;
}

// Round the 2 m samples of the display map. Planner points are left untouched.
function roundLane(points) {
  const result = [points[0]];
  for (let i = 1; i < points.length; i++) {
    result.push(mix(points[i-1],points[i],.25),mix(points[i-1],points[i],.75));
  }
  return [...result,points.at(-1)];
}

// Follow a unique continuation only. A lane centerline is never a routing decision.
export function guidance(scene, point, heading, local, global) {
  let path, match, label;
  if (local?.length > 1 || global?.length > 1) {
    for (const [plan, name] of [[local,"局部规划"], [global,"全局规划"]]) {
      if (!plan?.length) continue;
      match = nearest(plan, point, heading);
      if (match && match.distance <= 5 &&
          (match.i < plan.length-1 || length(match.point, plan.at(-1)) > .25)) {
        path = plan;
        label = name;
        break;
      }
    }
    if (!path) return null;
  } else {
    match = matchLane(scene, point, heading);
    if (!match || Math.cos(match.heading-heading) < .6) return null;
    let lane = match.lane;
    path = [...lane.center];
    const visited = new Set([lane]);
    while (lane.next.length === 1 && !visited.has(lane.next[0])) {
      lane = lane.next[0];
      visited.add(lane);
      path.push(...lane.center.slice(1));
    }
    label = "车道参考";
  }
  const points = [match.point];
  let remaining = 65;
  for (let i = match.i; i < path.length; i++) {
    const a = points.at(-1), distance = length(a, path[i]);
    if (distance < .01) continue;
    if (distance > remaining) {
      points.push(mix(a,path[i],remaining/distance));
      break;
    }
    points.push(path[i]);
    remaining -= distance;
  }
  if (points.length < 2) return null;
  return {points:label === "车道参考" ? roundLane(points) : points, label};
}

export function ribbon(points, half) {
  const axis = [];
  for (const p of points) if (!axis.length || length(axis.at(-1),p) > .01) axis.push(p);
  const left = [], right = [];
  for (let i = 0; i < axis.length; i++) {
    const angle = direction(axis[Math.max(0,i-1)], axis[Math.min(axis.length-1,i+1)]);
    const [x,y] = axis[i], dx = half*Math.cos(angle), dy = half*Math.sin(angle);
    left.push([x-dx,y+dy]);
    right.push([x+dx,y-dy]);
  }
  return {left,right};
}

function dashes(points) {
  const pieces = [];
  let offset = 0;
  for (let i = 1; i < points.length; i++) {
    const a = points[i-1], b = points[i], size = length(a,b);
    for (let start = -offset; start < size; start += 7) {
      const from = Math.max(0,start), to = Math.min(start+3,size);
      if (to-from > .01) pieces.push([mix(a,b,from/size),mix(a,b,to/size)]);
    }
    offset = (offset+size)%7;
  }
  return pieces;
}

// Ordered inner lanes of the two Nanhu roundabouts (road : section : lane).
// Use their actual left boundaries so the lawn never covers a circulating lane.
function nanhuIslands(lanes) {
  const byId = new Map(lanes.map(lane => [lane.id,lane]));
  const islands = [];
  for (const ids of [[3,69,55,65,5,66,"66:1:-1"],[31,35,29,60,50,63]]) {
    const loop = ids.map(id => byId.get(typeof id === "string" ? id : id+":0:-1"));
    if (loop.some(lane => !lane)) continue;
    const boundary = loop.flatMap(lane => lane.edges[0].slice(0,-1));
    const ring = roundLane([...boundary,boundary[0]]);
    const center = [0,1].map(i => {
      const coords = ring.map(p => p[i]);
      return (Math.min(...coords)+Math.max(...coords))/2;
    });
    for (const lane of loop) lane.island = true;
    const radius = Math.max(...ring.map(p => length(p,center)));
    islands.push({ring,center,radius});
  }
  return islands;
}

function curb(lines, edge, outside) {
  const raised = points => points.map(([x,y]) => [x,y,.17]);
  const front = raised(edge), back = raised(outside);
  lines.push({kind:"lip",points:edge.concat([...front].reverse())});
  lines.push({kind:"curb",points:front.concat([...back].reverse())});
  for (let i = 1; i < edge.length; i += 2) {
    const a = mix(edge[i],edge[i-1],.035), b = mix(outside[i],outside[i-1],.035);
    lines.push({kind:"joint",points:[front[i],back[i],...raised([b,a])]});
  }
}

function contains(ring, [x,y]) {
  let inside = false;
  for (let i = 1; i < ring.length; i++) {
    const [ax,ay] = ring[i-1], [bx,by] = ring[i];
    if ((ay > y) !== (by > y) && x < ax+(y-ay)*(bx-ax)/(by-ay)) inside = !inside;
  }
  return inside;
}

export function buildScene(data, project) {
  const centers = new Map(), lanes = [], lines = [], scenery = [];
  for (const {geometry,properties} of data.features) {
    if (geometry.type === "LineString") centers.set(properties.id,geometry.coordinates.map(project));
  }
  for (const {geometry,properties} of data.features) {
    if (geometry.type !== "Polygon") continue;
    const center = centers.get(properties.id), ring = geometry.coordinates[0].map(project);
    // build_map.py exports one boundary in travel order and the other in reverse.
    if (!center || center.length < 2 || ring.length !== 2*center.length+1) continue;
    const edges = [ring.slice(0,center.length),ring.slice(center.length,-1).reverse()];
    lanes.push({id:properties.id,center,edges,ring,half:length(edges[0][0],edges[1][0])/2});
  }
  const islands = data.map_id === "test_6_15" ? nanhuIslands(lanes) : [];
  for (const {center,ring} of islands) {
    const inset = d => ring.map(p => mix(p,center,d/length(p,center)));
    curb(lines,ring,inset(.32));
    lines.push({kind:"yellow",points:inset(-.23)});
  }

  function neighbor(lane, point) {
    let closest = Infinity, angle;
    for (const other of lanes) {
      if (lane === other) continue;
      const match = nearest(other.center,point);
      if (!match) continue;
      const gap = match.distance - other.half;
      if (gap < closest) {
        closest = gap;
        angle = match.heading;
      }
    }
    return {gap:closest, angle};
  }

  function addEdge(lane, edge, side) {
    if (lane.island && side === 0) return;
    const offset = (i, meters) => mix(edge[i], lane.center[i], meters/lane.half);
    let lastKind, first = 0;
    function finish(end) {
      if (!lastKind) return;
      const points = edge.slice(first,end+1);
      if (lastKind === "dash") {
        for (const segment of dashes(points)) lines.push({kind:"dash",points:segment});
        return;
      }
      const row = d => points.map((_,i) => offset(first+i,d));
      lines.push({kind:lastKind,points:roundLane(row(.21))});
      if (lastKind !== "yellow" && lastKind !== "white") return;
      const outside = roundLane(row(-.3));
      lines.push({kind:"pavement",points:outside.concat(roundLane(row(-1.7)).reverse())});
      curb(lines,roundLane(points),outside);
      for (let i = first+1; i <= end; i += 2) {
        const point = offset(i,-2.55);
        if (islands.some(island => length(island.center,point) < island.radius+1) ||
            scenery.some(s => length(s.point,point) < 7) || neighbor(lane,point).gap < 1.9) continue;
        const seed = Math.abs(Math.sin(point[0]*12 + point[1]*8));
        scenery.push({point, seed, lamp:scenery.length % 5 === 1, arm:offset(i,-.6)});
      }
    }
    for (let i = 1; i < edge.length; i++) {
      // Sample both sides of the boundary. End caps of a continuing lane must not
      // be mistaken for a parallel neighbor. Leave crossing and merging areas open.
      const sample = d => mix(offset(i-1,d),offset(i,d),.5);
      const outside = sample(-.42), inside = sample(.25);
      const other = lanes.find(l => l !== lane && contains(l.ring,outside));
      let kind = side ? "white" : "yellow";
      if (islands.some(island => length(island.center,outside) < island.radius) ||
          lanes.some(l => l !== lane && contains(l.ring,inside))) kind = null;
      else if (other) {
        const parallel = Math.cos(nearest(other.center,outside).heading-direction(edge[i-1],edge[i]));
        kind = parallel < -.88 ? "center" : parallel > .88 && side ? "dash" : null;
      }
      if (kind !== lastKind) {
        finish(i-1);
        first = i-1;
        lastKind = kind;
      }
    }
    finish(edge.length-1);
  }

  for (const lane of lanes) {
    lane.next = lanes.filter(other => other !== lane && length(other.center[0],lane.center.at(-1)) < .35);
    for (const next of lane.next) {
      for (const side of [0,1]) {
        const a = lane.edges[side], b = next.edges[side];
        if (length(a.at(-1),b[0]) < .85) a[a.length-1] = b[0] = mix(a.at(-1),b[0],.5);
      }
    }
  }
  for (const lane of lanes) {
    lane.edges.forEach((edge,side) => addEdge(lane,edge,side));
  }
  return {lanes,lines,islands,scenery};
}
