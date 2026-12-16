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

// Follow a unique continuation only. A lane centerline is never a routing decision.
export function guidance(scene, point, heading, local, global) {
  let path, match, label;
  if (local?.length > 1 || global?.length > 1) {
    for (const [plan, name] of [[local,"局部规划"], [global,"全局规划"]]) {
      if (!plan?.length) continue;
      match = nearest(plan, point, heading);
      if (match && match.distance <= 5 && length(match.point, plan.at(-1)) > .25) {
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
  return points.length > 1 ? {points, label} : null;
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
    for (let start = 0; start < size;) {
      const end = Math.min(size, start + (offset < 3 ? 3 : 7) - offset);
      if (offset < 3) pieces.push([mix(a,b,start/size),mix(a,b,end/size)]);
      offset = (offset + end - start + 1e-8) % 7;
      start = end;
    }
  }
  return pieces;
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
    lanes.push({center,edges,half:length(edges[0][0],edges[1][0])/2});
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
      lines.push({kind:lastKind,points:row(.18)});
      if (lastKind !== "yellow" && lastKind !== "white") return;
      lines.push({kind:"pavement",points:points.concat(row(-1.7).reverse())});
      lines.push({kind:"curb",points:row(-.13)});
      for (let i = first+1; i <= end; i += 2) {
        const point = offset(i,-2.55);
        if (scenery.some(s => length(s.point,point) < 7) || neighbor(lane,point).gap < 1.9) continue;
        const seed = Math.abs(Math.sin(point[0]*12 + point[1]*8));
        scenery.push({point, seed, lamp:scenery.length % 4 === 1, arm:offset(i,-.6)});
      }
    }
    for (let i = 1; i < edge.length; i++) {
      const {gap, angle} = neighbor(lane,mix(edge[i-1],edge[i],.5));
      const alignment = Math.cos(angle-direction(edge[i-1],edge[i]));
      // Skip crossing/merging surfaces and emit a shared divider only once.
      let kind = null;
      if (gap > .65) kind = side ? "white" : "yellow";
      else if (gap >= -.24 && alignment > .88 && side) kind = "dash";
      else if (gap >= -.24 && alignment < -.88) kind = "center";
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
    lane.edges.forEach((edge,side) => addEdge(lane,edge,side));
  }
  return {lanes,lines,scenery};
}
