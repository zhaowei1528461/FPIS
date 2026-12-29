import {MotionBuffer} from "./tracking.js?v=20261209-4";
import {createSumoChase} from "./sumo-chase.js?v=20261216-1";

const origin = [114.33163, 30.51374];
const boundsDefault = [[114.32995, 30.51256], [114.33321, 30.51494]];
const northScale = 111320;
const eastScale = northScale * Math.cos(origin[1] * Math.PI / 180);
const radians = degrees => degrees * Math.PI / 180;
const palette = {
  ego: {top:"#39c5ea", side:"#087da2", cabin:"#193b52", trail:"#64d7f1"},
  npc: {top:"#ffae66", side:"#a75b25", cabin:"#503a31", trail:"#f3a259"},
  start:"#67cead", destination:"#ed8d9a",
};

const local = ([lon, lat]) => [(lon - origin[0]) * eastScale, (lat - origin[1]) * northScale];
const geographic = ([x, y]) => [origin[0] + x / eastScale, origin[1] + y / northScale];
const rectangle = (x0, y0, x1, y1) => [[x0,y0],[x1,y0],[x1,y1],[x0,y1]];
const bodyShape = [[-.37,-.5],[.37,-.5],[.50,-.35],[.50,.34],[.36,.5],
  [-.36,.5],[-.50,.34],[-.50,-.35]];
const cabinShape = [[-.34,-.25],[.34,-.25],[.36,.08],[.28,.27],[-.28,.27],[-.36,.08]];
const position = actor => [actor.longitude, actor.latitude];
const nearPlane = .5;
const chase = {distance:9, height:4.5, pitch:radians(16)};
const sumoChase = {distance:11.8, height:5.65};

function footprint(points) {
  const axes = [0, 1].map(axis => points.map(point => point[axis]));
  return rectangle(Math.min(...axes[0]), Math.min(...axes[1]),
    Math.max(...axes[0]), Math.max(...axes[1]));
}

function clipPoint(from, to) {
  const amount = (nearPlane - from[2]) / (to[2] - from[2]);
  return [from[0] + amount * (to[0] - from[0]),
    from[1] + amount * (to[1] - from[1]), nearPlane];
}

function vehicleFaces(actor, faces, shadows) {
  const [x, y] = local(position(actor));
  const angle = radians(actor.heading ?? 0);
  const east = Math.sin(angle), north = Math.cos(angle);
  const length = actor.length > 0 ? actor.length : 4.45;
  const width = actor.width > 0 ? actor.width : 1.84;
  const colors = palette[actor.channel];
  const model = (shape, height) => shape.map(([u,v]) => [
    x + u * width * north + v * length * east,
    y - u * width * east + v * length * north, height,
  ]);

  function prism(shape, bottom, top, paint, side) {
    const lower = model(shape, bottom);
    const upper = model(shape, top);
    for (let i = 0; i < lower.length; i++) {
      const j = (i + 1) % lower.length;
      faces.push({points:[lower[i], lower[j], upper[j], upper[i]], fill:side, shade:i % 2 ? .17 : 0});
    }
    faces.push({points:upper, fill:paint});
  }

  shadows.push(model(rectangle(-.55,-.53,.55,.53), 0));
  for (const side of [-1, 1]) {
    for (const end of [-.32, .32]) {
      const minX = side < 0 ? -.55 : .42;
      prism(rectangle(minX, end - .085, minX + .13, end + .085),
        .04, .54, "#27333a", "#1b2229");
    }
  }
  prism(bodyShape, .26, .86, colors.top, colors.side);
  prism(cabinShape, .86, 1.33, colors.cabin, "#32434d");
  faces.push({points:model(rectangle(-.27,-.16,.27,.13),1.34), fill:colors.top});
  for (const side of [-.35, .22]) {
    faces.push({points:model(rectangle(side,.40,side+.13,.45),.87), fill:"#f4fcff"});
    faces.push({points:model(rectangle(side,-.45,side+.13,-.41),.87), fill:"#b43d57"});
  }
}

export function makeMap(wrapper, choose, inspect) {
  const canvas = wrapper.querySelector("canvas");
  const context = canvas.getContext("2d");
  const followNotice = wrapper.querySelector("#map-follow-notice");
  const guideLabel = document.getElementById("sumo-guide-label");
  let sumo, mapData;
  const motion = new MotionBuffer();
  let view = {};
  let bounds = boundsDefault;
  let roads = [], laneLines = [], roadSurface = new Path2D();
  let width = 0, height = 0;
  let target = [0, 0], scale = 1, zoom = 1, bearing = 0, pitch = 0;
  let mode = "overview", moved = false, drag = null, scheduled = false;
  let followZoom = 1, followCamera = null;
  const following = () => mode === "chase" || mode === "bird";

  function overviewCamera([east, north, z = 0]) {
    const x = east - target[0], y = north - target[1];
    const u = x * Math.cos(bearing) - y * Math.sin(bearing);
    const v = x * Math.sin(bearing) + y * Math.cos(bearing);
    return [u, -v * Math.cos(pitch) - z * Math.sin(pitch),
      v * Math.sin(pitch) - z * Math.cos(pitch)];
  }

  function camera(point) {
    if (!followCamera) return overviewCamera(point);
    const [east, north, z = 0] = point;
    const [x, y] = followCamera.target;
    const right = (east - x) * followCamera.cos - (north - y) * followCamera.sin;
    const forward = (east - x) * followCamera.sin + (north - y) * followCamera.cos;
    if (mode === "bird") return [right, -forward, -z];
    const {distance:offset,height:eye,pitch:chasePitch} = followCamera;
    const distance = forward + offset;
    const rise = z - eye;
    return [right, -distance * Math.sin(chasePitch) - rise * Math.cos(chasePitch),
      distance * Math.cos(chasePitch) - rise * Math.sin(chasePitch)];
  }

  const perspective = () => followCamera && mode === "chase";

  function screen([right, down, depth]) {
    const pixels = perspective() ? followCamera.pixels / depth :
      (followCamera?.pixels ?? scale * zoom);
    return [width / 2 + right * pixels, height / 2 + down * pixels];
  }

  function project(point) {
    const coordinate = camera(point);
    return perspective() && coordinate[2] < nearPlane ? null : screen(coordinate);
  }

  function ground(x, y) {
    if (followCamera) {
      let right = (x - width / 2) / followCamera.pixels;
      let forward = (height / 2 - y) / followCamera.pixels;
      if (perspective()) {
        const {distance:chaseDistance,height:chaseHeight,pitch:chasePitch} = followCamera;
        const rayHeight = -Math.sin(chasePitch) + forward * Math.cos(chasePitch);
        if (rayHeight >= 0) return null;
        const distance = -chaseHeight / rayHeight;
        right *= distance;
        forward = distance * (Math.cos(chasePitch) + forward * Math.sin(chasePitch)) - chaseDistance;
      }
      return [followCamera.target[0] + right * followCamera.cos + forward * followCamera.sin,
        followCamera.target[1] - right * followCamera.sin + forward * followCamera.cos];
    }
    const u = (x - width / 2) / (scale * zoom);
    const v = -(y - height / 2) / (scale * zoom * Math.cos(pitch));
    return [target[0] + u * Math.cos(bearing) + v * Math.sin(bearing),
      target[1] - u * Math.sin(bearing) + v * Math.cos(bearing)];
  }

  function trace(points, drawing, closed) {
    if (points.length === 0) return;
    if (perspective()) {
      // Clip before dividing by depth so roads behind the camera cannot flip onto the screen.
      const coordinates = points.map(camera);
      let previous = closed ? coordinates.at(-1) : null;
      let started = false;
      for (const current of coordinates) {
        const visible = current[2] >= nearPlane;
        const priorVisible = previous && previous[2] >= nearPlane;
        if (previous && visible !== Boolean(priorVisible)) {
          const clipped = screen(clipPoint(previous, current));
          if (!started || (!closed && !priorVisible)) drawing.moveTo(...clipped);
          else drawing.lineTo(...clipped);
          started = true;
        }
        if (visible) {
          if (started) drawing.lineTo(...screen(current));
          else drawing.moveTo(...screen(current));
          started = true;
        }
        previous = current;
      }
    } else {
      drawing.moveTo(...project(points[0]));
      for (let i = 1; i < points.length; i++) drawing.lineTo(...project(points[i]));
    }
    if (closed) drawing.closePath();
  }

  function path(points, fill, stroke, weight = 1) {
    context.beginPath();
    trace(points, context, Boolean(fill));
    if (fill) {
      context.fillStyle = fill;
      context.fill();
    }
    if (stroke) {
      context.strokeStyle = stroke;
      context.lineWidth = weight;
      context.stroke();
    }
  }

  function visibleFromChase(corners) {
    const cameraCorners = corners.map(camera);
    if (cameraCorners.every(point => point[2] < nearPlane)) return false;
    if (cameraCorners.some(point => point[2] < nearPlane)) return true;
    const screenCorners = cameraCorners.map(screen);
    return !(screenCorners.every(point => point[0] < -4)
      || screenCorners.every(point => point[0] > width + 4)
      || screenCorners.every(point => point[1] < -4)
      || screenCorners.every(point => point[1] > height + 4));
  }

  function drawRoads() {
    const metersToPixels = followCamera?.groundScale ?? scale * zoom;
    if (!roads.length) {
      for (const line of laneLines) path(line, null, "#46575f", Math.max(3, 3.4 * metersToPixels));
      return;
    }
    const chase = perspective();
    let shape = roadSurface;
    context.save();
    if (chase) {
      shape = new Path2D();
      for (const road of roads) {
        if (visibleFromChase(road.corners)) trace(road.points, shape, true);
      }
    } else {
      // A single affine transform reuses the same road geometry while panning or following the ego.
      context.translate(width / 2, height / 2);
      context.scale(metersToPixels, -metersToPixels * (followCamera ? 1 : Math.cos(pitch)));
      context.rotate(followCamera?.heading ?? bearing);
      const [east, north] = followCamera?.target ?? target;
      context.translate(-east, -north);
    }
    const strokeScale = chase ? 1 : 1 / metersToPixels;
    context.strokeStyle = "#c8d4d4";
    context.lineWidth = 4 * strokeScale;
    context.stroke(shape);
    context.fillStyle = sumo ? "#687b89" : "#46575f";
    context.fill(shape);
    context.strokeStyle = "#788a90";
    context.lineWidth = .7 * strokeScale;
    context.stroke(shape);
    if (!chase) sumo?.overhead();
    context.restore();
  }

  function fit() {
    const corners = rectangle(bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1]).map(local);
    target = local(bounds[0].map((value, axis) => (value + bounds[1][axis]) / 2));
    const clamped = corners.map(overviewCamera);
    const span = axis => Math.max(...clamped.map(p => p[axis])) - Math.min(...clamped.map(p => p[axis]));
    scale = Math.min((width - 72) / span(0), (height - 86) / span(1));
    zoom = 1;
    requestDraw();
  }

  function label(text, x, y, color) {
    context.font = '600 11px "Segoe UI", sans-serif';
    context.strokeStyle = "#eaf2ed";
    context.lineWidth = 2.5;
    context.strokeText(text, x, y);
    context.fillStyle = color;
    context.fillText(text, x, y);
  }

  function marker(point, color, title) {
    if (!point || !Number.isFinite(point.latitude) || !Number.isFinite(point.longitude)) return;
    const projected = project(local(position(point)));
    if (!projected) return;
    const [x,y] = projected;
    context.beginPath();
    context.arc(x, y, 5.5, 0, Math.PI * 2);
    context.fillStyle = color;
    context.fill();
    context.strokeStyle = "#fff";
    context.lineWidth = 2;
    context.stroke();
    label(title, x + 10, y + 4, "#263b45");
  }

  function drawTerrain() {
    let groundCorners;
    if (perspective()) {
      const [x,y] = followCamera.target;
      groundCorners = rectangle(x - 350, y - 350, x + 350, y + 350);
      const horizon = height / 2 - Math.tan(followCamera.pitch) * followCamera.pixels;
      if (horizon > 0) {
        const sky = context.createLinearGradient(0, 0, 0, horizon);
        sky.addColorStop(0, "#b7cfdf");
        sky.addColorStop(1, "#e9f1f2");
        context.fillStyle = sky;
        context.fillRect(0, 0, width, horizon);
      }
    } else {
      groundCorners = [[0,0],[width,0],[width,height],[0,height]].map(([x,y]) => ground(x,y));
    }
    const minX = Math.min(...groundCorners.map(p => p[0]));
    const maxX = Math.max(...groundCorners.map(p => p[0]));
    const minY = Math.min(...groundCorners.map(p => p[1]));
    const maxY = Math.max(...groundCorners.map(p => p[1]));
    const step = Math.max(20, Math.ceil(40 / (followCamera?.groundScale ?? scale * zoom) / 20) * 20);
    for (let x = Math.floor(minX / step) * step; x < maxX; x += step) {
      path([[x,minY],[x,maxY]], null, "#cedbd5", 1);
    }
    for (let y = Math.floor(minY / step) * step; y < maxY; y += step) {
      path([[minX,y],[maxX,y]], null, "#cedbd5", 1);
    }
    drawRoads();
  }

  function drawVehicles(vehicles) {
    const faces = [], shadows = [];
    for (const actor of vehicles) vehicleFaces(actor, faces, shadows);
    const ego = vehicles.find(actor => actor.channel === "ego");
    if (ego && !followCamera) {
      const [x,y] = project(local(position(ego)));
      context.beginPath();
      context.arc(x, y, 9, 0, Math.PI * 2);
      context.fillStyle = "#dff8fc";
      context.fill();
      context.lineWidth = 2;
      context.strokeStyle = "#1d9bbf";
      context.stroke();
    }
    for (const shadow of shadows) path(shadow, "#19252c55");
    for (const face of faces) {
      face.depth = face.points.reduce((sum, point) => sum + camera(point)[2], 0) / face.points.length;
    }
    faces.sort((a,b) => b.depth - a.depth);
    for (const face of faces) {
      path(face.points, face.fill);
      if (face.shade) path(face.points, "#0c1e2930");
    }
    if (ego) {
      const projected = project([...local(position(ego)), 1.5]);
      if (projected) label("主车", projected[0] + 11, projected[1] - 4, "#075266");
    }
  }

  function drawLegend() {
    if (!perspective()) {
      const pixelsPerMeter = followCamera?.pixels ?? scale * zoom;
      const meters = pixelsPerMeter < 1 ? 50 : pixelsPerMeter < 3 ? 20 : pixelsPerMeter < 12 ? 10 : 5;
      const distance = meters * pixelsPerMeter;
      context.strokeStyle = "#435863";
      context.lineWidth = 2;
      context.beginPath();
      context.moveTo(15, height - 19);
      context.lineTo(15 + distance, height - 19);
      context.stroke();
      label(meters + " m", 15, height - 26, "#435863");
    }
    context.save();
    context.translate(width - 32, 32);
    const angle = followCamera?.heading ?? bearing;
    const northCompression = perspective() ? Math.sin(followCamera.pitch) : followCamera ? 1 : Math.cos(pitch);
    context.rotate(-Math.atan2(Math.sin(angle), Math.cos(angle) * northCompression));
    context.fillStyle = "#385362";
    context.beginPath();
    context.moveTo(0,-12);
    context.lineTo(5,4);
    context.lineTo(0,0);
    context.lineTo(-5,4);
    context.closePath();
    context.fill();
    context.restore();
    label("N", width - 36, 53, "#435863");
  }

  function paint(now) {
    scheduled = false;
    if (!(width > 72 && height > 86 && scale > 0)) return;
    const vehicles = motion.read(now);
    const useSumo = mode === "chase" && sumo && mapData;
    let ego = following() && vehicles.find(actor => actor.channel === "ego");
    if (useSumo && !ego && view.preview) ego = sumo.preview(view.start);
    if (ego) {
      const heading = radians(ego.heading ?? 0);
      let pixels = followZoom * Math.min(width,height) * (mode === "chase" ? .84 : 1 / 52);
      let pose = chase;
      if (useSumo) {
        // Hold the horizon above the road and the rear bumper at 89% of the viewport,
        // including portrait fullscreen. Raise the eye when the available width is small.
        pixels = Math.max(.8*height, followZoom*Math.min(1.44*height,Math.max(1.12*width,.98*height)));
        const rear = sumoChase.distance-2.32;
        const angle = Math.atan2(.39*height,pixels);
        const slope = Math.max(Math.atan2(.26*height,pixels),Math.min(Math.atan2(.34*height,pixels),
          Math.atan2(sumoChase.height,rear) - angle));
        pose = {...sumoChase, pitch:slope, height:Math.tan(slope+angle)*rear};
      }
      followCamera = {...pose,target:local(position(ego)), heading, cos:Math.cos(heading), sin:Math.sin(heading),
        pixels, groundScale:mode === "chase" ? pixels / pose.distance : pixels};
    } else {
      followCamera = null;
    }
    followNotice.hidden = !following() || Boolean(ego);
    if (!followNotice.hidden) {
      const note = useSumo && view.preview ? "起点未匹配车道，请在全局地图选点" : "等待主车定位，收到后自动跟随";
      if (followNotice.textContent !== note) followNotice.textContent = note;
    }
    wrapper.parentElement.classList.toggle("sumo-chase",Boolean(useSumo && ego));
    if (useSumo && ego) {
      context.lineCap = "round";
      context.lineJoin = "round";
      const label = sumo.draw({width,height,roads,followCamera,view,ego,vehicles,
        localPlan:projectedLocalPlan,globalPlan:projectedPlan});
      if (guideLabel.textContent !== label) guideLabel.textContent = label ?? "";
      guideLabel.hidden = !label;
      if (motion.moving(now)) requestDraw();
      return;
    }
    context.fillStyle = "#e1e9e4";
    context.fillRect(0, 0, width, height);
    context.lineCap = "round";
    context.lineJoin = "round";
    drawTerrain();
    for (const line of view.backgroundPaths ?? []) path(line, null, palette.npc.trail, 1.45);
    if (projectedPlan) {
      path(projectedPlan, null, "#f8f0ff", 6);
      path(projectedPlan, null, "#813eca", 3.5);
    }
    if (projectedLocalPlan?.length > 1) {
      path(projectedLocalPlan, null, "#e8fff4", 6.5);
      path(projectedLocalPlan, null, "#079969", 3.5);
    }
    for (const line of view.egoPaths ?? []) path(line, null, palette.ego.trail, 2.5);
    marker(view.start, palette.start, "起点");
    marker(view.destination, palette.destination, "终点");
    drawVehicles(vehicles);
    drawLegend();
    if (motion.moving(now)) requestDraw();
  }

  function requestDraw() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(paint);
  }

  function resize() {
    const size = wrapper.getBoundingClientRect();
    if (size.width === width && size.height === height) return;
    width = size.width;
    height = size.height;
    const density = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * density);
    canvas.height = Math.round(height * density);
    context.setTransform(density, 0, 0, density, 0, 0);
    if (!moved) fit();
    requestDraw();
  }

  canvas.addEventListener("pointerdown", event => {
    drag = {x:event.offsetX, y:event.offsetY, target:[...target], bearing,pitch,
      rotating:mode === "overview" && (event.button === 2 || event.shiftKey), distance:0};
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", event => {
    if (!drag) return;
    const dx = event.offsetX - drag.x, dy = event.offsetY - drag.y;
    drag.distance = Math.max(drag.distance, Math.hypot(dx,dy));
    if (drag.distance < 4 || following()) return;
    moved = true;
    if (drag.rotating) {
      bearing = drag.bearing + dx / 140;
      pitch = Math.max(radians(20), Math.min(radians(68), drag.pitch + dy / 240));
    } else {
      target = [...drag.target];
      target = ground(width / 2 - dx, height / 2 - dy);
    }
    requestDraw();
  });
  canvas.addEventListener("pointerup", event => {
    if (drag && drag.distance < 4 && event.button === 0) {
      const [x,y] = [event.offsetX,event.offsetY];
      const selected = motion.read(performance.now()).find(actor => {
        const projected = project([...local(position(actor)), .7]);
        if (!projected) return false;
        const radius = perspective() && sumo ? Math.max(14,followCamera.pixels /
          Math.max(1,camera(local(position(actor)))[2])) : 14;
        return Math.hypot(x - projected[0], y - projected[1]) < radius;
      });
      const picking = wrapper.classList.contains("picking");
      inspect(selected && !picking ?
        [selected.sumo_id ?? selected.id, selected.route_id, selected.speed.toFixed(2) + " m/s",
          selected.heading.toFixed(1) + "°"].filter(value => value != null).join(" · ") : "");
      if (picking) {
        const coordinates = ground(x,y);
        if (coordinates) {
          const [longitude, latitude] = geographic(coordinates);
          choose(latitude, longitude);
        }
      }
    }
    drag = null;
  });
  canvas.addEventListener("pointercancel", () => { drag = null; });
  canvas.addEventListener("contextmenu", event => event.preventDefault());
  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    const factor = event.deltaY < 0 ? 1.12 : 1 / 1.12;
    if (following()) {
      api.zoom(factor);
      return;
    }
    const anchor = ground(event.offsetX, event.offsetY);
    api.zoom(factor);
    const [east, north] = ground(event.offsetX, event.offsetY);
    target = [target[0] + anchor[0] - east, target[1] + anchor[1] - north];
  }, {passive:false});

  let planSource, projectedPlan, localPlanSource, projectedLocalPlan;
  const api = {
    fit() { moved = false; fit(); },
    zoom(factor) {
      if (following()) {
        const limit = mode === "chase" ? 1.3 : 3;
        followZoom = Math.max(.65, Math.min(limit, followZoom * factor));
      } else {
        zoom = Math.max(.55, Math.min(10, zoom * factor));
        moved = true;
      }
      requestDraw();
    },
    setMode(next) {
      if (mode === next) return;
      mode = next;
      followCamera = null;
      drag = null;
      inspect("");
      wrapper.classList.toggle("following", following());
      if (following()) {
        followZoom = 1;
        requestDraw();
      } else {
        bearing = mode === "overview" ? radians(-19) : 0;
        pitch = mode === "overview" ? radians(42) : 0;
        api.fit();
      }
    },
    render(data) {
      if (data.localSumo && !sumo) {
        sumo = createSumoChase({context, project, camera, path, trace, local, visibleFromChase, requestDraw});
        if (mapData) sumo.prepare(mapData);
      }
      if (data.globalPlan !== planSource) {
        planSource = data.globalPlan;
        projectedPlan = planSource?.map(local);
      }
      if (data.localPlan !== localPlanSource) {
        localPlanSource = data.localPlan;
        projectedLocalPlan = localPlanSource?.map(point => local(position(point)));
      }
      view = {
        ...data,
        egoPaths: data.egoPaths.map(line => line.map(local)),
        backgroundPaths:data.backgroundPaths.map(line => line.map(local)),
      };
      motion.push(data.actors, performance.now());
      requestDraw();
    },
  };
  bearing = radians(-19);
  pitch = radians(42);
  resize();
  new ResizeObserver(resize).observe(wrapper);
  fetch("/assets/map.geojson").then(response => {
    if (!response.ok) throw new Error("OpenDRIVE road display missing");
    return response.json();
  }).then(data => {
    roads = data.features.filter(f => f.geometry.type === "Polygon").map(f => {
      const points = f.geometry.coordinates[0].map(local);
      roadSurface.moveTo(...points[0]);
      for (const point of points.slice(1)) roadSurface.lineTo(...point);
      roadSurface.closePath();
      return {points, corners:footprint(points)};
    });
    laneLines = data.features.filter(f => f.geometry.type === "LineString").map(f => f.geometry.coordinates.map(local));
    mapData = data;
    sumo?.prepare(data);
    if (data.bbox) bounds = [data.bbox.slice(0,2), data.bbox.slice(2)];
    if (!moved) fit();
    requestDraw();
  }).catch(() => { wrapper.dataset.mapError = "路网加载失败"; });
  return api;
}
