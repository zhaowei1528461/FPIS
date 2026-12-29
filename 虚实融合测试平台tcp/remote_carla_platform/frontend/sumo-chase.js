import {buildScene, guidance, matchLane, ribbon} from "./sumo-geometry.js?v=20261216-1";
import {drawTraffic, distanceTags} from "./sumo-traffic.js?v=20261216-1";

const paint = {dash:"#fbfdff", white:"#f8fcff", yellow:"#ffcf60", center:"#ffcf60"};
const colors = {...paint,lip:"#677177",curb:"#d9dbd6",joint:"#959f9e"};
const band = ({left,right}) => left.concat([...right].reverse());
const clamp = (v, min, max) => Math.max(min,Math.min(max,v));
const position = actor => [actor.longitude,actor.latitude];

function gradient(ctx, y1, y2, stops) {
  const fill = ctx.createLinearGradient(0, y1, 0, y2);
  for (const [stop,color] of stops) fill.addColorStop(stop,color);
  return fill;
}

function shadow(ctx,x,y,w,h,opacity=1) {
  ctx.save();
  ctx.globalAlpha *= opacity;
  ctx.translate(x,y);
  ctx.scale(w,h);
  const fill = ctx.createRadialGradient(0,0,0,0,0,1);
  fill.addColorStop(0,"#102534a8");
  fill.addColorStop(.54,"#17324660");
  fill.addColorStop(1,"#203a4900");
  ctx.fillStyle = fill;
  ctx.fillRect(-1,-1,2,2);
  ctx.restore();
}

// Keep the mowing stripes and low planting beds fixed to the island as the camera turns.
function lawn(ctx, island, project, camera, path, trace) {
  const {center:[x,y],ring,radius} = island;
  const surface = ring.map(([a,b]) => [a,b,.145]);
  ctx.save();
  ctx.beginPath();
  trace(surface,ctx,true);
  ctx.clip();
  path(surface,"#86b977");
  for (let i = -radius; i < radius; i+=4.6) {
    path([[x+i,y-radius,.15],[x+i+2.3,y-radius,.15],[x+i+2.3,y+radius,.15],
      [x+i,y+radius,.15]],"#b7d97c57");
  }
  const inset = distance => ring.map(([a,b]) => {
    const k = distance/Math.hypot(a-x,b-y);
    return [a+k*(x-a),b+k*(y-b),.15];
  });
  path(surface.concat(inset(.69).reverse()),"#689c61");
  // A low hedge with a visible side face, below the vehicle sightline.
  const bed = (d,h) => inset(d).map(([a,b]) => [a,b,h]);
  path(inset(2.38).concat(inset(3.95).reverse()),"#487548");
  path(inset(2.6).concat(bed(2.6,.59).reverse()),"#447b47");
  path(inset(3.7).concat(bed(3.7,.59).reverse()),"#467d47");
  path(bed(2.6,.59).concat(bed(3.7,.59).reverse()),"#72a64f");
  for (const [i,point] of bed(3.1,.61).entries()) {
    const depth = camera(point)[2];
    if (depth < 3 || depth > 52) continue;
    const p = project(point), q = project([point[0]+.4,point[1],.61]);
    const r = project([point[0],point[1]+.4,.61]);
    const size = Math.hypot(q[0]-p[0],r[0]-p[0]);
    ctx.fillStyle = i%3 ? "#84b654" : "#689e45";
    ctx.beginPath();
    ctx.ellipse(...p,size*1.2,size*.48,0,0,Math.PI*2);
    ctx.fill();
    if (i%3) continue;
    ctx.fillStyle = i%2 ? "#f8df83" : "#f6f1c6";
    for (let k = 0; k < 4; k++) {
      ctx.beginPath();
      ctx.arc(p[0]+Math.sin(i*3+k)*size*.8,p[1]-Math.cos(i+k*4)*size*.27,
        size*.12,0,2*Math.PI);
      ctx.fill();
    }
  }
  ctx.restore();
}

function roadside(ctx, project, object, scale) {
  const {point, seed, lamp, arm} = object;
  const p = project(point);
  if (!p) return;
  const top = project([...point, lamp ? 6 : 3.55 + seed*1.1]);
  if (!top) return;
  ctx.save();
  ctx.lineWidth = Math.max(1,scale*(lamp ? .095 : .16));
  ctx.strokeStyle = lamp ? "#72818a" : "#786f5e";
  ctx.beginPath();
  ctx.moveTo(...p);
  ctx.lineTo(...top);
  if (lamp) {
    const tip = project([...arm,6.32]);
    if (tip) {
      ctx.lineTo(...tip);
      ctx.stroke();
      ctx.strokeStyle = "#475e6b";
      ctx.lineWidth = scale*.16;
      ctx.beginPath();
      ctx.moveTo(...tip);
      ctx.lineTo(tip[0]*.65 + top[0]*.35,tip[1]*.65 + top[1]*.35);
    }
    ctx.stroke();
  } else {
    ctx.stroke();
    const r = scale*(1.08 + seed*.47);
    ctx.translate(...top);
    ctx.scale(r,r*(1+seed*.33));
    const crown = ctx.createRadialGradient(-.5,-.82,.1,0,0,1.47);
    crown.addColorStop(0,seed > .6 ? "#b7d780" : "#a1cc89");
    crown.addColorStop(.52,seed > .6 ? "#87b962" : "#76ac75");
    crown.addColorStop(1,"#437d5e");
    ctx.fillStyle = crown;
    ctx.beginPath();
    ctx.moveTo(.56,.85);
    ctx.bezierCurveTo(.23,1.13,-.31,1.08,-.61,.85);
    ctx.bezierCurveTo(-1.03,.75,-1.16,.08,-.92,-.26);
    ctx.bezierCurveTo(-1.02,-.6,-.73,-.89,-.53,-.92);
    ctx.bezierCurveTo(-.36,-1.33,.51,-1.23,.61,-.85);
    ctx.bezierCurveTo(.95,-.77,1.09,-.42,.94,-.04);
    ctx.bezierCurveTo(1.21,.46,.92,.81,.56,.85);
    ctx.fill();
    ctx.clip();
    for (let i = 0; i < 16; i++) {
      const u = Math.sin(i*7.4+seed), v = Math.cos(i*3.92+seed);
      ctx.fillStyle = i%3 === 0 ? "#497c531c" : "#e3f3ab16";
      ctx.beginPath();
      ctx.arc(u*.78,v*.83,.10+Math.abs(u)*.19,0,Math.PI*2);
      ctx.fill();
    }
  }
  ctx.restore();
}

function drawGuide(ctx, path, guide, height, horizon) {
  const {points} = guide;
  const {left,right} = ribbon(points,1.06);
  const fill = gradient(ctx,horizon,height,[[0,"#0787ff99"],[.28,"#00baffcc"],[.61,"#45dffff0"],[1,"#009aff55"]]);
  path(band(ribbon(points,1.22)),"#0075ee27");
  path(band({left,right}),fill);
  for (const half of [.88,.7,.52,.34]) path(band(ribbon(points,half)),"#c6ffff1f");
  for (const line of [left,right]) {
    path(line,null,"#1277e6",2.7);
    path(line,null,"#b7f4ff",1.1);
  }
  // Place a pair of chevrons on the actual guide, including on curved approaches.
  let distance = 10;
  for (let i = 1; i < points.length; i++) {
    const [x,y] = points[i-1], dx = points[i][0]-x, dy = points[i][1]-y;
    const size = Math.hypot(dx,dy);
    if (distance > size) {
      distance -= size;
      continue;
    }
    const at = (u,v) => [x+((distance+v)*dx+u*dy)/size,y+((distance+v)*dy-u*dx)/size];
    for (const d of [0,-.7]) path([at(-.55,d),at(0,d+.35),at(.55,d)],null,"#f6ffffce",2);
    break;
  }
}

function hud(ctx, width, height, speed, source, guide, heading) {
  const scale = clamp(Math.min(width/840,height/480),.74,1.45);
  ctx.save();
  ctx.scale(scale,scale);
  const w = width/scale;
  ctx.fillStyle = "#082c42";
  ctx.font = 'bold 61px "Segoe UI", sans-serif';
  const value = Number.isFinite(speed) ? String(Math.round(speed*3.6)) : "—";
  ctx.fillText(value,22,68);
  const left = 30 + ctx.measureText(value).width;
  ctx.font = '600 14px "Segoe UI", sans-serif';
  ctx.fillText("km/h",left,65);
  ctx.fillStyle = "#466378";
  ctx.font = '13px "Microsoft YaHei", sans-serif';
  ctx.textAlign = "right";
  ctx.fillText(source,w-25,68);
  ctx.font = 'bold 18px "Segoe UI", sans-serif';
  ctx.fillStyle = "#0c344b";
  ctx.fillText("南湖  SUMO",w-24,45);
  if (w > 430) {
    ctx.translate(w/2,43);
    ctx.font = '600 16px "Microsoft YaHei", sans-serif';
    ctx.textAlign = "left";
    ctx.fillText(guide?.label ?? "主车跟拍",-13,6);
    ctx.translate(-39,0);
    ctx.fillStyle = "#146ecc";
    ctx.beginPath();
    ctx.arc(0,0,13,0,Math.PI*2);
    ctx.fill();
    ctx.strokeStyle = "#f9fcff";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(0,0,8.5,0,Math.PI*2);
    ctx.moveTo(-8,-2);
    ctx.lineTo(0,1);
    ctx.lineTo(8,-2);
    ctx.moveTo(0,1);
    ctx.lineTo(0,8);
    ctx.stroke();
    if (guide && w > 520) {
      const [x,y] = guide.points[0];
      const ahead = guide.points.find(p => Math.hypot(p[0]-x,p[1]-y) >= 12) ?? guide.points.at(-1);
      const delta = Math.atan2(ahead[0]-x,ahead[1]-y)-heading;
      ctx.translate(-39,0);
      ctx.rotate(Math.abs(Math.sin(delta)) < .12 ? 0 : Math.sign(Math.sin(delta))*.79);
      ctx.fillStyle = "#00ae8f";
      ctx.fill(new Path2D("M0 -13 L11 -1 H4 V12 H-4 V-1 H-11Z"));
    }
  }
  ctx.restore();
}

export function createSumoChase({context:ctx, project, camera, path, trace, local, visibleFromChase, requestDraw}) {
  const car = new Image();
  car.onload = requestDraw;
  car.src = new URL("./sumo-ego.svg?v=20261216-1",import.meta.url).href;
  let scene;

  function prepare(data) {
    scene = buildScene(data,local);
    const groups = new Map();
    for (const {kind,points} of scene.lines) {
      if (!groups.has(kind)) groups.set(kind,[]);
      const strip = kind in paint ? band(ribbon(points,.07)) : points;
      const xs = strip.map(p => p[0]), ys = strip.map(p => p[1]);
      const point = [(Math.min(...xs)+Math.max(...xs))/2,(Math.min(...ys)+Math.max(...ys))/2];
      const radius = Math.hypot(Math.max(...xs)-point[0],Math.max(...ys)-point[1]);
      groups.get(kind).push({strip,point,radius});
    }
    scene.groups = groups;
    // The other views use the map's affine world transform. Cache their geometry once.
    scene.overhead = new Map();
    for (const kind of ["pavement","curb",...Object.keys(paint)]) {
      const shape = new Path2D();
      for (const {strip} of groups.get(kind) ?? []) {
        shape.moveTo(...strip[0]);
        for (const [x,y] of strip.slice(1)) shape.lineTo(x,y);
        shape.closePath();
      }
      scene.overhead.set(kind,shape);
    }
  }

  function overhead() {
    if (!scene) return;
    for (const {ring,center:[x,y],radius} of scene.islands) {
      ctx.beginPath();
      ctx.moveTo(...ring[0]);
      for (const point of ring.slice(1)) ctx.lineTo(...point);
      ctx.fillStyle = "#98c47c";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(x,y,radius-3.5,0,Math.PI*2);
      ctx.lineWidth = 1.3;
      ctx.strokeStyle = "#5b9354";
      ctx.stroke();
    }
    for (const [kind,shape] of scene.overhead) {
      ctx.fillStyle = colors[kind] ?? "#bdcbc5";
      ctx.fill(shape);
    }
    ctx.fillStyle = "#7aa773";
    ctx.beginPath();
    for (const {point:[x,y], lamp} of scene.scenery) {
      if (lamp) continue;
      ctx.moveTo(x+1.35,y);
      ctx.arc(x,y,1.35,0,Math.PI*2);
    }
    ctx.fill();
  }

  function preview(start) {
    if (!scene || !Number.isFinite(start?.longitude) || !Number.isFinite(start.latitude)) return null;
    const match = matchLane(scene,local(position(start)));
    return match && {...start,heading:match.heading*180/Math.PI,preview:true};
  }

  function draw({width,height,roads,followCamera:cam,view,ego,vehicles,localPlan,globalPlan}) {
    const horizon = height/2 - cam.pixels*Math.tan(cam.pitch);
    const [east,north] = cam.target;
    const eye = [east-cam.sin*cam.distance,north-cam.cos*cam.distance];
    const guide = guidance(scene,cam.target,cam.heading,localPlan,globalPlan);
    ctx.save();
    ctx.fillStyle = gradient(ctx,0,horizon,[[0,"#e4f2fd"],[1,"#d4e9f7"]]);
    ctx.fillRect(0,0,width,horizon+1);
    ctx.fillStyle = gradient(ctx,horizon,height,[[0,"#acc7a9"],[1,"#82b371"]]);
    ctx.fillRect(0,horizon,width,height-horizon);
    function layer(kind,fill) {
      const shape = new Path2D();
      for (const {strip,point,radius} of scene.groups.get(kind) ?? []) {
        const [right,,depth] = camera(point);
        if (depth+radius < .5 || depth-radius > 115 ||
            Math.abs(right)-radius > width*.5*(depth+radius)/cam.pixels) continue;
        trace(strip,shape,true);
      }
      ctx.fillStyle = fill;
      ctx.fill(shape);
    }
    layer("pavement","#bcc5c3");
    layer("rim","#779975");
    layer("seam","#97a8a6");
    for (const island of scene.islands) {
      const [right,,depth] = camera(island.center);
      if (depth+island.radius > 0 && Math.abs(right)-island.radius < width*.5*(depth+island.radius)/cam.pixels) {
        lawn(ctx,island,project,camera,path,trace);
      }
    }
    const asphalt = new Path2D();
    for (const road of roads) if (visibleFromChase(road.corners)) trace(road.points,asphalt,true);
    ctx.fillStyle = gradient(ctx,horizon,height,[[0,"#778896"],[.45,"#8495a3"],[1,"#92a4b2"]]);
    ctx.strokeStyle = ctx.fillStyle;
    ctx.lineWidth = 3;
    ctx.stroke(asphalt);
    ctx.fill(asphalt);
    for (const [kind,color] of Object.entries(colors)) layer(kind,color);
    for (const line of view.backgroundPaths) path(line,null,"#fcac5d",2);
    for (const line of view.egoPaths) path(line,null,"#d0faff",1.8);
    if (guide) drawGuide(ctx,path,guide,height,horizon);

    const objects = [];
    const enqueue = object => {
      const [right,,depth] = camera(object.point);
      if (depth < 2 || depth > 110 || Math.abs(right) > width*.5*depth/cam.pixels+4) return;
      const p = project(object.point);
      const scale = cam.pixels/depth;
      if (!object.actor && p[1] > height*1.32) return;
      objects.push({...object,depth,scale});
      if (object.actor) shadow(ctx,p[0],p[1],scale*1.95,scale*.74);
      else shadow(ctx,p[0]+scale*.32,p[1],scale*(object.lamp ? .55 : 2.25),scale*.4,.28);
    };
    for (const tree of scene.scenery) enqueue(tree);
    for (const actor of vehicles) {
      if (actor.channel === "ego") continue;
      const point = local(position(actor));
      enqueue({point,actor,distance:Math.hypot(point[0]-east,point[1]-north)});
    }
    objects.sort((a,b) => b.depth - a.depth);
    for (const object of objects) {
      if (object.actor) drawTraffic(ctx,project,path,object,eye);
      else roadside(ctx,project,object,object.scale);
    }
    // Keep dashboard text legible where tall lamps and trees cross the sky.
    const bar = 78 * clamp(Math.min(width/840,height/480),.74,1.45);
    ctx.fillStyle = gradient(ctx,0,bar,[[0,"#edf6fc"],[1,"#dfedf8"]]);
    ctx.fillRect(0,0,width,bar);
    const axle = d => [east+cam.sin*d,north+cam.cos*d];
    const bottom = project(axle(-2.32))[1], top = project([...axle(1.64),1.68])[1];
    const w = 2.21*cam.pixels/camera([...axle(-2.1),.78])[2];
    shadow(ctx,width/2,bottom-w*.2,w*.91,w*.51,.85);
    shadow(ctx,width/2,bottom-w*.12,w*.6,w*.21);
    if (car.naturalWidth) ctx.drawImage(car,(width-w)/2,top,w,bottom-top);
    else drawTraffic(ctx,project,path,{point:cam.target,actor:ego,depth:cam.distance},eye);
    distanceTags(ctx,objects.filter(o => o.actor && o.depth > cam.distance).sort((a,b) => a.distance-b.distance),
      project,width,height);
    hud(ctx,width,height,ego.speed,ego.preview ? "起点预览" : view.source,guide,cam.heading);
    ctx.restore();
    return guide?.label ?? "";
  }
  return {prepare,preview,draw,overhead};
}
