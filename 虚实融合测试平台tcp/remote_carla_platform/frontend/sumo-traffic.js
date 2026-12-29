// Perspective models for SUMO traffic. The body axes follow each reported heading.
export function drawTraffic(ctx, project, path, {point:[x,y],actor,distance}, eye) {
  const angle = actor.heading*Math.PI/180, sin = Math.sin(angle), cos = Math.cos(angle);
  const width = actor.width || 1.85, length = actor.length || 4.6;
  const h = length > 6 ? 2.55 : 1.55;
  const at = (u,v,z) => [x + width*u*cos + length*v*sin, y - width*u*sin + length*v*cos, z*h];
  const dx = eye[0] - x, dy = eye[1] - y;
  const across = (dx*cos - dy*sin)/width, along = (dx*sin + dy*cos)/length;
  const dark = Number(actor.id) % 3 === 1;
  const side = dark ? "#657d91" : "#bdcdd6", roof = dark ? "#acc2d2" : "#f6fafc";
  const base = dark ? "#465d71" : "#8d9eac";
  const face = (points,fill) => path(points.map(p => at(...p)),fill);
  const end = along < 0 ? -1 : 1;
  const s = across < 0 ? -1 : 1;

  if (distance < 42) {
    for (const k of [-1,1]) for (const v of [-1,1]) {
      path([[k*.42,v*.55,0],[k*.6,v*.55,0],[k*.6,v*.43,0]].map(p => at(...p)),
        null, distance < 18 ? "#278bee" : "#ecf6ff",1.8);
    }
  }
  face([[-.53,-.51,0],[.53,-.51,0],[.53,.51,0],[-.53,.51,0]],"#1c34465c");
  face([[-.45,-.47,0],[.45,-.47,0],[.45,.47,0],[-.45,.47,0]],"#1a283589");

  function wheel(u,v,radius,color) {
    const outline = [];
    for (let i = 0; i < 14; i++) {
      const a = i*Math.PI/7;
      outline.push([u,v+radius*Math.cos(a)/length,(.34+radius*Math.sin(a))/h]);
    }
    face(outline,color);
  }
  for (const v of [-.32,.32]) {
    for (const k of [-1,1]) {
      for (const a of [-1,1]) {
        face([[k*.34,v+a*.045,.01],[k*.48,v+a*.045,.01],[k*.48,v+a*.07,.22],[k*.34,v+a*.07,.22]],"#20303a");
      }
      wheel(k*.44,v,.34,"#1d2832");
    }
  }
  face([[-.49,-.47,.58],[.49,-.47,.58],[.49,.47,.58],[-.49,.47,.58]],roof);
  if (Math.abs(across) > .46) {
    const panel = (v1,v2,z1,z2,color) => face(
      [[s*.49,v1,z1],[s*.49,v2,z1],[s*.49,v2,z2],[s*.49,v1,z2]],color);
    panel(-.49,.49,.13,.58,side);
    panel(-.49,.49,.13,.19,base);
    panel(-.49,.49,.5,.56,roof);
    panel(-.47,-.38,.4,.48,"#d84752");
    panel(.39,.49,.4,.48,"#fffde6");
    for (const v of [-.32,.32]) {
      wheel(s*.496,v,.365,"#213140");
      wheel(s*.497,v,.205,"#a1b2bb");
      wheel(s*.498,v,.116,"#546878");
    }
  }
  if (Math.abs(along) > .47) {
    const panel = (a,b,z1,z2,color) => face(
      [[a,end*.49,z1],[b,end*.49,z1],[b,end*.49,z2],[a,end*.49,z2]],color);
    panel(-.49,.49,.14,.58,side);
    panel(-.48,.48,.14,.22,"#405362");
    panel(-.46,.46,.23,.27,base);
    panel(-.49,.49,.48,.56,roof);
    panel(-.12,.12,.28,.35,"#456078");
    if (end > 0) panel(-.28,.28,.37,.5,"#2c3c45");
    for (const k of [-1,1]) {
      panel(k*.48,k*.12,.39,.48,end < 0 ? "#ad2940" : "#fffde6");
      panel(k*.48,k*.16,.43,.46,end < 0 ? "#ff6d63" : "#ffffff");
    }
  }

  // Draw the windscreen before the nearer side windows to avoid the hood cutting through them.
  if (along > -.6) {
    face([[-.49,.34,.58],[.49,.34,.58],[.416,.115,.98],[-.416,.115,.98]],"#53728a");
  }
  if (Math.abs(across) > .46) {
    face([[s*.49,-.45,.58],[s*.49,.34,.58],[s*.416,.115,.98],[s*.416,-.305,.98]],roof);
    face([[s*.49,-.4,.61],[s*.49,.29,.61],[s*.42,.1,.935],[s*.42,-.28,.935]],"#304c63");
    face([[s*.49,-.045,.61],[s*.49,-.01,.61],[s*.42,-.025,.94],[s*.42,-.058,.94]],"#142e44");
  }
  if (along < .48) {
    face([[-.49,-.45,.58],[.49,-.45,.58],[.416,-.305,.98],[-.416,-.305,.98]],roof);
    face([[-.457,-.44,.61],[.457,-.44,.61],[.389,-.32,.95],[-.389,-.32,.95]],"#38536a");
    face([[-.43,-.414,.67],[.43,-.414,.67],[.39,-.32,.95],[-.39,-.32,.95]],"#455f74");
  }
  face([[-.416,-.305,.98],[.416,-.305,.98],[.416,.115,.98],[-.416,.115,.98]],roof);
}

export function distanceTags(ctx, traffic, project, width, height) {
  const tags = [];
  ctx.font = '600 12px "Segoe UI", sans-serif';
  ctx.textAlign = "left";
  for (const {point, distance, actor} of traffic) {
    if (distance > 60) continue;
    const p = project([...point,actor.length > 6 ? 2.55 : 1.55]);
    if (!p) continue;
    const x = p[0], y = p[1] - 20;
    if (x < 33 || x > width-33 || y < Math.min(88,height*.15) || y > height-15 ||
        tags.some(t => Math.abs(t.x-x) < 65 && Math.abs(t.y-y) < 26)) continue;
    const label = Math.round(distance) + " m";
    const w = ctx.measureText(label).width + 32;
    ctx.save();
    ctx.translate(x,y);
    ctx.fillStyle = tags.length ? "#10364be8" : "#1266ccee";
    ctx.beginPath();
    ctx.roundRect(-w/2,-10,w,20,7);
    ctx.moveTo(-4,9);
    ctx.lineTo(0,14);
    ctx.lineTo(4,9);
    ctx.fill();
    ctx.fillStyle = "white";
    ctx.fillText(label,24-w/2,4);
    ctx.translate(13-w/2,0);
    ctx.beginPath();
    ctx.moveTo(-5,4);
    ctx.lineTo(-5,0);
    ctx.lineTo(-3,-4);
    ctx.lineTo(3,-4);
    ctx.lineTo(5,0);
    ctx.lineTo(5,4);
    ctx.moveTo(-5,2);
    ctx.lineTo(5,2);
    ctx.moveTo(-5,0);
    ctx.lineTo(5,0);
    ctx.strokeStyle = "white";
    ctx.lineWidth = 1.1;
    ctx.stroke();
    ctx.restore();
    tags.push({x,y});
    if (tags.length === 6) break;
  }
}
