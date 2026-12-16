// Perspective models for SUMO traffic. The body axes follow each reported heading.
export function drawTraffic(ctx, project, path, {point:[x,y],actor,depth}, camera) {
  const angle = actor.heading*Math.PI/180, sin = Math.sin(angle), cos = Math.cos(angle);
  const width = actor.width || 1.85, length = actor.length || 4.6;
  const h = length > 6 ? 2.55 : 1.55;
  const at = (u,v,z) => [x + width*u*cos + length*v*sin, y - width*u*sin + length*v*cos, z*h];
  const dx = camera[0] - x, dy = camera[1] - y;
  const across = (dx*cos - dy*sin)/width, along = (dx*sin + dy*cos)/length;
  const dark = Number(actor.id) % 3 === 1;
  const side = dark ? "#708697" : "#b6c6d0", roof = dark ? "#b0c4d1" : "#f6fafb";
  function face(points, fill) {
    path(points.map(p => at(...p)),fill);
  }
  for (const s of [-1,1]) {
    if (s*across < .46) continue;
    for (const v of [-.32,.32]) {
      const p = project(at(s*.49,v,.2));
      if (!p) continue;
      const radius = .32*ctx.canvas.clientHeight/depth;
      ctx.fillStyle = "#273744";
      ctx.beginPath();
      ctx.ellipse(...p,radius*Math.max(.25,Math.abs(across*width/depth)),radius,0,0,Math.PI*2);
      ctx.fill();
    }
    face([[s*.49,-.5,.16],[s*.49,.5,.16],[s*.49,.48,.55],[s*.49,-.47,.57]], side);
    face([[s*.49,-.47,.56],[s*.49,.3,.56],[s*.41,.14,1],[s*.41,-.32,1]], roof);
    face([[s*.49,-.42,.59],[s*.49,.25,.59],[s*.42,.12,.96],[s*.42,-.3,.96]], "#455f74");
    face([[s*.49,-.04,.59],[s*.49,-.01,.59],[s*.42,-.04,.96],[s*.42,-.07,.96]], "#263e50");
  }
  face([[-.49,.3,.56],[.49,.3,.56],[.49,.5,.55],[-.49,.5,.55]], roof);
  for (const s of [-1,1]) {
    const rear = s < 0, end = rear ? -.47 : .3, top = rear ? -.32 : .14;
    if (along*s > .48) {
      face([[-.49,.5*s,.12],[.49,.5*s,.12],[.49,.5*s,.56],[-.49,.5*s,.56]],side);
      face([[-.48,.5*s,.12],[.48,.5*s,.12],[.48,.5*s,.2],[-.48,.5*s,.2]], "#536775");
      face([[-.49,.5*s,.56],[.49,.5*s,.56],[.49,end,.56],[-.49,end,.56]], roof);
      for (const k of [-1,1]) {
        face([[k*.48,.5*s,.39],[k*.13,.5*s,.41],[k*.13,.5*s,.47],[k*.48,.5*s,.48]],
          rear ? "#db495d" : "#fffde6");
      }
      face([[-.11,.5*s,.26],[.11,.5*s,.26],[.11,.5*s,.35],[-.11,.5*s,.35]], "#506577");
    }
    if (along*s > -.5) {
      face([[-.49,end,.56],[.49,end,.56],[.41,top,1],[-.41,top,1]], roof);
      face([[-.455,end,.59],[.455,end,.59],[.39,top,.96],[-.39,top,.96]], rear ? "#50687d" : "#688299");
    }
  }
  face([[-.41,-.32,1],[.41,-.32,1],[.41,.14,1],[-.41,.14,1]], roof);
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
