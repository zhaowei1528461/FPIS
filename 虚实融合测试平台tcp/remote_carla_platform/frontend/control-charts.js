const windowMs = 30000;
const gapMs = 1000;

function record(series, frame, value) {
  if (!Number.isFinite(value) || !Number.isFinite(frame?.timestamp)) return;
  const last = series.samples.at(-1);
  if (last && frame.timestamp <= last.time) return;
  series.samples.push({time:frame.timestamp, value, revision:frame.command_seq});
}

function drawChart(canvas, series, now, signed) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (width < 90 || height < 50) return;
  const density = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(width * density), pixelHeight = Math.round(height * density);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(density, 0, 0, density, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const left = 34, right = width - 9, top = 10, bottom = height - 20;
  const step = signed ? 1 : .5;
  let maximum = step;
  for (const line of series) {
    for (const sample of line.samples) maximum = Math.max(maximum, Math.abs(sample.value));
  }
  maximum = Math.ceil(maximum / step) * step;
  const minimum = signed ? -maximum : 0;
  const y = value => bottom - (value - minimum) / (maximum - minimum) * (bottom - top);
  const x = time => right - (now - time) / windowMs * (right - left);

  ctx.font = '10px "Segoe UI", sans-serif';
  ctx.fillStyle = "#546981";
  ctx.textAlign = "right";
  for (const value of [minimum, (minimum + maximum) / 2, maximum]) {
    const heightAt = y(value);
    ctx.strokeStyle = signed && value === 0 ? "#acbccb" : "#e3ebf4";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, heightAt);
    ctx.lineTo(right, heightAt);
    ctx.stroke();
    ctx.fillText(Number(value.toFixed(2)).toString(), left - 6, heightAt + 3);
  }
  ctx.textAlign = "left";
  ctx.fillText("−30 s", left, height - 5);
  ctx.textAlign = "right";
  ctx.fillText("现在", right, height - 5);

  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top - 2, right - left + 2, bottom - top + 4);
  ctx.clip();
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  for (const line of series) {
    ctx.strokeStyle = line.color;
    ctx.fillStyle = line.color;
    ctx.setLineDash(line.dash);
    ctx.beginPath();
    let previous;
    for (const sample of line.samples) {
      const px = x(sample.time), py = y(sample.value);
      if (!previous || sample.revision !== previous.revision || sample.time - previous.time > gapMs) {
        ctx.moveTo(px, py);
      } else ctx.lineTo(px, py);
      previous = sample;
    }
    ctx.stroke();
    if (previous) {
      ctx.beginPath();
      ctx.arc(x(previous.time), y(previous.value), 2.5, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.restore();
}

export function makeControlCharts(speed, steering) {
  const targetSpeed = {color:"#2563b4", dash:[4, 3], samples:[]};
  const actualSpeed = {color:"#078259", dash:[], samples:[]};
  const steeringAngle = {color:"#aa5719", dash:[], samples:[]};
  const traces = [targetSpeed, actualSpeed, steeringAngle];
  let taskId, now = 0, pending = false;
  function schedule() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      drawChart(speed, [targetSpeed, actualSpeed], now, false);
      drawChart(steering, [steeringAngle], now, true);
    });
  }
  const resize = new ResizeObserver(schedule);
  resize.observe(speed);
  resize.observe(steering);
  return {
    update(state) {
      if (state?.task.task_id !== taskId) {
        taskId = state?.task.task_id;
        for (const trace of traces) trace.samples = [];
        now = 0;
      }
      const control = state?.control_telemetry, ego = state?.ego;
      record(targetSpeed, control, control?.target_speed);
      record(actualSpeed, ego, ego?.motion.speed);
      record(steeringAngle, control, control?.steering_angle);
      now = Math.max(now, state?.web_timestamp ?? 0, control?.timestamp ?? 0, ego?.timestamp ?? 0);
      for (const trace of traces) {
        while (trace.samples.length && trace.samples[0].time < now - windowMs) trace.samples.shift();
      }
      schedule();
    },
  };
}
