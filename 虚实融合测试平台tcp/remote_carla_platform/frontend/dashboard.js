import {makeMap} from "./map.js?v=20261216-1";
import {FeedRate, TrailStore} from "./tracking.js?v=20261209-4";
import {makeControlCharts} from "./control-charts.js?v=20261212-1";

const byId = id => document.getElementById(id);
const labels = {WAITING:"待下发", WAITING_EGO:"等待上报自车位置", STARTING:"正在启动", RUNNING:"测试运行中", WAITING_DATA:"等待定位",
  PAUSED:"已暂停", STOPPING:"正在停止", CANCELLED:"已停止", FAILED:"执行失败",
  FINISHING:"正在结束", COMPLETED:"已完成", READY:"等待开始测试", RECEIVED:"已接收"};
const controls = [...document.querySelectorAll("[data-action]")];
const form = byId("task-form");
const scenarioSelect = byId("evaluation-scenario");
let evaluationScenarios = null;
let taskId = "", state = null, socket = null, pick = "", generation = 0, busy = false, staged = false;
let activeTask = null, followActive = true;
let activeRequest = 0, lastSocketUpdate = -Infinity;
let globalPlan = null, planRequestGeneration = -1;
let egoTrails = new TrailStore(1200), backgroundTrails = new TrailStore(900);
const egoFeed = new FeedRate(), backgroundFeed = new FeedRate();
const controlCharts = makeControlCharts(byId("speed-chart"), byId("steering-chart"));
let recordedEgo = null, recordedBackground = null, historyVisible = false;
let viewMode = "overview", overviewMode = "overview";
const viewButtons = [...document.querySelectorAll("[data-view]")];
const map = makeMap(byId("map-view"), (latitude, longitude) => {
  if (!pick) return;
  byId(pick + "-lat").value = latitude.toFixed(8);
  byId(pick + "-lon").value = longitude.toFixed(8);
  scenarioSelect.value = "";
  pick = "";
  byId("map-view").classList.remove("picking");
  setNotice("");
  draw();
}, message => {
  const node = byId("map-detail");
  node.hidden = !message;
  node.textContent = message;
});
const display = (id, value) => {
  const node = byId(id);
  const text = String(value ?? "—");
  if (node && node.textContent !== text) node.textContent = text;
};
const setNotice = message => display("notice", message);
const fixed = (value, decimals) => Number.isFinite(value) ? value.toFixed(decimals) : "—";
const sceneLabels = {demo:"回放演示", carla:"CARLA", cosim:"CARLA–SUMO 联仿", sumo:"本机 SUMO"};
let localSumo = false;
let localEgoSource = null;

function selectView(mode) {
  if (mode === "overview" || mode === "top") overviewMode = mode;
  else if (pick) {
    pick = "";
    byId("map-view").classList.remove("picking");
    setNotice("");
  }
  viewMode = mode;
  for (const button of viewButtons) button.setAttribute("aria-pressed", String(button.dataset.view === mode));
  map.setMode(mode);
}

async function request(url, options) {
  const response = await fetch(url, options);
  const value = await response.json();
  if (!response.ok) {
    const error = new Error(typeof value.detail === "string" ? value.detail : "请求失败 " + response.status);
    error.status = response.status;
    throw error;
  }
  return value;
}
const post = (url, payload) => request(url, {method:"POST",
  ...(payload ? {headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)} : {})});
const point = name => ({latitude: byId(name + "-lat").valueAsNumber, longitude: byId(name + "-lon").valueAsNumber});

function refreshEvaluationScenarios() {
  byId("evaluation-scenarios-field").hidden = evaluationScenarios?.map_id !== byId("map-id").value;
}

function syncEvaluationScenario(task) {
  scenarioSelect.value = evaluationScenarios?.scenarios.find(scenario =>
    ["start", "destination"].every(name => scenario[name].latitude === task[name].latitude &&
      scenario[name].longitude === task[name].longitude))?.id ?? "";
}

function draw() {
  const historical = historyVisible && ["COMPLETED", "CANCELLED", "FAILED"].includes(state?.status);
  const ego = state?.ego ?? (historical ? recordedEgo : null);
  const bg = state?.background ?? (historical ? recordedBackground : null);
  const actors = [];
  if (ego) actors.push({
    ...ego.position, ...ego.motion, id:ego.vehicle_id, channel:"ego",
    timestamp:ego.timestamp, epoch:ego.task_id + ":" + ego.command_seq, historical,
  });
  for (const npc of bg?.vehicles ?? []) actors.push({
    ...npc, channel:"npc", timestamp:bg.timestamp, historical,
    epoch:bg.task_id + ":" + bg.command_seq + ":" + (bg.scene ?? ""),
  });
  const showBackground = byId("show-bg-trails").checked;
  map.render({
    localSumo, preview:localSumo && !taskId,
    source:historical ? "历史末帧" : localEgoSource === "csv" ? "轨迹回放" : "实车定位",
    start: state?.task?.start ?? point("start"),
    destination: state?.task?.destination ?? point("destination"),
    actors, egoPaths:egoTrails.paths(), globalPlan:globalPlan?.line, localPlan:state?.control_telemetry?.points,
    backgroundPaths: !showBackground ? [] : historyVisible ? backgroundTrails.paths() :
      bg ? backgroundTrails.paths(bg.timestamp - 5000, true) : [],
  });
  display("global-plan-label", globalPlan ? "全局规划 · " + fixed(globalPlan.length_m, 1) + " m" :
    taskId ? "等待全局规划" : "全局规划");
  display("map-note", historical ? "南湖 · 历史末帧" : "南湖 · OpenDRIVE");
}

function appendHistory(ego, background) {
  if (ego) egoTrails.push(ego, [{...ego.position, ...ego.motion, id:ego.vehicle_id}]);
  if (background) backgroundTrails.push(background, background.vehicles);
}

function renderDevices(devices) {
  if (!devices) return;
  const vehicle = devices.VEHICLE;
  const carla = devices.CARLA;
  display("vehicle-status", vehicle.online ? "在线 · " +
    (vehicle.mode === "sumo" ? "SUMO" : vehicle.mode === "csv" ? "CSV" : "实车") : "离线");
  const mode = sceneLabels[carla.mode];
  display("carla-status", carla.online ? "在线 · " + (mode ?? "运行中") : "离线");
  display("mode", carla.online ? mode ?? "运行中" : "等待 Worker");
  display("backend-status", "已连接");
}

function refreshControls() {
  const status = state?.status;
  const command = state?.task?.desired;
  const enabled = {
    start:!staged && status === "WAITING", pause:command === "RUNNING" && !["FAILED","FINISHING","COMPLETED"].includes(status),
    resume:command === "PAUSED", stop:!!command && !["STOPPED","WAITING"].includes(command) && status !== "COMPLETED",
  };
  for (const button of controls) {
    button.hidden = staged && ["start", "stop"].includes(button.dataset.action);
    button.disabled = busy || !enabled[button.dataset.action];
  }
  byId("history").disabled = !taskId;
  scenarioSelect.disabled = busy;
  const submit = form.querySelector(".primary");
  submit.textContent = localSumo ? "下发融合测试任务" : staged ? "下发测试任务" : "创建并开始";
  const ready = byId("local-control-ready");
  if (ready) {
    ready.hidden = !localSumo || localEgoSource === "csv" || status !== "READY" ||
      state?.task?.task_id !== activeTask?.task?.task_id;
    ready.disabled = busy;
  }
  submit.disabled = busy || !byId("vehicle").value;
  const active = staged && activeTask;
  byId("active-task").hidden = !active;
  byId("view-current").hidden = !active || active.task.task_id === taskId;
  byId("end-current").disabled = busy || !active ||
    (active.status === "STOPPING" && active.task.release_after_worker);
  if (active) {
    display("active-task-status", active.task.task_id.slice(0, 8) + " · " +
      (labels[active.status] ?? active.status));
  }
  renderProgress();
}

function renderProgress() {
  byId("test-progress").hidden = !staged;
  display("progress-ego", state?.ego ? "已收到有效定位" :
    state?.task?.desired === "ARMED" ? "等待上报自车位置" : "—");
  display("progress-control", state?.task?.control_ready_at ? "已收到就绪信号" :
    state?.task?.desired === "ARMED" ? "等待规控就绪" : "—");
  display("progress-test", labels[state?.status] ?? "待下发");
}

function show(next) {
  if (next && next.task.task_id !== state?.task?.task_id) {
    for (const name of ["start", "destination"]) {
      byId(name + "-lat").value = next.task[name].latitude;
      byId(name + "-lon").value = next.task[name].longitude;
    }
    byId("count").value = next.task.background.vehicle_count;
    syncEvaluationScenario(next.task);
  }
  state = next;
  if (staged && next?.task?.task_id === activeTask?.task?.task_id && next) {
    activeTask = ["COMPLETED", "CANCELLED"].includes(next.status) ? null : next;
  }
  appendHistory(next?.ego, next?.background);
  draw();
  renderDevices(next?.devices);
  display("phase", next ? labels[next.status] ?? next.status : "未创建");
  const conflict = next?.background_conflict;
  display("worker-message", conflict ?
    "已忽略来源不匹配的背景帧（" + (sceneLabels[conflict] ?? "来源未知") + "）" :
    next?.agents?.CARLA?.message ?? "");
  const ego = next?.ego;
  const bg = next?.background;
  const control = next?.control_telemetry;
  if (control) byId("control-telemetry").hidden = false;
  if (!byId("control-telemetry").hidden) controlCharts.update(next);
  display("target-speed", fixed(control?.target_speed, 2));
  display("chart-actual-speed", fixed(ego?.motion.speed, 2));
  display("target-steering", fixed(control?.steering_angle, 2));
  byId("local-plan-legend").hidden = !(control?.points.length > 1);
  const arrival = performance.now();
  const egoRate = egoFeed.observe(ego, arrival);
  const bgRate = backgroundFeed.observe(bg, arrival);
  display("feed-rates", fixed(egoRate.receiveHz, 1) + " / " + fixed(bgRate.receiveHz, 1) + " Hz");
  display("sim-rate", bg?.scene && bg.scene !== "demo" && Number.isFinite(bgRate.simHz) ?
    fixed(bgRate.simHz, 1) + " Hz" : "—");
  display("speed", fixed(ego?.motion.speed, 2));
  display("heading", fixed(ego?.motion.heading, 1));
  display("npc-count", next ? (bg?.vehicles.length ?? "—") + " / " + next.task.background.vehicle_count : "—");
  const latency = ego?.link_latency;
  const delivery = bg && latency?.obstacle_background_seq <= bg.seq ? latency : null;
  display("ego-publish-latency", fixed(latency?.ego_publish_ms, 1));
  display("obstacle-latency", fixed(delivery?.obstacle_receive_ms, 1));
  display("obstacle-latency-note", delivery && Number.isFinite(delivery.clock_probe_rtt_ms) ?
    "ms · 单程估计 · 帧 " + delivery.obstacle_background_seq : "ms · 单程估计");
  const obstacleNote = byId("obstacle-latency-note");
  if (obstacleNote) {
    obstacleNote.title = delivery && Number.isFinite(delivery.clock_probe_rtt_ms) ?
      "Redis 时钟校准往返 " + fixed(delivery.clock_probe_rtt_ms, 1) + " ms" : "";
  }
  display("gps", ego ? fixed(ego.position.latitude, 7) + " / " + fixed(ego.position.longitude, 7) : "—");
  display("steering", fixed(ego?.motion.steering_angle, 2));
  display("last-update", ego ? new Date(ego.timestamp).toLocaleTimeString("zh-CN", {hour12:false}) : "—");
  display("sim-frame", bg?.sim_frame);
  display("background-source", sceneLabels[bg?.scene]);
  const routes = [...new Set(bg?.vehicles.map(vehicle => vehicle.route_id).filter(Boolean))];
  display("background-routes", routes.join(" · ") || "—");
  refreshControls();
}

async function populateTasks() {
  const tasks = await request("/api/tasks");
  const list = byId("task-list");
  list.replaceChildren(new Option("新建任务", ""));
  for (const task of tasks) list.add(new Option(new Date(task.created_at).toLocaleString("zh-CN") + " · " + task.task_id.slice(0, 8), task.task_id));
  if (activeTask && !tasks.some(task => task.task_id === activeTask.task.task_id)) {
    const id = activeTask.task.task_id;
    list.add(new Option("当前联仿任务 · " + id.slice(0, 8), id));
  }
  list.value = taskId;
  return tasks;
}

async function updateActiveTask() {
  const requestId = ++activeRequest;
  const version = generation;
  const active = staged ? await request("/api/tasks/active", {cache:"no-store"}) : null;
  if (requestId !== activeRequest) return activeTask;
  const receivedRecently = () => performance.now() - lastSocketUpdate < 2000;
  const visible = active && active.task.task_id === taskId && state && receivedRecently() ? state : active;
  activeTask = visible && !["COMPLETED", "CANCELLED"].includes(visible.status) ? visible : null;
  if (version === generation && activeTask && followActive && !busy && !pick &&
      activeTask.task.task_id !== taskId) {
    openCurrentTask(activeTask);
    return activeTask;
  }
  refreshControls();
  if (version === generation && taskId && !receivedRecently()) {
    const snapshot = active?.task.task_id === taskId ? active : await request("/api/tasks/" + taskId);
    if (requestId === activeRequest && version === generation && !receivedRecently()) {
      show(snapshot);
      display("feed", "HTTP 更新");
    }
  }
  return activeTask;
}

function receiveSnapshot(event, version) {
  if (version !== generation) return;
  lastSocketUpdate = performance.now();
  display("feed", "实时连接");
  show(JSON.parse(event.data));
}

function openFeed(id, version) {
  if (localSumo) {
    const stream = new EventSource("/events/dashboard/" + encodeURIComponent(id));
    socket = stream;
    stream.onmessage = event => receiveSnapshot(event, version);
    stream.onerror = () => {
      if (version !== generation) return;
      lastSocketUpdate = -Infinity;
      display("feed", "正在重连");
      if (stream.readyState === EventSource.CLOSED) openSocket(id, version);
    };
  } else openSocket(id, version);
}

function openSocket(id, version) {
  if (version !== generation) return;
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  socket = new WebSocket(scheme + "//" + location.host + "/ws/dashboard/" + id);
  socket.onopen = () => { if (version === generation) display("feed", "实时连接"); };
  socket.onmessage = event => receiveSnapshot(event, version);
  socket.onclose = event => {
    if (version !== generation) return;
    lastSocketUpdate = -Infinity;
    display("feed", event.code === 1008 ? "任务不存在" : "正在重连");
    if (event.code !== 1008) setTimeout(() => openSocket(id, version), 1000);
  };
}

async function updateGlobalPlan() {
  const version = generation;
  if (!taskId || globalPlan || planRequestGeneration === version) return;
  planRequestGeneration = version;
  try {
    const plan = await request("/api/tasks/" + taskId + "/global-plan", {cache:"no-store"});
    if (version !== generation || plan?.task_id !== taskId) return;
    globalPlan = {length_m:plan.length_m, line:plan.points.map(p => [p.longitude, p.latitude])};
    draw();
  } catch {
    // Retry independently of the live telemetry connection.
  } finally {
    if (planRequestGeneration === version) planRequestGeneration = -1;
  }
}

function choose(id) {
  generation++;
  lastSocketUpdate = -Infinity;
  taskId = id;
  globalPlan = null;
  if (socket) socket.close();
  egoTrails = new TrailStore(1200);
  backgroundTrails = new TrailStore(900);
  recordedEgo = recordedBackground = null;
  historyVisible = false;
  pick = "";
  byId("map-view").classList.remove("picking");
  show(null);
  if (id) {
    openFeed(id, generation);
    updateGlobalPlan();
  }
  else display("feed", "未选择任务");
}

function openCurrentTask(snapshot) {
  followActive = true;
  const id = snapshot.task.task_id;
  if (taskId !== id) choose(id);
  const list = byId("task-list");
  if (![...list.options].some(option => option.value === id)) {
    list.add(new Option("当前联仿任务 · " + id.slice(0, 8), id));
  }
  list.value = id;
  show(snapshot);
}

async function perform(action) {
  if (busy) return;
  busy = true;
  refreshControls();
  setNotice("");
  try { await action(); }
  catch (error) { setNotice(error.message); }
  finally { busy = false; refreshControls(); }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  perform(async () => {
    const payload = {
      vehicle_id:byId("vehicle").value, map_id:byId("map-id").value,
      start:point("start"), destination:point("destination"),
      background:{vehicle_count:byId("count").valueAsNumber},
    };
    let value;
    try {
      value = await post(staged ? "/api/tasks/dispatch" : "/api/tasks", payload);
    } catch (error) {
      if (!staged || error.status !== 409) throw error;
      const active = await updateActiveTask();
      if (!active) throw error;
      openCurrentTask(active);
      await populateTasks();
      setNotice("已打开当前联仿任务。结束后可重新下发。");
      return;
    }
    followActive = true;
    choose(value.task_id);
    if (localSumo) selectView("chase");
    if (staged) await updateActiveTask();
    await populateTasks();
    if (!staged) await post("/api/tasks/" + value.task_id + "/start");
  });
});
scenarioSelect.addEventListener("change", () => {
  const scenario = evaluationScenarios?.scenarios.find(item => item.id === scenarioSelect.value);
  if (!scenario || evaluationScenarios.map_id !== byId("map-id").value) return;
  followActive = false;
  choose("");
  byId("task-list").value = "";
  if (viewMode !== overviewMode) selectView(overviewMode);
  for (const name of ["start", "destination"]) {
    byId(name + "-lat").value = scenario[name].latitude;
    byId(name + "-lon").value = scenario[name].longitude;
  }
  byId("count").value = evaluationScenarios.background_count;
  setNotice("");
  draw();
});
form.addEventListener("input", event => {
  if (["start-lat", "start-lon", "destination-lat", "destination-lon"].includes(event.target.id)) {
    scenarioSelect.value = "";
  }
  if (!taskId) followActive = false;
  draw();
});
byId("task-list").addEventListener("change", event => {
  setNotice("");
  const selected = event.target.value;
  followActive = Boolean(selected && selected === activeTask?.task.task_id);
  choose(selected);
});
byId("view-current").addEventListener("click", () => {
  if (activeTask) {
    setNotice("");
    openCurrentTask(activeTask);
  }
});
byId("local-control-ready")?.addEventListener("click", () => {
  const task = state?.task;
  if (task && state.status === "READY") {
    perform(() => post("/api/tasks/" + task.task_id + "/control-ready",
                       {vehicle_id:task.vehicle_id, command_seq:task.seq}));
  }
});
for (const button of controls) button.addEventListener("click", () => perform(() => post("/api/tasks/" + taskId + "/" + button.dataset.action)));
byId("end-current").addEventListener("click", () => {
  const id = activeTask?.task?.task_id;
  if (!id) return;
  perform(async () => {
    try {
      await post("/api/tasks/" + id + "/end");
    } finally {
      await updateActiveTask();
    }
    if (taskId !== id) choose(id);
    show(await request("/api/tasks/" + id));
    await populateTasks();
  });
});
for (const button of document.querySelectorAll("[data-pick]")) button.addEventListener("click", () => {
  followActive = false;
  if (taskId) choose("");
  if (viewMode !== overviewMode) selectView(overviewMode);
  byId("task-list").value = "";
  pick = button.dataset.pick;
  byId("map-view").classList.add("picking");
  setNotice("在地图上点击" + (pick === "start" ? "起点" : "终点"));
});
byId("history").addEventListener("click", () => perform(async () => {
  const current = taskId;
  const data = await request("/api/tasks/" + current + "/history");
  if (current !== taskId) return;
  egoTrails = new TrailStore(1200);
  backgroundTrails = new TrailStore(900);
  data.ego.forEach(frame => appendHistory(frame, null));
  data.background.forEach(frame => appendHistory(null, frame));
  appendHistory(state?.ego, state?.background);
  recordedEgo = data.ego.at(-1) ?? null;
  recordedBackground = data.background.at(-1) ?? null;
  historyVisible = true;
  draw();
}));
byId("show-bg-trails").addEventListener("change", draw);
for (const button of viewButtons) button.onclick = () => selectView(button.dataset.view);
byId("fit").onclick = () => {
  selectView("overview");
  map.fit();
};
byId("zoom-in").onclick = () => map.zoom(1.3);
byId("zoom-out").onclick = () => map.zoom(1 / 1.3);
const mapView = byId("map-view");
const fullscreen = byId("map-fullscreen");
fullscreen.onclick = async () => {
  try {
    if (document.fullscreenElement === mapView) await document.exitFullscreen();
    else await mapView.requestFullscreen();
  } catch {
    setNotice("浏览器未允许地图全屏");
  }
};
document.addEventListener("fullscreenchange", () => {
  const active = document.fullscreenElement === mapView;
  fullscreen.setAttribute("aria-label", active ? "退出全屏" : "地图全屏");
  fullscreen.setAttribute("aria-pressed", String(active));
});

async function updateVehicles() {
  try {
    const [vehicle] = await request("/api/vehicles");
    byId("vehicle").value = vehicle.vehicle_id;
    byId("map-id").value = vehicle.map_id;
    refreshEvaluationScenarios();
    staged = vehicle.staged === true;
    if (vehicle.local_scenario && !localSumo) {
      localSumo = true;
      document.body.classList.add("local-sumo");
      localEgoSource = vehicle.local_scenario.ego_source;
      fullscreen.hidden = !document.fullscreenEnabled;
      selectView("chase");
      byId("control-telemetry").hidden = false;
      document.title = "南湖本机 SUMO 测试平台";
      display("platform-subtitle", (localEgoSource === "csv" ? "实车轨迹回放" : "实车定位") + " · SUMO 背景车");
      display("vehicle-label", "主车状态源");
      display("worker-label", "SUMO 引擎");
      display("sim-rate-label", "SUMO 推进频率");
      display("test-label", "仿真状态");
      for (const id of ["ego-link-card", "obstacle-link-card"]) {
        const card = byId(id);
        if (card) card.hidden = true;
      }
      for (const name of ["start", "destination"]) {
        byId(name + "-lat").value = vehicle.local_scenario[name].latitude;
        byId(name + "-lon").value = vehicle.local_scenario[name].longitude;
      }
      draw();
    }
    if (Number.isInteger(vehicle.max_background)) byId("count").max = vehicle.max_background;
    renderDevices(vehicle.devices);
    await updateActiveTask();
  } catch (error) {
    display("backend-status", "连接中断");
  }
}

draw();
await updateVehicles();
try {
  evaluationScenarios = await request("/assets/evaluation_scenarios.json", {cache:"no-cache"});
  for (const scenario of evaluationScenarios.scenarios) {
    scenarioSelect.add(new Option(scenario.id + " · " + scenario.name, scenario.id));
  }
  refreshEvaluationScenarios();
  if (state?.task) syncEvaluationScenario(state.task);
} catch {
  evaluationScenarios = null;
}
try {
  const tasks = await populateTasks();
  const initial = activeTask?.task ?? tasks[0];
  if (initial && !taskId) {
    choose(initial.task_id);
    byId("task-list").value = taskId;
  }
} catch (error) {
  setNotice(error.message);
}
setInterval(updateVehicles, 2500);
setInterval(updateGlobalPlan, 1000);
