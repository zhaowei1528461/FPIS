"""Read-only viewer for a running or completed Qwen scenario run. Standard library only."""
import argparse
from array import array
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from threading import Lock
import time
from urllib.parse import parse_qs, urlsplit


STYLE = dict(aggressive='激进', conservative='保守', normal='正常', hesitant='犹豫',
             competitive='博弈', passive='非主动交互')
MISSION = dict(pass_first='抢先通行', yield_='主动让行', compete_for_gap='竞争间隙',
               slow_follow='减速跟驰', natural_driving='自然驾驶')
MISSION['yield'] = MISSION.pop('yield_')
TRIGGER = dict(immediate='立即', ego_approaching_merge='主车接近合流点',
               ego_entering_merge='主车进入合流区', ego_start_acceleration='主车开始加速',
               ego_braking='主车制动', close_gap='中心距 ≤ 15 m')
SOURCE = dict(ollama='Qwen · Ollama', offline='离线计划', fallback='离线回退',
              skipped='已跳过', error='请求失败')
TARGET = dict(gap_selection='间隙选择', yield_decision='让行决策', braking_response='制动响应')


class PlanLog:
    def __init__(self, path):
        self.path = path
        self.offset = 0

    def poll(self):
        rows = []
        if not self.path.is_file():
            return rows
        with self.path.open('rb') as f:
            if f.seek(0, 2) < self.offset:
                self.offset = 0
            f.seek(self.offset)
            while True:
                line = f.readline()
                if not line.endswith(b'\n'):
                    break  # Retry a partial write from its beginning.
                self.offset = f.tell()
                try:
                    record = json.loads(line)
                    if isinstance(record, dict):
                        rows.append(record)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    rows.append(dict(source='error', error=f'日志格式错误，字节位置 {self.offset}'))
        return rows


def text(value):
    return escape(str(value))


def diagram(data, actors, unavailable, controlled=None):
    """Scale current ego-frame positions uniformly, with a small heading arrow per car."""
    cars = data.get('vehicles', [])
    selected = {a['vehicle_id']: a for a in actors}
    points = [(0., 0.)] + [(car['x'], car['y']) for car in cars]
    xs, ys = zip(*points)
    scale = min(864 / max(30., max(xs)-min(xs)), 196 / max(10., max(ys)-min(ys)))
    ox = 500 - scale * (min(xs) + max(xs)) / 2
    oy = 150 + scale * (min(ys) + max(ys)) / 2
    svg = ['<svg viewBox="0 0 1000 300" aria-label="主车坐标系车辆分布">',
           f'<path d="M0 {oy} H1000 M{ox} 0 V300" stroke="#47627d" stroke-dasharray="5 6"/>']
    for x in range(-90, 91, 10):
        px = ox + x * scale
        if 23 < px < 970:
            svg.append(f'<path d="M{px} 0V274" stroke="#ffffff10"/>'
                       f'<text x="{px}" y="292" fill="#adbed3" font-size="14">{x} m</text>')
    labels = []
    for car in [dict(x=0., y=0.)] + cars:
        vid = car.get('vehicle_id')
        actor = selected.get(vid)
        color = ('#5de2af' if vid is None else '#ff8087' if vid == controlled else
                 '#96aac2' if not actor or vid in unavailable else
                 '#ffbf66' if actor['ppo_control'] else '#72b9ff')
        px, py = ox + car['x'] * scale, oy - car['y'] * scale
        if vid is not None and vid == controlled:
            svg.append(f'<circle cx="{px}" cy="{py}" r="18" fill="none" stroke="{color}" stroke-width="2"/>')
        heading = -math.degrees(math.atan2(car.get('sin_yaw', 0.), car.get('cos_yaw', 1.)))
        label = '主车' if vid is None else f'#{vid}'
        svg.append(f'<g transform="translate({px} {py}) rotate({heading})">'
                   f'<rect x="-13" y="-7" width="26" height="14" rx="4" fill="{color}"/>'
                   '<path d="M2 -4L8 0L2 4Z" fill="#132539"/></g>')
        ly = next((py + d for d in (-21, 32, -43, 54, -65)
                   if 15 <= py + d < 270 and all(abs(px-x)>52 or abs(py+d-y)>19 for x,y in labels)), py-21)
        labels.append((px, ly))
        svg.append(f'<text x="{px}" y="{ly}" fill="{color}" font-size="17" font-weight="600">'
                   f'{text(label)}</text>')
    return ''.join(svg) + '</svg>'


def render(row, tick=None):
    request = row.get('request') or {}
    data = request.get('input') or {}
    plan = row.get('plan') or {}
    actors = plan.get('actors', [])
    source = SOURCE.get(row.get('source'), '未标记来源')
    target = plan.get('target_weakness', '—')
    events = {vid: number for number, vid in row.get('events', [])}
    unavailable = row.get('unavailable', [])
    scene = plan.get('scene_id', data.get('scene_id', '—'))
    active = [a for a in actors if a['ppo_control'] and a['vehicle_id'] not in unavailable]
    order = ' → '.join('#' + str(a['vehicle_id']) for a in active)
    controlled = waiting = None
    position = data
    caption = '规划快照'
    status = ''
    if tick is not None:
        scene = tick.get('scene_id', scene)
        if not row:
            source = '等待计划' if not tick.get('plan_index') else '等待匹配的计划记录'
        if 'vehicles' in tick:
            position = tick
            caption = '仿真位置'
        else:
            caption = '旧日志无逐帧位置 · 规划快照'
        controlled = tick.get('actor_id') if tick.get('active') else None
        waiting = tick.get('planned_actor')
        if controlled is not None:
            status = (f'PPO 正在控制 #{text(controlled)}　u = {tick["action"]:+.2f}'
                      f'　请求加速度 {tick["requested_acceleration"]:+.2f} m/s²')
        elif waiting is not None and tick.get('event_active'):
            status = f'#{text(waiting)} 事件已触发，未执行控制'
        elif waiting is not None:
            status = f'等待 #{text(waiting)} 触发　·　已等待 {text(tick.get("waited", 0))} 步'
        else:
            status = 'SUMO 自然驾驶'
        caption = f'步 {text(tick["step"])}　·　源帧 {text(tick["source_frame"])}　·　{caption}'
    episode = (tick or row).get('episode', '—')
    parts = [f'<div class="meta">{text(source)}　·　场景 {text(scene)}　·　回合 {text(episode)}'
             f'　·　规划帧 {text(row.get("frame", "—"))}　·　测试目标 {text(TARGET.get(target, target))}</div>',
             f'<h2>{caption}</h2><strong>{status}</strong>',
             f'<div class="order">计划优先顺序　{text(order or "无有效事件")}</div>']
    if row.get('error'):
        parts.append(f'<p class="error">{text(row["error"])}</p>')
    if request.get('rejected'):
        errors = '<br>'.join(text(r['error']) for r in request['rejected'])
        parts.append(f'<details><summary>查看被拒绝的回复原因（{len(request["rejected"])} 次）</summary>{errors}</details>')
    if 'vehicles' in position:
        parts.append('<section><div class="legend"><b>● 主车</b><b>● 计划干预</b><b>● 自然驾驶</b>'
                     '<b>● PPO 控制中</b><b>● 其他候选</b><span>前方 →　左侧 ↑</span></div>')
        parts.append(diagram(position, actors, unavailable, controlled if position is tick else None))
        parts.append('</section>')
    if not actors:
        return ''.join(parts)
    parts.append('<div class="scroll"><table><thead><tr><th>车辆</th><th>控制</th><th>驾驶风格</th>'
                 '<th>任务</th><th>触发条件</th><th>强度</th><th>持续步数</th></tr></thead><tbody>')
    for actor in actors:
        vid = actor['vehicle_id']
        mode = ('不可用' if vid in unavailable else 'SUMO' if not actor['ppo_control']
                else f'PPO · 事件 {events.get(vid, "—")}')
        if vid == controlled:
            mode += ' · 控制中'
        elif vid == waiting and not tick.get('event_active'):
            mode += ' · 等待'
        elif 'vehicles' in position and not any(c['vehicle_id'] == vid for c in position['vehicles']):
            mode += ' · 未观测'
        style, mission = actor['style'], actor['mission']
        trigger = actor.get('trigger', 'immediate')
        intensity = float(actor.get('intensity', 0.))
        label = TRIGGER.get(trigger, trigger) if actor['ppo_control'] else '—'
        duration = actor.get('duration_steps', '—') if actor['ppo_control'] else '—'
        parts.append(f'<tr><td>#{text(vid)}</td><td>{text(mode)}</td><td>{text(STYLE.get(style, style))}</td>'
                     f'<td>{text(MISSION.get(mission, mission))}</td><td>{text(label)}</td>'
                     f'<td><meter min="0" max="1" value="{intensity}"></meter> {intensity:.2f}</td>'
                     f'<td>{text(duration)}</td></tr>')
    return ''.join(parts) + '</tbody></table></div>'


class Timeline:
    """Index complete JSONL lines. Read one step on demand, even on long runs."""
    def __init__(self, path):
        self.log = PlanLog(path)
        self.steps = path.with_name('steps.jsonl')
        self.map_file = path.with_name('dashboard_map.json')
        self.samples = []
        self.offsets = array('Q', [0])
        self.plans = []
        self.by_key = {}
        self.changed = time.monotonic()

    def _index(self):
        if self.steps.is_file():
            has_map = self.map_file.is_file()
            with self.steps.open('rb') as stream:
                stream.seek(self.offsets[-1])
                while (line := stream.readline()).endswith(b'\n'):
                    if has_map:
                        frame = json.loads(line)['display']
                        ego = frame['ego']
                        self.samples.append((frame['route_id'], ego['x'], ego['y'], frame['time_s'],
                                             frame['steering']['command_deg'], ego['speed_mps'],
                                             frame['target_speed_mps']))
                    self.offsets.append(stream.tell())
        # A plan is written before the first step using it.
        for row in self.log.poll():
            request = row.get('request') or {}
            data = request.get('input') or {}
            row['request'] = dict(input={k: data[k] for k in ('scene_id', 'vehicles') if k in data},
                                  rejected=[dict(error=r['error']) for r in request.get('rejected', [])])
            self.plans.append(row)
            self.by_key[row.get('episode'), row.get('plan_index')] = row

    def route(self, route_id):
        path = self.steps.with_name(f'dashboard_route_{int(route_id)}.json')
        return json.loads(path.read_text(encoding='utf8'))

    def _step(self, index):
        with self.steps.open('rb') as stream:
            stream.seek(self.offsets[index-1])
            return json.loads(stream.readline())

    def replay(self, at=0):
        self._index()
        count = len(self.samples)
        if not count:
            return dict(count=0)
        index = min(at or count, count)
        frame = self._step(index)['display']
        trail, history = [], []
        for route, x, y, t, deg, speed, target in self.samples[max(0, index-1000):index]:
            if route != frame['route_id']:
                continue
            trail.append([x, y])
            if frame['time_s'] - t <= 30:
                history.append(dict(time_s=t, command_deg=deg, speed_mps=speed, target_speed_mps=target))
        frame.update(count=count, index=index, trail=trail, history=history,
                     ended=self.steps.with_name('summary.json').is_file())
        return frame

    def packet(self, at=0, plan=0):
        before = len(self.offsets), len(self.plans)
        self._index()
        if before != (len(self.offsets), len(self.plans)):
            self.changed = time.monotonic()
        count = len(self.offsets) - 1
        index = min(at or count, count)
        tick = None
        row = self.plans[-1] if self.plans else {}
        if 0 < plan <= len(self.plans):
            row = self.plans[plan-1]
        elif index:
            tick = self._step(index)
            key = tick['episode'], tick.get('plan_index', 0)
            if not at and (row.get('episode', 0), row.get('plan_index', 0)) > key:
                tick = None  # Just received a plan, still waiting for its first physics step.
            else:
                row = self.by_key.get(key, {})
        start = max(0, len(self.plans) - 50)
        history = [dict(id=i, title=f'#{i} · 回合 {r.get("episode", "—")} · 帧 {r.get("frame", "—")}')
                   for i, r in enumerate(self.plans[start:], start+1)]
        summary = self.steps.with_name('summary.json')
        status = '实时跟随'
        if summary.is_file():
            try:
                status = '已中断' if json.loads(summary.read_text(encoding='utf8')).get('interrupted') else '已结束'
            except (OSError, ValueError):
                pass  # summary may still be in the process of being written
        elif time.monotonic() - self.changed > 2:
            status = f'已 {int(time.monotonic() - self.changed)} 秒无新帧'
        return dict(file=str(self.log.path), count=count, index=index, status=status,
                    rows=history[::-1], html=render(row, tick) if row or tick else '等待首帧…')


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen 选车看板</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f8;color:#142b42;font:15px/1.6 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:28px 18px}header,.legend{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
h1{font-size:25px;margin:0 auto 0 0}h2{font-size:21px;margin:6px 0 14px}
select{max-width:100%;padding:8px;border-radius:6px;border:1px solid #b8c6d2;color:inherit}
small,.meta,footer{color:#526c83}small{display:block;margin:6px 0 18px;overflow-wrap:anywhere}
article{background:white;border:1px solid #d9e3ed;border-radius:12px;padding:20px}
section{background:#132539;border-radius:9px;overflow:hidden}.legend{color:#b7c5d6;padding:15px 20px 0;font-size:14px}
.legend b:first-child{color:#5de2af}.legend b:nth-child(2){color:#ffbf66}.legend b:nth-child(3){color:#72b9ff}
.legend b:nth-child(4){color:#ff8087}.order{margin:6px 0 14px;color:#526c83}
.controls{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin:0 0 12px}
input{flex:1;min-width:100px;accent-color:#087562}output{font-variant-numeric:tabular-nums}
button{cursor:pointer;border-radius:6px;color:#143554;background:white;border:1px solid #b8c6d2;padding:8px 14px}
button:disabled{opacity:.55;cursor:default}#live{color:white;background:#087562;border-color:#087562}
strong{color:#087562;font-size:16px}
.legend span{margin-left:auto}svg{display:block;width:100%;text-anchor:middle}.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;text-align:left;white-space:nowrap;margin-top:12px}
th,td{padding:11px;border-bottom:1px solid #e2eaf1}th{color:#607990;font-size:13px}
td:first-child{font-weight:bold}tr:hover{background:#f1f8fa}meter{width:65px}
.error,details{background:#fff2df;color:#834219;padding:12px;overflow-wrap:anywhere}details{margin-bottom:12px}
summary{cursor:pointer}footer{padding:12px 2px;font-size:13px}#status{color:#087562}
</style><main><header><h1>Qwen 选车看板</h1><span id="status"></span>
<select aria-label="历史计划" id="history"></select></header><small id="file"></small>
<div class="controls">
<button id="live">回到实时</button><button id="play">暂停</button>
<input id="seek" aria-label="仿真步回放" type="range" min="1" max="1" value="1" disabled>
<output id="counter">0 / 0</output>
<select id="rate" aria-label="回放速度"><option value="200">5 帧/秒</option><option selected value="100">10 帧/秒</option><option value="50">20 帧/秒</option></select>
</div>
<article id="panel">等待首帧…</article>
<footer>实时模式显示最新完成的仿真步。拖动时间轴可逐帧回看，选择历史计划可查看规划时刻。位置相对主车，图标大小仅作示意。</footer>
</main><script>
const el=id=>document.getElementById(id);
const menu=el('history'), panel=el('panel'), seek=el('seek'), play=el('play');
let at=0, current=0, count=0, playing=false, revision=0, lastPlan=-1, previous='', ended=false;
function move(index,run=false){
  at=index; playing=run; menu.value=''; revision++;
}
el('live').onclick=()=>move(0);
seek.oninput=()=>move(Number(seek.value));
menu.onchange=()=>{at=0;playing=false;revision++};
play.onclick=()=>{
  if(menu.value || (!playing && (at || ended))) move(current>=count ? 1 : current,true);
  else move(current);
};
async function loadPacket(at,plan){
  const res=await fetch('/plans?at='+at+'&plan='+plan,{cache:'no-store'});
  if(!res.ok)throw Error();
  return res.json();
}
async function poll(){
  const ticket=revision, plan=menu.value;
  try {
    const packet=await loadPacket(at,plan);
    if(ticket!==revision) return;
    if(el('file').textContent!==packet.file)lastPlan=-1;
    el('file').textContent=packet.file;
    ended=['已结束','已中断'].includes(packet.status);
    count=packet.count;current=packet.index;
    const newest=packet.rows[0]?.id || 0;
    if(lastPlan!==newest){
      lastPlan=newest;
      const keep=menu.selectedOptions[0];
      menu.replaceChildren(new Option('仿真时间轴',''));
      for(const row of packet.rows)menu.add(new Option(row.title,String(row.id)));
      if(plan && !packet.rows.some(v=>String(v.id)===plan))menu.add(keep);
      menu.value=plan;
    }
    if(previous!==packet.html){
      const open=panel.querySelector('details[open]');
      panel.innerHTML=previous=packet.html;
      if(open && panel.querySelector('details'))panel.querySelector('details').open=true;
    }
    seek.disabled=play.disabled=!count;
    seek.max=Math.max(1,count);seek.value=current;
    el('counter').textContent=(plan?'—':current)+' / '+count;
    if(playing && current>=count)playing=false;
    const following=!plan && !at;
    play.textContent=playing || (following && !ended)?'暂停':(current>=count?'从头播放':'播放');
    el('status').textContent='● '+(plan?'历史计划':playing?'逐帧回放':at?'已暂停':packet.status);
    if(playing)at=current+1;
  } catch(e){document.getElementById('status').textContent='连接中断，正在重试'}
  finally{setTimeout(poll,playing?Number(el('rate').value):100)}
}
poll();
</script></html>"""


def resolve_log(run):
    if run:
        return run if run.suffix == '.jsonl' else run / 'plans.jsonl'
    configs = sorted(Path('runs/traffic_ppo').glob('*/config.json'), key=lambda p: p.stat().st_mtime,
                     reverse=True)
    for cfg in configs:
        try:
            if json.loads(cfg.read_text(encoding='utf8')).get('policy') == 'qwen_residual':
                return cfg.with_name('plans.jsonl')
        except (OSError, ValueError):
            continue
    raise SystemExit('未找到 Qwen 运行目录，请传入训练打印的 run 路径。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', type=Path, help='Run directory or plans.jsonl, default latest Qwen run')
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    path = resolve_log(args.run)
    if not path.parent.is_dir():
        parser.error(f'Run directory does not exist: {path.parent}')
    timeline = Timeline(path)
    lock = Lock()
    next_scan = 0.

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal timeline, next_scan
            url = urlsplit(self.path)
            if url.path == '/' and timeline.map_file.is_file():
                self.send_response(302)
                self.send_header('Location', '/map')
                self.end_headers()
                return
            if url.path == '/map' and timeline.map_file.is_file():
                body = (Path(__file__).parent / 'python_onsite/dashboard.html').read_bytes()
                kind = 'text/html'
            elif url.path in ('/api/map', '/api/route', '/api/replay') and timeline.map_file.is_file():
                query = parse_qs(url.query)
                try:
                    with lock:
                        if url.path == '/api/map':
                            body = timeline.map_file.read_bytes()
                        elif url.path == '/api/route':
                            body = json.dumps(timeline.route(query['id'][0])).encode()
                        else:
                            at = max(0, int(query.get('at', ['0'])[0]))
                            body = json.dumps(timeline.replay(at)).encode()
                except (KeyError, ValueError, FileNotFoundError):
                    self.send_error(400)
                    return
                kind = 'application/json'
            elif url.path in ('/', '/selection'):
                body = PAGE.encode('utf8')
                kind = 'text/html'
            elif url.path == '/plans':
                query = parse_qs(url.query)
                try:
                    at = max(0, int(query.get('at', ['0'])[0]))
                    plan = max(0, int(query.get('plan', ['0'])[0]))
                except ValueError:
                    self.send_error(400)
                    return
                with lock:
                    if not args.run and not timeline.map_file.is_file() and not at and not plan and time.monotonic() >= next_scan:
                        next_scan = time.monotonic() + 2
                        latest = resolve_log(None)
                        if latest != timeline.log.path:
                            timeline = Timeline(latest)
                            print('切换运行目录', latest, flush=True)
                    data = timeline.packet(at, plan)
                body = json.dumps(data, ensure_ascii=False).encode('utf8')
                kind = 'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', kind + '; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        print(f'http://127.0.0.1:{server.server_port}/   {path}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
