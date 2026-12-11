"use strict";
const D = window.SIM_DATA, M = D.meta, $ = id => document.getElementById(id), v = $('video');
const N = D.states.length, stateAt = i => D.states.charCodeAt(Math.max(0, Math.min(N - 1, i))) - 48;
const mm = t => String(Math.floor(t / 60)).padStart(2, '0') + ':' + String(Math.floor(t % 60)).padStart(2, '0');
// merge same-state segments split by brief (< 2 s) interruptions, then keep the >= 2 s ones
const events = [];
for (const s of D.segments) {
  const last = events[events.length - 1];
  if (last && last.s === s.s && s.t0 - last.t1 < 2) { last.t1 = s.t1; continue; }
  if (s.t1 - s.t0 < 2) continue;
  events.push({ ...s });
}

function drawTimeline() {
  const c = $('timeline'), g = c.getContext('2d'), w = c.width;
  for (const s of D.segments) { g.fillStyle = M.colors[s.s]; g.fillRect(s.t0 / M.duration_s * w, 0, Math.max(1, (s.t1 - s.t0) / M.duration_s * w), c.height); }
}
function drawSpark() {
  const c = $('spark'), g = c.getContext('2d'), w = c.width, h = c.height, mid = h / 2, k = (h / 2 - 6) / 1.2;
  g.fillStyle = '#1c2d45'; g.fillRect(0, 0, w, h); g.strokeStyle = '#3c536e'; g.beginPath(); g.moveTo(0, mid); g.lineTo(w, mid); g.stroke();
  const step = Math.max(1, Math.floor(N / w));
  for (const [key, col] of [['va', 'rgba(220,230,240,.75)'], ['v', '#ffdc5a']]) {
    g.strokeStyle = col; g.lineWidth = 1.2; g.beginPath(); let pen = false;
    for (let i = 0; i < N; i += step) { const y = D.series[key][i]; if (y == null) { pen = false; continue; } const X = i / N * w, Y = mid - Math.max(-1.2, Math.min(1.2, y)) * k; pen ? g.lineTo(X, Y) : g.moveTo(X, Y); pen = true; }
    g.stroke();
  }
}
function legend() {
  $('legend').innerHTML = M.labels.map((l, i) => `<span><i class="sw" style="background:${M.colors[i]}"></i>${l}</span>`).join('');
}
function eventsTable() {
  $('events').innerHTML = '<table>' + events.map((s, i) => `<tr data-i="${i}"><td>${mm(s.t0)}</td><td style="color:${M.colors[s.s]};white-space:nowrap">${M.labels[s.s]}</td><td>${(s.t1 - s.t0).toFixed(0)} s</td><td class="muted">${D.reasons[s.r] || ''}</td></tr>`).join('') + '</table>';
  $('events').querySelectorAll('tr').forEach(tr => tr.onclick = () => jump(events[+tr.dataset.i].t0));
}
function stats() {
  const s = D.summary, sim = s.simulation || s, kv = [];
  const fmt = (o, k = 'p50') => o ? (o[k] != null ? o[k] : '—') : '—';
  kv.push(['完成', s.completed === undefined ? '开发模式' : (s.completed ? '整包完成' : '未完成')]);
  if (s.images_segmented) kv.push(['分割 / 入图', `${s.images_segmented.toLocaleString()} 帧 / ${s.map_accepted.toLocaleString()} 次`]);
  kv.push(['决策拍数', `${sim.ticks.toLocaleString()}（${sim.tick_hz} Hz）`]);
  for (const [k, sec] of Object.entries(sim.state_seconds)) kv.push([M.labels[M.states.indexOf(k)], `${sec} s`]);
  kv.push(['转角 / 寻边计划', `${sim.maneuvers.CORNER || 0} / ${sim.maneuvers.SEEK_CROP || 0} 个`]);
  kv.push(['命令最大 v / ω', `${sim.command.v_max} m/s / ${sim.command.w_max_deg_s} °/s`]);
  kv.push(['无原地转向约束', sim.command.no_pivot_constraint_held ? '全程满足' : '有违反']);
  const ha = sim.harvest_alignment;
  kv.push(['实际刀口右端重叠 p5/p50/p95', `${fmt(ha.overlap_actual_m, 'p5')} / ${fmt(ha.overlap_actual_m)} / ${fmt(ha.overlap_actual_m, 'p95')} m（目标 ${ha.target_overlap_m}；规划沿边/行末拍内的录包驾驶员，含其沿已收条带行驶的时段）`]);
  kv.push(['实际相对规划横向偏差 p50/p95', `${fmt(ha.actual_vs_plan_lateral_abs_m)} / ${fmt(ha.actual_vs_plan_lateral_abs_m, 'p95')} m（驾驶员与虚拟规划所选作物边不同，不是定位误差）`]);
  const bd = sim.boundary, un = sim.unknown;
  if (un) kv.push(['车辆 30 m 内未知格（均值 / p95）', `${(un.near_30m_mean * 100).toFixed(2)}% / ${(un.near_30m_fraction.p95 * 100).toFixed(2)}%`]);
  if (bd) {
    kv.push(['不可通行边界（硬约束）', `安全距离 ${bd.required_clearance_m} m；运动中规划进入 ${bd.planned_entry_while_moving_ticks} 拍`]);
    kv.push(['规划路径最小边界余量', `${fmt(bd.planned_path_clearance_when_moving_m, 'p0')} m（p5 ${fmt(bd.planned_path_clearance_when_moving_m, 'p5')} m）`]);
    kv.push(['边界停车 / 录包车辆在安全带内', `${bd.boundary_stop_s} s / ${(bd.recorded_vehicle_inside_band_fraction * 100).toFixed(1)}%`]);
  }
  kv.push(['规划 / 控制耗时 p95', `${fmt(sim.timing_ms.plan, 'p95')} / ${fmt(sim.timing_ms.control, 'p95')} ms`]);
  kv.push(['分割 / 建图耗时 p50', `${fmt(sim.timing_ms.segmentation)} / ${fmt(sim.timing_ms.mapping)} ms`]);
  if (sim.timing_ms.regularize) kv.push(['地图规整 p50/p95（1 Hz）', `${fmt(sim.timing_ms.regularize)} / ${fmt(sim.timing_ms.regularize, 'p95')} ms`]);
  kv.push(['图像→入图可用 p50/p95', `${fmt(sim.latency_s.map_available_after_image)} / ${fmt(sim.latency_s.map_available_after_image, 'p95')} s`]);
  kv.push(['定位位姿时延 p50', `${fmt(sim.latency_s.pose_age)} s`]);
  $('stats').innerHTML = kv.map(([a, b]) => `<div>${a}</div><div>${b}</div>`).join('');
}
function render() {
  const t = v.currentTime || 0, i = Math.floor(t * M.tick_hz), s = stateAt(i);
  $('time').textContent = mm(t) + ' / ' + mm(M.duration_s); $('seek').value = t;
  $('nowState').textContent = M.labels[s]; $('nowState').style.color = M.colors[s];
  $('nowReason').textContent = D.reasons[D.reason_index[Math.min(N - 1, i)]] || '';
  const cur = events.findIndex(e => e.t0 <= t && t < e.t1);
  $('events').querySelectorAll('tr').forEach((tr, k) => tr.classList.toggle('cur', k === cur));
}
function jump(t) { v.currentTime = Math.max(0, Math.min(M.duration_s - .1, t)); render(); }
$('play').onclick = () => v.paused ? v.play() : v.pause();
v.onplay = () => $('play').textContent = '暂停'; v.onpause = () => $('play').textContent = '播放';
$('prev').onclick = () => { const e = [...events].reverse().find(e => e.t0 < v.currentTime - 1); jump(e ? e.t0 : 0); };
$('next').onclick = () => { const e = events.find(e => e.t0 > v.currentTime + .5); if (e) jump(e.t0); };
$('seek').oninput = e => jump(+e.target.value); $('seek').max = M.duration_s;
$('timeline').onclick = e => { const r = e.target.getBoundingClientRect(); jump((e.clientX - r.left) / r.width * M.duration_s); };
$('rate').onchange = e => v.playbackRate = +e.target.value;
v.ontimeupdate = render; v.onseeked = render;
const deepLink = () => { const t = +(new URLSearchParams(location.hash.slice(1)).get('t') || 0); if (t) jump(t); };
v.onloadedmetadata = deepLink;
const G = M.geometry;
if (G) $('cutterText').textContent = `（${G.measured || ''} 实测：刀刃 X=${G.cutter_x.toFixed(2)} m，左右端 Y=${G.left_y.toFixed(2)} / ${G.right_y.toFixed(2)} m，割幅 ${G.width.toFixed(2)} m）`;
legend(); drawTimeline(); drawSpark(); eventsTable(); stats(); render();
if (v.readyState >= 1) deepLink();
window.viewer = { jump, render, data: D };
