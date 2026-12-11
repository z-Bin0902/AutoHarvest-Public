// Map-time and latest pose are distinct. No coordinate sign depends on travel direction.
const referenceControls=document.createElement('div');referenceControls.className='bar';
referenceControls.innerHTML='<label>定位点 <select id="poseReference"><option value="vehicle">车辆接地中心 C</option><option value="cutter">刀刃中心</option><option value="imu">IMU 原点</option><option value="lidar">雷达原点</option><option value="antenna">左天线（融合推算）</option></select></label><label>时间 <select id="poseTime"><option value="map">与地图帧同一时刻</option><option value="latest">最新定位时刻</option></select></label>';
canvas.before(referenceControls);
const refSelect=document.getElementById('poseReference'),refTime=document.getElementById('poseTime');
const referenceInfo=document.createElement('div');referenceInfo.id='referenceInfo';
referenceInfo.style.cssText='padding:10px 15px;line-height:1.8;color:#f1d88d;white-space:pre-line';
document.getElementById('metrics').after(referenceInfo);
const leverCaption=document.createElement('p');leverCaption.textContent='杆臂放大示意：金色点为左天线，白色箭头为所选参考点。东向右、北向上。天线点由融合位姿推算，不是独立 GNSS 真值。';
const leverCanvas=document.createElement('canvas');leverCanvas.width=520;leverCanvas.height=420;
leverCanvas.style.cssText='display:block;width:260px;height:210px;margin:0 auto;background:#101a26';
document.querySelector('aside').append(leverCaption,leverCanvas);
document.getElementById('note').textContent+=' C 为两条履带接地中心的中点。车身、履带和刀刃按实测尺寸随完整姿态变换，地面外形不代表碰撞代价地图。';
document.querySelector('h1').textContent='田间语义地图 · 双履带实测参数';
function drawVehicleFootprint(polygons){
 const colors={body:'#dbe7f2',left_track:'#9eb8c9',right_track:'#9eb8c9',header:'#f5c158',cutting_line:'#ff9326'};
 for(const [name,points] of Object.entries(polygons)){
  ctx.beginPath();points.forEach((p,i)=>{const x=canvas.width/2+(p[0]-cx)*scale,y=canvas.height/2-(p[1]-cy)*scale;i?ctx.lineTo(x,y):ctx.moveTo(x,y)});
  if(name!=='cutting_line')ctx.closePath();
  ctx.strokeStyle=colors[name]||'#dbe7f2';ctx.lineWidth=(name==='cutting_line'?2:1)*(devicePixelRatio||1);ctx.stroke();
 }
}
let referenceDefaultsSet=false;
const originalMapDraw=draw;
function referenceArrow(g,x,y,yaw,size=1){g.save();g.translate(x,y);g.rotate(-yaw);g.scale(size,size);g.beginPath();g.moveTo(14,0);g.lineTo(-9,-7);g.lineTo(-5,0);g.lineTo(-9,7);g.closePath();g.fillStyle='white';g.strokeStyle='#141b23';g.lineWidth=2;g.fill();g.stroke();g.restore()}
draw=function(){
  if(!referenceDefaultsSet&&meta.default_reference){refSelect.value=meta.default_reference;refTime.value=meta.default_pose_time||'map';referenceDefaultsSet=true}
  const r=refTime.value==='map'?meta.map_reference:meta.latest_reference,key=refSelect.value;
  // The original map renderer now receives the explicitly selected reference,
  // at exactly the selected source time. Missing support never uses latest as fallback.
  const p=r?.points[key];pose=p?[p[0],p[1],r.yaw_rad,r.source_time_s,r.chain]:null;
  originalMapDraw();
  if(r?.vehicle_geometry)drawVehicleFootprint(r.vehicle_geometry.polygons_enu_m);
  canvas.dataset.viewport=JSON.stringify({scale,cx,cy,initialized:viewportInitialized});
  referenceInfo.dataset.state=JSON.stringify({seq,mode:refTime.value,quality:meta.pose_quality,map:meta.map_reference?.source_time_s,latest:meta.latest_reference?.source_time_s});
  const last=meta.map_reference?.points[key];
  if(last){ctx.strokeStyle='#f2c04d';ctx.lineWidth=2*(devicePixelRatio||1);ctx.beginPath();ctx.arc(canvas.width/2+(last[0]-cx)*scale,canvas.height/2-(last[1]-cy)*scale,10*(devicePixelRatio||1),0,2*Math.PI);ctx.stroke()}
  uiStatus.textContent=`地图单次计算 ${(meta.mapping?.map_worker_ms||0).toFixed(1)} ms；所选定位时间 ${r?r.source_time_s.toFixed(2):'—'} 秒（从原包起点计）。频率为最近约 6 秒浏览器观察值，正式统计见保存报告。`;
  const g=leverCanvas.getContext('2d');g.clearRect(0,0,520,420);g.strokeStyle='#425469';g.beginPath();g.moveTo(30,210);g.lineTo(490,210);g.moveTo(260,30);g.lineTo(260,390);g.stroke();g.fillStyle='#b5c8d8';g.font='23px system-ui';g.fillText('E →',445,200);g.fillText('N ↑',273,40);
  if(!r||!p){referenceInfo.textContent='所选时刻暂无有效位姿：'+(meta.pose_quality?.reason||meta.reference_error||'等待定位')+'。金圈仍表示最后入图位置。';return}
  const a=r.points.antenna,d=r.offset_from_antenna_enu[key],dpr=devicePixelRatio||1;
  ctx.strokeStyle='#f2c04d';ctx.setLineDash([4*dpr,3*dpr]);ctx.beginPath();ctx.moveTo(canvas.width/2+(a[0]-cx)*scale,canvas.height/2-(a[1]-cy)*scale);ctx.lineTo(canvas.width/2+(p[0]-cx)*scale,canvas.height/2-(p[1]-cy)*scale);ctx.stroke();ctx.setLineDash([]);
  ctx.fillStyle='#f2c04d';ctx.beginPath();ctx.arc(canvas.width/2+(a[0]-cx)*scale,canvas.height/2-(a[1]-cy)*scale,3*dpr,0,2*Math.PI);ctx.fill();
  const leverScale=Math.min(220,165/Math.max(.1,Math.hypot(d[0],d[1])));
  g.fillStyle='#f2c04d';g.beginPath();g.arc(260,210,8,0,2*Math.PI);g.fill();g.strokeStyle='#f2c04d';g.setLineDash([6,5]);g.beginPath();g.moveTo(260,210);g.lineTo(260+d[0]*leverScale,210-d[1]*leverScale);g.stroke();g.setLineDash([]);referenceArrow(g,260+d[0]*leverScale,210-d[1]*leverScale,r.yaw_rad,1.5);
  referenceInfo.textContent=`定位点：${r.labels[key]}；${refTime.value==='map'?'与地图帧同一时刻':'最新定位时刻'}\nENU 位置：东 ${p[0].toFixed(3)} / 北 ${p[1].toFixed(3)} / 上 ${p[2].toFixed(3)} m\n相对左天线的世界偏移：东 ${d[0].toFixed(3)} / 北 ${d[1].toFixed(3)} / 上 ${d[2].toFixed(3)} m；车头 ENU 航向 ${(r.yaw_rad*180/Math.PI).toFixed(1)}°\n位姿链 ${r.chain} · 源时间 ${r.stamp_ns_text} ns`;
  referenceInfo.textContent+=`\n白箭头：所选定位；金圈：最后入图位置 ${meta.map_reference?.source_time_s?.toFixed(2)??'—'} 秒。\n当前定位入图：${meta.pose_quality?.map_eligible?'允许':'暂缓'} · ${meta.pose_quality?.reason??'无质量信息'}。地图尺度固定，可手动缩放。`;
};
refSelect.onchange=draw;refTime.onchange=draw;
// The base page registered its original draw function before this extension.
// Rebind mode changes and paint now, without waiting for the next HTTP poll.
document.getElementById('mode').onchange=draw;
draw();
