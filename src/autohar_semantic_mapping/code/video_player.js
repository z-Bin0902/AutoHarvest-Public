'use strict';
const movie=document.getElementById('movie'),speed=document.getElementById('speed'),seek=document.getElementById('seek');
const play=document.getElementById('play'),time=document.getElementById('time'),metrics=document.getElementById('playMetrics');
const error=document.getElementById('mediaError');
function format(s){s=Number.isFinite(s)?Math.max(0,s):0;return `${Math.floor(s/60).toString().padStart(2,'0')}:${Math.floor(s%60).toString().padStart(2,'0')}`}
function toggle(){if(movie.paused){movie.play().catch(e=>{error.hidden=false;error.textContent='播放未开始：'+e.message})}else movie.pause()}
function jump(delta){if(Number.isFinite(movie.duration))movie.currentTime=Math.max(0,Math.min(movie.duration,movie.currentTime+delta))}
function refresh(){seek.value=movie.currentTime;time.textContent=format(movie.currentTime)+' / '+format(movie.duration);play.textContent=movie.paused?'播放':'暂停'}
play.onclick=toggle;document.getElementById('back').onclick=()=>jump(-10);document.getElementById('forward').onclick=()=>jump(10);
speed.onchange=()=>{movie.playbackRate=Number(speed.value);metrics.textContent=`视频编码 10 fps · ${movie.playbackRate}×`};
movie.onratechange=()=>{speed.value=String(movie.playbackRate);metrics.textContent=`视频编码 10 fps · ${movie.playbackRate}×`};
seek.oninput=()=>{if(Number.isFinite(movie.duration))movie.currentTime=Math.min(movie.duration,Number(seek.value));refresh()};
movie.ontimeupdate=refresh;movie.onplay=refresh;movie.onpause=refresh;
movie.onloadedmetadata=()=>{seek.max=movie.duration;refresh()};
document.getElementById('fullscreen').onclick=()=>movie.requestFullscreen?.();
document.addEventListener('keydown',e=>{if(['INPUT','SELECT','BUTTON'].includes(document.activeElement?.tagName))return;if(e.code==='Space'){e.preventDefault();toggle()}else if(e.code==='ArrowLeft'){e.preventDefault();jump(-10)}else if(e.code==='ArrowRight'){e.preventDefault();jump(10)}});
movie.onerror=()=>{error.hidden=false;error.textContent='视频加载失败，请下载 MP4，或用 README 中的本地播放器命令打开。'};
let frames=[],lastUpdate=0;
if(movie.requestVideoFrameCallback){
  const tick=(now,metadata)=>{
    frames.push([now,metadata.presentedFrames]);frames=frames.filter(x=>now-x[0]<2000);
    if(now-lastUpdate>800&&frames.length>1){const first=frames[0],last=frames[frames.length-1];
      const fps=1000*(last[1]-first[1])/(last[0]-first[0]);metrics.textContent=`视频编码 10 fps · ${movie.playbackRate}× · 呈现约 ${fps.toFixed(1)} fps`;lastUpdate=now}
    movie.requestVideoFrameCallback(tick);
  };movie.requestVideoFrameCallback(tick);movie.addEventListener('seeking',()=>{frames=[]});movie.addEventListener('pause',()=>{frames=[]});
}
