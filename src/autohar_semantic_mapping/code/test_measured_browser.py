"""CPU-only owned Firefox profile checks the actual viewer and parameter report."""
from pathlib import Path
import base64,json,os,socket,subprocess,threading,time,sys
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
ROOT=Path(__file__).resolve().parents[1]
from browser_rpc import Marionette
qa=ROOT/'results/browser_check_revision_20261028T130517Z';qa.mkdir(exist_ok=True);profile=qa/'profile';profile.mkdir(exist_ok=True)
for port in [2889,8843]:
    s=socket.socket();s.bind(('127.0.0.1',port));s.close()
fixture=json.loads((ROOT/'evidence/viewer_fixture.json').read_text())
page=(ROOT/'code/viewer.html').read_text().replace('</script></html>','</script><script>'+(ROOT/'code/reference_view.js').read_text()+'</script></html>')
page=page.replace('<script>','<script>window.pageErrors=[];window.addEventListener("error",e=>pageErrors.push(e.message));</script><script>',1)
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_GET(self):
        if self.path=='/':data=page.encode();mime='text/html;charset=utf-8'
        elif self.path.startswith('/state'):data=json.dumps(fixture).encode();mime='application/json'
        elif self.path.startswith('/original.jpg') or self.path.startswith('/overlay.jpg'):
            data=base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+j2l0AAAAASUVORK5CYII=');mime='image/png'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',mime);self.end_headers();self.wfile.write(data)
server=ThreadingHTTPServer(('127.0.0.1',8843),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
(profile/'user.js').write_text('user_pref("marionette.port",2889);\nuser_pref("layers.acceleration.disabled",true);\nuser_pref("gfx.webrender.all",false);')
log=(qa/'firefox.log').open('w')
proc=subprocess.Popen(['nice','-n','10','firefox','--headless','--no-remote','--profile',str(profile),'--marionette'],env=dict(os.environ,MOZ_WEBRENDER='0',MOZ_WEBRENDER_FORCE_DISABLE='1',LIBGL_ALWAYS_SOFTWARE='1',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='-1'),stdout=log,stderr=log)
client=None;results=[]
def check(name,condition):
    results.append(dict(name=name,passed=bool(condition)))
    if not condition:raise AssertionError(name)
def pjs(code):
    payload='document.body.dataset.qaResult=JSON.stringify((()=>{'+code+'})());'
    return client.js('const s=document.createElement("script");s.textContent='+json.dumps(payload)+';document.documentElement.appendChild(s);s.remove();return JSON.parse(document.body.dataset.qaResult);')
def shot(name):(qa/name).write_bytes(base64.b64decode(client.call('WebDriver:TakeScreenshot',dict(full=False))))
try:
    for _ in range(120):
        try:client=Marionette(2889);break
        except OSError:time.sleep(.1)
    if client is None:raise RuntimeError('Browser not available')
    client.call('WebDriver:NewSession',{});client.call('WebDriver:SetWindowRect',dict(width=1360,height=1100))
    client.call('WebDriver:Navigate',dict(url=(ROOT/'results/parameter_report.html').as_uri()))
    check('measured report loaded and two tracked shapes visible',client.js('return document.getElementById("top").querySelectorAll("polygon").length===4 && document.getElementById("top").textContent.includes("2.8 m");'))
    check('new rear extent is rendered without moving the reference',client.js('const d=JSON.parse(document.getElementById("payload").textContent).vehicle;const body=document.getElementById("top").querySelector("polygon");return d.bounds_C_m.body[0]===-2 && d.overall_length_m===5.4 && document.body.textContent.includes("5.4 m") && Math.abs(Math.max(...Array.from(body.points).map(p=>p.y))-489)<1e-9;'))
    check('heading diagram remains inside the view through a full turn',client.js('const slider=document.getElementById("yaw");let ok=true;for(let d=-180;d<=180;d+=10){slider.value=d;slider.dispatchEvent(new Event("input"));for(const p of document.querySelectorAll("#heading polygon,#heading polyline")){for(const q of Array.from(p.points)){if(q.x<0||q.x>500||q.y<0||q.y>390)ok=false;}}}slider.value=0;slider.dispatchEvent(new Event("input"));return ok;'))
    check('report default heading agrees with independent offset',client.js('return document.getElementById("offset").textContent.includes("东 -1.600 m，北 -0.250 m");'))
    shot('parameter_report.png')
    client.js('document.querySelector("[data-yaw=\\"90\\"]").click();return true;')
    check('heading control rotates body offset to north correctly',client.js('return document.getElementById("offset").textContent.includes("东 0.250 m，北 -1.600 m");'))
    client.call('WebDriver:SetWindowRect',dict(width=500,height=1000))
    check('report narrow layout does not overflow',client.js('return document.documentElement.scrollWidth<=innerWidth;'))
    client.call('WebDriver:SetWindowRect',dict(width=1360,height=1100))
    client.call('WebDriver:Navigate',dict(url='http://127.0.0.1:8843/'))
    time.sleep(.5)
    check('actual viewer selects measured vehicle reference and displays label',client.js('return document.getElementById("poseReference").value==="vehicle" && document.getElementById("referenceInfo").textContent.includes("车辆接地中心 C");'))
    check('viewer has measured polygons and no JavaScript errors',pjs('return meta.latest_reference.vehicle_geometry.polygons_enu_m.left_track.length===4 && pageErrors.length===0;'))
    pjs('scale=60;cx=meta.latest_reference.points.vehicle[0];cy=meta.latest_reference.points.vehicle[1];viewportInitialized=true;draw();return true;')
    shot('viewer_measured_geometry.png')
    pjs('refSelect.value="cutter";refSelect.dispatchEvent(new Event("change"));return true;')
    check('switching to cutting reference keeps actual pose values',pjs('return document.getElementById("referenceInfo").textContent.includes("刀刃中心") && Math.abs(pose[0]-meta.latest_reference.points.cutter[0])<1e-12;'))
    pjs('refTime.value="map";refTime.dispatchEvent(new Event("change"));return true;')
    check('map and latest pose times remain separate',pjs('return Math.abs(pose[3]-meta.map_reference.source_time_s)<1e-12 && meta.map_reference.stamp_ns_text!==meta.latest_reference.stamp_ns_text;'))
finally:
    (ROOT/'evidence/browser_check.json').write_text(json.dumps(dict(passed=len(results)==10 and all(x['passed'] for x in results),checks=results,rendering='CPU software, isolated Firefox profile',map_image_is_synthetic_wiring_fixture=True),ensure_ascii=False,indent=2))
    if client:
        try:client.call('Marionette:Quit',dict(flags=['eAttemptQuit']))
        except Exception:pass
        client.socket.close()
    try:proc.wait(timeout=10)
    except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=5)
    server.shutdown();server.server_close();log.close()
print(json.dumps(dict(passed=len(results),output=str(qa))))
