"""Isolated headless browser, exercising the actual running replay viewer."""
from test_video_player import Marionette
from pathlib import Path
import argparse,base64,json,os,socket,subprocess,time,urllib.request

ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--url',default='http://127.0.0.1:8809');args=ap.parse_args()
    profile=ROOT/'evidence'/('live_view_firefox_'+str(time.time_ns()));profile.mkdir(exist_ok=False);port=2859
    test=socket.socket();test.bind(('127.0.0.1',port));test.close()
    (profile/'user.js').write_text(f'user_pref("marionette.port",{port});\n')
    log=(ROOT/'evidence/live_view_browser.log').open('w')
    proc=subprocess.Popen(['firefox','--headless','--no-remote','--profile',str(profile),'--marionette'],
        env=dict(os.environ,MOZ_WEBRENDER='0',LIBGL_ALWAYS_SOFTWARE='1'),stdout=log,stderr=subprocess.STDOUT)
    client=None
    try:
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            try:
                with urllib.request.urlopen(args.url+'/state',timeout=1) as f:s=json.load(f)
                if s['seq']>=3:break
            except Exception:pass
            time.sleep(.2)
        else:raise RuntimeError('Replay viewer did not produce map updates')
        for _ in range(100):
            if proc.poll() is not None:raise RuntimeError('Owned browser exited')
            try:client=Marionette(port);break
            except ConnectionRefusedError:time.sleep(.1)
        assert client is not None
        client.call('WebDriver:NewSession',{'capabilities':{'alwaysMatch':{'acceptInsecureCerts':True}}})
        client.call('WebDriver:SetWindowRect',dict(width=1500,height=1150))
        client.call('WebDriver:Navigate',dict(url=args.url))
        probe="const c=document.getElementById('map'),r=document.getElementById('referenceInfo');return {...JSON.parse(c.dataset.viewport||'{}'),...JSON.parse(r.dataset.state||'{}'),text:r.textContent}"
        for _ in range(100):
            try:a=client.js(probe)
            except Exception as exc:a={'error':str(exc)}
            if a.get('initialized') and a.get('seq',0)>0:break
            time.sleep(.1)
        assert a['mode']=='latest' and a['initialized'],a
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            b=client.js(probe)
            if b['seq']>=a['seq']+10:break
            time.sleep(.2)
        assert b['seq']>=a['seq']+10,(a,b)
        for key in ['scale','cx','cy']:assert a[key]==b[key],(key,a,b)
        client.js("document.getElementById('map').dispatchEvent(new WheelEvent('wheel',{deltaY:-100,cancelable:true}));")
        zoom=client.js(probe);assert zoom['scale']>b['scale']
        time.sleep(1.5);zoom_later=client.js(probe)
        assert zoom_later['scale']==zoom['scale']
        client.js("document.getElementById('fit').click();")
        fit=client.js(probe);time.sleep(.6);fit_later=client.js(probe)
        for key in ['scale','cx','cy']:assert fit[key]==fit_later[key]
        screenshot=client.call('WebDriver:TakeScreenshot',dict(full=False))
        (ROOT/'evidence/live_view_ui.png').write_bytes(base64.b64decode(screenshot))
        result=dict(passed=True,initial=a,after_ten_map_updates=b,user_zoom=zoom,
            after_user_zoom=zoom_later,manual_fit=fit,after_manual_fit=fit_later,
            existing_browser_touched=False)
        (ROOT/'evidence/live_view_test.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps(result,ensure_ascii=False),flush=True)
    finally:
        if client:
            try:client.call('Marionette:Quit',dict(flags=['eForceQuit']))
            except Exception:pass
            client.socket.close()
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=5)
        log.close()

if __name__=='__main__':main()
