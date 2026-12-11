"""Exercise finished local media without touching the user's browser."""
from test_video_player import Marionette
from pathlib import Path
import base64,json,os,socket,subprocess,time

ROOT=Path(__file__).resolve().parents[1]


def main():
    profile=ROOT/'evidence/gallery_firefox';profile.mkdir(exist_ok=False);port=2849
    test=socket.socket();test.bind(('127.0.0.1',port));test.close()
    (profile/'user.js').write_text(f'user_pref("marionette.port",{port});\nuser_pref("media.autoplay.default",0);\n')
    log=(ROOT/'evidence/gallery_firefox.log').open('w')
    proc=subprocess.Popen(['firefox','--headless','--no-remote','--profile',str(profile),'--marionette'],
        env=dict(os.environ,MOZ_WEBRENDER='0',LIBGL_ALWAYS_SOFTWARE='1'),stdout=log,stderr=subprocess.STDOUT)
    client=None
    try:
        for _ in range(100):
            if proc.poll() is not None:raise RuntimeError('Owned browser exited')
            try:client=Marionette(port);break
            except ConnectionRefusedError:time.sleep(.1)
        assert client is not None
        client.call('WebDriver:NewSession',{'capabilities':{'alwaysMatch':{'acceptInsecureCerts':True}}})
        client.call('WebDriver:SetWindowRect',dict(width=1440,height=1200))
        client.call('WebDriver:Navigate',dict(url=(ROOT/'results/downloads/index.html').as_uri()))
        for _ in range(100):
            state=client.js("const v=document.getElementById('movie');return {ready:v.readyState,duration:v.duration,scenes:document.querySelectorAll('details.animation').length,downloads:document.querySelectorAll('a[download]').length,noUnrequestedMetric:!document.body.innerText.toLowerCase().includes('miou')}")
            if state['ready']>=2:break
            time.sleep(.1)
        assert state['ready']>=2 and abs(state['duration']-2244.7)<.1 and state['scenes']==8 and state['downloads']==59 and state['noUnrequestedMetric'],state
        dates=client.js("return [...document.querySelectorAll('tbody tr')].map(r=>r.children[1].innerText)")
        assert len(dates)==8 and len(set(dates))==8,dates
        client.js("const s=document.getElementById('seek');s.value='600';s.dispatchEvent(new Event('input'));const r=document.getElementById('speed');r.value='2';r.dispatchEvent(new Event('change'));document.getElementById('play').click();")
        time.sleep(1.5)
        played=client.js("const v=document.getElementById('movie');return {rate:v.playbackRate,time:v.currentTime,paused:v.paused}")
        assert played['rate']==2 and played['time']>601 and not played['paused'],played
        client.js("document.getElementById('play').click();")
        (ROOT/'evidence/gallery_ui.png').write_bytes(base64.b64decode(client.call('WebDriver:TakeScreenshot',dict(full=False))))
        client.js("const d=document.querySelector('details.animation');d.open=true;d.scrollIntoView();")
        for _ in range(100):
            gif=client.js("const d=document.querySelector('details.animation'),i=d.querySelector('img');return {open:d.open,width:i.naturalWidth,loaded:i.complete,previewHidden:getComputedStyle(d.nextElementSibling).display==='none'}")
            if gif['loaded'] and gif['width']==1280:break
            time.sleep(.1)
        assert gif['open'] and gif['loaded'] and gif['width']==1280 and gif['previewHidden'],gif
        (ROOT/'evidence/gif_ui.png').write_bytes(base64.b64decode(client.call('WebDriver:TakeScreenshot',dict(full=False))))
        result=dict(passed=True,initial=state,acquisition_dates=dates,video_2x_play=played,gif_open=gif,isolated_browser=True)
        (ROOT/'evidence/gallery_ui_test.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result))
    finally:
        if client:
            try:client.call('Marionette:Quit',dict(flags=['eForceQuit']))
            except Exception:pass
            client.socket.close()
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=5)
        log.close()


if __name__=='__main__':main()
