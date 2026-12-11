"""Exercise actual Firefox playback/seek/rate in an owned, isolated profile."""
from pathlib import Path
import base64,json,os,socket,subprocess,time

ROOT=Path(__file__).resolve().parents[1]

class Marionette:
    def __init__(self,port):
        self.socket=socket.create_connection(('127.0.0.1',port),timeout=10);self.socket.settimeout(25);self.seq=0
        self.hello=self.receive()
    def receive(self):
        size=b''
        while True:
            c=self.socket.recv(1)
            if not c:raise RuntimeError('Browser connection closed')
            if c==b':':break
            size+=c
        data=b''
        while len(data)<int(size):data+=self.socket.recv(int(size)-len(data))
        return json.loads(data)
    def call(self,name,args=None):
        self.seq+=1;data=json.dumps([0,self.seq,name,args or {}]).encode()
        self.socket.sendall(str(len(data)).encode()+b':'+data)
        while True:
            result=self.receive()
            if result[0]==1 and result[1]==self.seq:break
        if result[2]:raise RuntimeError(str(result[2]))
        value=result[3]
        return value.get('value',value) if isinstance(value,dict) else value
    def js(self,script):return self.call('WebDriver:ExecuteScript',dict(script=script,args=[],newSandbox=False,sandbox='default'))

def main():
    profile=ROOT/'evidence/player_firefox';profile.mkdir(exist_ok=True)
    port=2839
    # Refuse a collision without interfering with the existing listener.
    test=socket.socket();test.bind(('127.0.0.1',port));test.close()
    (profile/'user.js').write_text('user_pref("marionette.port",2839);\nuser_pref("media.autoplay.default",0);\nuser_pref("browser.shell.checkDefaultBrowser",false);\n')
    log=(ROOT/'evidence/player_firefox.log').open('w')
    proc=subprocess.Popen(['firefox','--headless','--no-remote','--profile',str(profile),'--marionette'],
        env=dict(os.environ,MOZ_WEBRENDER='0',LIBGL_ALWAYS_SOFTWARE='1'),stdout=log,stderr=subprocess.STDOUT)
    client=None
    try:
        for _ in range(100):
            if proc.poll() is not None:raise RuntimeError('Owned browser exited')
            try:client=Marionette(port);break
            except ConnectionRefusedError:time.sleep(.1)
        if client is None:raise RuntimeError('Owned browser did not start')
        client.call('WebDriver:NewSession',{'capabilities':{'alwaysMatch':{'acceptInsecureCerts':True}}})
        client.call('WebDriver:SetWindowRect',dict(width=1440,height=1400))
        client.call('WebDriver:Navigate',dict(url=(ROOT/'results/player_qa/report.html').as_uri()))
        for _ in range(50):
            state=client.js("const v=document.getElementById('movie');return {ready:v.readyState,duration:v.duration,error:v.error?.message,rate:v.playbackRate,metricsHidden:!document.body.innerText.toLowerCase().includes('miou')}")
            if state['ready']>=2:break
            time.sleep(.1)
        assert state['ready']>=2 and abs(state['duration']-8)<.1 and state['metricsHidden'],state
        client.js("const s=document.getElementById('speed');s.value='2';s.dispatchEvent(new Event('change'));document.getElementById('play').click();")
        time.sleep(1.2)
        played=client.js("const v=document.getElementById('movie');return {rate:v.playbackRate,time:v.currentTime,paused:v.paused}")
        assert played['rate']==2 and played['time']>1 and not played['paused'],played
        client.js("document.getElementById('play').click();const s=document.getElementById('seek');s.value='5';s.dispatchEvent(new Event('input'));")
        time.sleep(.3)
        sought=client.js("const v=document.getElementById('movie');return {time:v.currentTime,paused:v.paused}")
        assert abs(sought['time']-5)<.1 and sought['paused'],sought
        client.js("const s=document.getElementById('speed');s.value='0.5';s.dispatchEvent(new Event('change'));document.getElementById('forward').click();")
        clamped=client.js("const v=document.getElementById('movie');return {rate:v.playbackRate,time:v.currentTime,duration:v.duration}")
        assert clamped['rate']==.5 and clamped['time']<=clamped['duration'],clamped
        client.js("const v=document.getElementById('movie');v.currentTime=5;")
        time.sleep(.2)
        shot=client.call('WebDriver:TakeScreenshot',dict(full=True))
        (ROOT/'evidence/player_ui.png').write_bytes(base64.b64decode(shot))
        result=dict(passed=True,initial=state,played_2x=played,seek_5s=sought,rate_half_and_clamp=clamped,
            current_program_touched=False,isolated_browser_profile=str(profile))
        (ROOT/'evidence/player_ui_test.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False))
    finally:
        if client:
            try:client.call('Marionette:Quit',dict(flags=['eForceQuit']))
            except Exception:pass
            client.socket.close()
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=5)
        log.close()

if __name__=='__main__':main()
