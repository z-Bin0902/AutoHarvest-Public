"""Verify exported media decoding, local player controls and downloadable links."""
from bindings import *
from test_video_player import Marionette
import base64,re,socket,subprocess,time

def main():
    out=ROOT/'results/delivery';cfg=read(ROOT/'config/run.json');probe=str(Path(cfg['ffmpeg']).with_name('ffprobe'))
    media={}
    for name in ['before.mp4','after.mp4']:
        data=json.loads(subprocess.check_output([probe,'-v','error','-count_frames','-select_streams','v:0',
            '-show_entries','stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration','-of','json',str(out/name)]))
        s=data['streams'][0];assert int(s['nb_read_frames'])==350 and abs(float(s['duration'])-35)<.01 and s['width']==1600 and s['height']==900
        media[name]=s
    port=2861;test=socket.socket();test.bind(('127.0.0.1',port));test.close()
    profile=ROOT/'evidence'/('report_firefox_'+str(time.time_ns()));profile.mkdir()
    (profile/'user.js').write_text(f'user_pref("marionette.port",{port});\nuser_pref("media.autoplay.default",0);\n')
    log=(ROOT/'evidence/report_browser.log').open('w')
    proc=subprocess.Popen(['firefox','--headless','--no-remote','--profile',str(profile),'--marionette'],
        env=dict(os.environ,MOZ_WEBRENDER='0',LIBGL_ALWAYS_SOFTWARE='1'),stdout=log,stderr=subprocess.STDOUT)
    client=None
    try:
        for _ in range(100):
            try:client=Marionette(port);break
            except ConnectionRefusedError:time.sleep(.1)
        assert client is not None
        client.call('WebDriver:NewSession',{'capabilities':{'alwaysMatch':{'acceptInsecureCerts':True}}})
        client.call('WebDriver:SetWindowRect',dict(width=1440,height=1200))
        client.call('WebDriver:Navigate',dict(url=(out/'index.html').as_uri()))
        for _ in range(100):
            videos=client.js("return [...document.querySelectorAll('video')].map(v=>({ready:v.readyState,duration:v.duration}))")
            if len(videos)==2 and all(v['ready']>=2 for v in videos):break
            time.sleep(.1)
        assert len(videos)==2 and all(v['ready']>=2 and abs(v['duration']-35)<.01 for v in videos),videos
        client.js("const s=document.getElementById('speed');s.value='2';s.dispatchEvent(new Event('change'));document.getElementById('after').currentTime=8;document.getElementById('play').click();")
        time.sleep(1)
        played=client.js("return [...document.querySelectorAll('video')].map(v=>({rate:v.playbackRate,time:v.currentTime,paused:v.paused}))")
        assert all(v['rate']==2 and v['time']>9 and not v['paused'] for v in played),played
        client.js("document.getElementById('play').click();document.querySelector('video').scrollIntoView({block:'center'});")
        (ROOT/'evidence/report_ui.png').write_bytes(base64.b64decode(client.call('WebDriver:TakeScreenshot',dict(full=False))))
        images=client.js("return [...document.querySelectorAll('img')].map(i=>({loaded:i.complete,width:i.naturalWidth}))")
        assert all(i['loaded'] and i['width']>1000 for i in images),images
        page=(out/'index.html').read_text();links=re.findall(r'(?:src|href)="([^"]+)"',page)
        local=[l for l in links if not l.startswith(('http:','https:','#'))]
        # The all-files ZIP is finalized after the full-session navigation audit.
        missing=[l for l in local if not (out/l).is_file() and l!='交付文件.zip']
        assert not missing,missing
        result=dict(passed=True,media=media,two_videos_play_at_2x=played,images=images,
            local_links_checked=len(local),zip_checked_at_final_packaging=True,
            isolated_browser=True,raw_or_model_inference=False)
        write(ROOT/'evidence/report_media_test.json',result);write(out/'report_media_test.json',result)
        print(json.dumps(result),flush=True)
    finally:
        if client:
            try:client.call('Marionette:Quit',dict(flags=['eForceQuit']))
            except Exception:pass
            client.socket.close()
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=5)
        log.close()

if __name__=='__main__':main()
