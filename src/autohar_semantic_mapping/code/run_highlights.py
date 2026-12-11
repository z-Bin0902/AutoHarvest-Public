"""After the full video finishes, sequentially create eight exact five-second GIFs."""
from bindings import *
import subprocess,time,traceback
from PIL import Image


def main():
    full=Path('/home/router/Data/semantic_mapping_video_20261027T124205Z/results/full_37min')
    status=ROOT/'results/progress.json'
    while not (full/'summary.json').exists():
        write(status,dict(status='waiting_for_full_video'));time.sleep(10)
    assert read(full/'summary.json')['completed'],'Full video did not finish'
    plans=read(ROOT/'config/highlights.json')['scenes'];results=[]
    assert len(plans)==8 and len({p['acquisition_date'] for p in plans})==8 and len({p['session'] for p in plans})==8
    for plan in plans:
        key=plan['id'];cfg=read(plan['config']);out=ROOT/'results'/key
        write(status,dict(status='processing',scene=key,title=plan['title'],completed=len(results),total=len(plans)))
        command=[str(ROOT/'runtime/bin/python'),'-B',str(ROOT/'code/offline_video.py'),
            '--config',plan['config'],'--duration',str(plan['duration_s']),'--output',str(out)]
        with (ROOT/'evidence'/f'{key}_run.log').open('w') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        with (ROOT/'evidence'/f'{key}_verification.log').open('w') as log:
            subprocess.run([str(ROOT/'runtime/bin/python'),'-B',str(ROOT/'code/verify_video_delivery.py'),
                '--input',str(out),'--short'],stdout=log,stderr=subprocess.STDOUT,check=True)
        assert read(out/'video_summary.json')['outside_display_bounds_updates']==0
        assert (out/'representative_source.json').exists()
        ffmpeg=str(ROOT/'tools/ffmpeg/usr/bin/ffmpeg');video=str(out/'semantic_mapping_full.mp4')
        gif=out/f'scene_{key}.gif';mp4=out/f'scene_{key}.mp4'
        with (ROOT/'evidence'/f'{key}_export.log').open('w') as log:
            subprocess.run([ffmpeg,'-v','warning','-n','-threads','2','-ss',str(plan['gif_start_s']),'-t','5',
                '-i',video,'-filter_complex_threads','1','-filter_complex',
                'fps=10,scale=1280:720:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3',
                '-loop','0',str(gif)],stdout=log,stderr=log,check=True)
            subprocess.run([ffmpeg,'-v','warning','-n','-threads','2','-ss',str(plan['gif_start_s']),'-t','5',
                '-i',video,'-an','-c:v','libx264','-crf','20','-preset','veryfast','-threads','2',
                '-pix_fmt','yuv420p','-movflags','+faststart',str(mp4)],stdout=log,stderr=log,check=True)
        durations=[]
        with Image.open(gif) as im:
            assert im.size==(1280,720)
            for frame in range(im.n_frames):
                im.seek(frame);im.load();durations.append(im.info.get('duration',0))
        assert sum(durations)==5000,(key,durations)
        result=dict(id=key,title=plan['title'],session=plan['session'],acquisition_date=plan['acquisition_date'],gif=str(gif),mp4=str(mp4),
            gif_duration_ms=sum(durations),gif_frames=len(durations),gif_sha256=sha(gif),
            verification=read(out/'verification.json'),source_range_s=plan['gif_source_range_s'],
            representative=read(out/'representative_source.json'))
        write(out/'gif_verification.json',result);results.append(result)
        print(json.dumps({k:result[k] for k in ['id','title','gif_frames','gif_duration_ms']},ensure_ascii=False),flush=True)
    write(ROOT/'results/highlights_summary.json',dict(completed=True,scenes=results,count=len(results),
        distinct_acquisition_dates=[p['acquisition_date'] for p in plans],distinct_recordings=8,
        duration_each_ms=5000,original_data_modified=False,independent_full_recordings_mapped=False))
    write(status,dict(status='complete',completed=len(results),total=len(plans)))


if __name__=='__main__':
    try:main()
    except BaseException:
        write(ROOT/'results/progress.json',dict(status='failed',error=traceback.format_exc()));raise
