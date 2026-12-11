"""Run the existing harvest desktop window and record actual display updates."""
import argparse,json,os,signal,sys,threading,time
from pathlib import Path
WS=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(WS/'scripts'))
import perception_dashboard as ui

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    ui.rclpy.init(args=[]);app=ui.QtWidgets.QApplication([])
    signal.signal(signal.SIGINT,lambda *_:app.quit());signal.signal(signal.SIGTERM,lambda *_:app.quit())
    feed=ui.Feed(maps=True,walk=True);executor=ui.rclpy.executors.SingleThreadedExecutor();executor.add_node(feed)
    worker=threading.Thread(target=executor.spin,daemon=True);worker.start()
    rows=[];last_screenshot=[0.]
    class MeasuredDashboard(ui.Dashboard):
        def refresh(self):
            began=time.monotonic_ns();before={k:p.last for k,p in self.panels.items()}
            super().refresh()
            changed=[k for k,p in self.panels.items() if p.last>before[k]]
            if changed:
                rows.append(dict(mono_ns=began,refresh_ms=(time.monotonic_ns()-began)/1e6,
                    updated=changed,panels={k:dict(detail=p.detail,error=p.error) for k,p in self.panels.items()}))
            # Sparse evidence only, separate from the normal refresh count.
            if time.monotonic()-last_screenshot[0]>30 and len(feed.latest)>=6:
                self.grab().save(str(out/'dashboard_latest.png'));last_screenshot[0]=time.monotonic()
    window=MeasuredDashboard(feed,maps=True,managed=False,preview_label='录制数据 · 完整软件负载 · C8 干运行')
    window.showMaximized()
    (out/'dashboard_ready.json').write_text(json.dumps(dict(ready=True,display=os.environ.get('DISPLAY'),
        qt_platform=app.platformName(),panel_keys=list(window.panels),layout='camera_segmentation_map',screen_size=[app.primaryScreen().size().width(),app.primaryScreen().size().height()])))
    try:app.exec_()
    finally:
        window.grab().save(str(out/'dashboard_final.png'))
        executor.shutdown(timeout_sec=2.);worker.join(timeout=2.);feed.destroy_node()
        if ui.rclpy.ok():ui.rclpy.shutdown()
        (out/'dashboard_timing.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        (out/'dashboard_summary.json').write_text(json.dumps(dict(render_updates=len(rows),
            updated_panels=sorted({k for r in rows for k in r['updated']}),
            errors=[r for r in rows if any(v['error'] for v in r['panels'].values())]),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
