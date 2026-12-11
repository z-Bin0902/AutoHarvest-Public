"""Inspectable direction checks and an offline preview of the actual changed UI."""
from bindings import *
import base64,html
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rigid_reference import reference_from_antenna,reference_state

def main():
    dest=ROOT/'results/delivery';dest.mkdir(exist_ok=True)
    cfg=read(ROOT/'config/run.json')['navigation'];cases=[]
    fig,axs=plt.subplots(2,2,figsize=(10,10),layout='constrained')
    for ax,(name,yaw) in zip(axs.flat,[('North',90),('South',-90),('East',0),('West',180)]):
        r=Rotation.from_euler('z',yaw,degrees=True)*Rotation.from_euler('y',cfg['mount_pitch_deg'],degrees=True)
        imu=reference_from_antenna(np.zeros(3),r.as_matrix(),cfg['imu_to_left_antenna_m'],[0,0,0])
        s=reference_state(1,0,imu,r.as_quat(),cfg);a=s['points']['antenna'];p=s['points']['lidar'];cases.append(dict(vehicle_faces=name,**s))
        ax.scatter([a[0]],[a[1]],c='#c18e11',s=130,label='GNSS left antenna',zorder=3)
        ax.plot([a[0],p[0]],[a[1],p[1]],'--',color='#65829d',linewidth=2)
        ax.scatter([p[0]],[p[1]],c='#287cd6',s=100,label='LiDAR reference',zorder=3)
        f=np.array([np.cos(np.deg2rad(yaw)),np.sin(np.deg2rad(yaw))])
        ax.arrow(p[0],p[1],.22*f[0],.22*f[1],head_width=.06,color='#192e45',length_includes_head=True,zorder=4)
        ax.set_title(f'Vehicle faces {name}\nOffset E={p[0]:+.3f} m, N={p[1]:+.3f} m',fontsize=13)
        ax.set(xlim=(-.9,.9),ylim=(-.9,.9),xlabel='East (m)',ylabel='North (m)');ax.set_aspect('equal');ax.grid(alpha=.2)
    axs[0,0].legend(loc='upper left',fontsize=9)
    fig.suptitle('Heading-dependent GNSS lever compensation\nFixed local lever [0, -0.60, +0.20] m; 13 degree mount',fontsize=15)
    fig.savefig(dest/'lever_directions.png',dpi=170);plt.close(fig)
    write(dest/'direction_cases.json',cases)
    state=read(ROOT/'results/display_fixture.json')
    page=(ROOT/'code/viewer.html').read_text();extra=(ROOT/'code/reference_view.js').read_text()
    fixture='<script>window.fetch=async()=>({json:async()=>('+json.dumps(state,separators=(',',':'))+')});</script>'
    page=page.replace('<script>',fixture+'<script>',1)
    page=page.replace('</script></html>','</script><script>'+extra+'</script></html>')
    # Keep the real new UI, but supply a read-only saved map/pose fixture.
    # No current program is queried and no model is run for this preview.
    old=Path('/home/router/Data/semantic_mapping_v3_20261027T074903Z/results/bag_20261027T095509Z')
    examples=sorted(p for p in (old/'examples').iterdir() if p.is_dir() and not p.name.startswith('.'))
    image_js=[]
    for key,name in [('original','original.png'),('overlay','overlay.png')]:
        data='data:image/png;base64,'+base64.b64encode((examples[-1]/name).read_bytes()).decode()
        image_js.append(f'document.getElementById("{key}").src={json.dumps(data)};')
    page=page.replace("setInterval(()=>{original.src='/original.jpg?t='+Date.now();overlay.src='/overlay.jpg?t='+Date.now()},600);",''.join(image_js))
    page=page.replace('<main>', '<p style="padding:0 20px;color:#f2c04d">界面预览：使用此前 60 秒验证段保存的地图和位姿，验证新版参考点显示；不是新一次模型推理或全程建图。图像为该段保存示例，与当前选择的地图帧不声明同步。</p><main>')
    (dest/'viewer_preview.html').write_text(page)
    summary='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>杆臂与参考点修改验证</title><style>body{font:17px system-ui;line-height:1.8;max-width:1000px;margin:40px auto;padding:0 20px;color:#233649}img{max-width:100%}code{background:#edf2f6;padding:2px 5px}a{color:#1266aa}</style><h1>按车身姿态更新参考点位置</h1><p>固定杆臂在 IMU 局部坐标系表达，世界偏移每次由完整姿态旋转得到。当前保留 IMU 原点为默认定位点，可切换雷达原点和左天线融合推算点；未虚构车辆中心/后轴中心。</p><p>初始化、GNSS 观测和查看界面使用统一换算，导航消息显式声明 IMU 参考点，建图和显示拒绝其他参考点的输入，防止重复补偿。</p><p>原核心已有姿态旋转，因此本次不宣称发现并修正了“转弯时杆臂参数自动取反”。主要变更是统一参考点合同、可检查的世界偏移显示及地图帧同一时刻的定位显示。</p><p><a href="viewer_preview.html">打开实际新版界面的保存数据预览</a></p><img src="lever_directions.png"><p>上图是固定 GNSS 点、不同车辆朝向的几何检查，不能当作现场定位精度。实际装配的天线身份与原始航向约定仍需与硬件对应；本次保留已有 180° 航向修正。</p><p>10 项杆臂/时间/协议检查及 2 项 ESKF 数值回归通过；实际发布与接收方法的 CPU 接线检查通过。未启动现场传感器、GPU 推理或第二组录包回放，当前运行程序未被替换。</p></html>'''
    (dest/'report.html').write_text(summary)
    write(dest/'manifest.json',{p.name:dict(sha256=sha(p),size=p.stat().st_size) for p in dest.iterdir()
        if p.is_file() and not p.name.startswith('.') and p.name!='manifest.json'})
    print(dest/'report.html')

if __name__=='__main__':main()
