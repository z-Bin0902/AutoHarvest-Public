"""Render per-seed four-class metrics, factorial effects, learning curves and receipts."""
import csv
import hashlib
import html
import json
import pathlib
import statistics
from html.parser import HTMLParser
from urllib.parse import quote,unquote
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
D=pathlib.Path(__file__).resolve().parent
NAMES={'old_coarse':'原数据＋四类','expanded_coarse':'补数据＋四类','old_fine':'原数据＋细分','expanded_fine':'补数据＋细分'}
ARMS={'camera':'仅相机','joint':'相机加点云'}
REG={'south':'南区','new_field':'新路段'}
SEEDS=[2411,7351,9817]
CLASSES=['未收割作物','道路','已收区','不可通行区']
def rd(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def link(file,name):return f'<a href="{quote(file)}">{html.escape(name)}</a>'
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def fmt(x,signed=False):
    if x is None:return '—'
    return (f'{100*x:+.2f}' if signed else f'{100*x:.2f}').replace('-','−')
def mean(v):return statistics.mean(v) if all(x is not None for x in v) else None
def interval(v):
    if any(x is None for x in v):return '—'
    return fmt(mean(v))+'（'+fmt(min(v))+'–'+fmt(max(v))+'）'
def flatten(r):
    v=r['default']
    return {'误报道路@同召回90':r['matched_r90']['blocked_as_road'],'南区阈值_误报道路':r.get('transferred',r['matched_r90'])['blocked_as_road'],
            '南区阈值_道路召回':r.get('transferred',r['matched_r90'])['road_recall'],
            '默认误报道路':v['blocked_as_road'],'默认道路召回':v['road_recall'],'四类mIoU':v['miou'],
            **{c+'IoU':v['iou'][i] for i,c in enumerate(CLASSES)}}
def csv_file(name,cols,rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(cols);w.writerows(rows)
def logs():
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
    fig,axes=plt.subplots(3,3,figsize=(13,8.7),sharex=True)
    colors=('#305b64','#d38227','#7864a1','#30764f')
    checks={}
    for j,s in enumerate(SEEDS):
        run=D/'runs'/str(s);rows=list(csv.DictReader((run/'epochs.csv').open()));steps=list(csv.DictReader((run/'steps.csv').open()))
        assert len(rows)==80 and len(steps)==3360 and [(int(x['epoch']),int(x['batch'])) for x in steps]==[(e,b) for e in range(1,81) for b in range(1,43)]
        original=list(csv.DictReader((D.parent/'runs'/str(s)/'steps.csv').open()))
        assert len(original)==len(steps)
        maxdiff=max(abs(float(a['old_coarse_'+arm+'_parent'])-float(b[arm])) for a,b in zip(steps,original) for arm in ARMS)
        assert maxdiff<2e-6 and all(int(a['parent_positions'])==int(b['locations']) and a['lr']==b['lr'] for a,b in zip(steps,original))
        receipt=rd(run/'complete.json');assert all(receipt['original_coarse_state_exact'].values())
        for k,h in receipt['weights'].items():assert sha(run/(k+'.pt'))==h
        for x in rows:assert int(x['frames'])==1333 and int(x['parent_positions'])==1333*128 and int(x['aux_positions_per_fine_model'])==42*96
        checks[str(s)]=dict(batch_updates=len(steps),epochs=len(rows),weights_exact=receipt['original_coarse_state_exact'],
                     maximum_original_batch_loss_error=maxdiff,steps_sha256=sha(run/'steps.csv'),epochs_sha256=sha(run/'epochs.csv'))
        for i,arm in enumerate(ARMS):
            for (c,name),co in zip(NAMES.items(),colors):
                axes[i,j].plot(range(1,81),[float(x[c+'_'+arm+'_parent']) for x in rows],color=co,lw=1.6,label=name)
            axes[i,j].set_yscale('log');axes[i,j].grid(axis='y',alpha=.23)
        for k,(arm,an,sty) in enumerate([('camera','相机','-'),('joint','融合','--')]):
            for c,co in [('old_fine',colors[2]),('expanded_fine',colors[3])]:
                axes[2,j].plot(range(1,81),[float(x[c+'_'+arm+'_sub']) for x in rows],ls=sty,color=co,lw=1.4)
        axes[2,j].grid(axis='y',alpha=.23);axes[2,j].set_xlabel('训练轮次');axes[0,j].set_title('随机种子 '+str(s))
    for i,y in enumerate(['相机：四类损失','相机加点云：四类损失','两类输入的子类损失']):axes[i,0].set_ylabel(y.replace('：',' · '))
    fig.suptitle('数据增量与不可通行区细分的训练曲线',fontsize=17,y=.995)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,bbox_to_anchor=(.51,.96),frameon=False)
    fig.text(.5,.013,'子类曲线中，实线为仅相机，虚线为相机加点云。四类损失统一使用原训练集权重。',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.03,1,.915]);fig.savefig(D/'三种子训练曲线.png',dpi=140);plt.close(fig)
    return checks
def main():
    score=rd(D/'scores.json'); plan=rd(D/'split_plan.json');audit=rd(D/'area_audit.json');lab=rd(D/'label_manifest.json')
    val=score['regions'];assert sha(D/'weights_lock.json')==score['weights_sha256'] and sha(D/'thresholds_lock.json')==score['thresholds_sha256']
    checks=logs(); scores={}
    rows=[];deltas=[];effects=[]
    for region,v in val.items():
        for seed in SEEDS:
            for cell,cn in NAMES.items():
                for arm,an in ARMS.items():
                    rr=v['runs'][f'{seed}/{cell}_{arm}'];m=flatten(rr)
                    scores[region,cell,arm,seed]=m
                    rows.append([REG[region],cn,an,seed,*[None if f is None else 100*f for f in m.values()]])
                    assert sum(map(sum,rr['default']['confusion']))==sum(v['support'])
                    if cell=='old_coarse' and region=='south': assert rr['original_confusion_abs_max']==0
    cols=list(m)
    csv_file('逐种子成绩.csv',['区域','训练条件','传感器','种子',*[k+'（%）' for k in cols]],rows)
    for region in REG:
        for arm in ARMS:
            for seed in SEEDS:
                get=lambda c:scores[region,c,arm,seed]
                contrasts=[('粗类时补数据','expanded_coarse','old_coarse'),('细分时补数据','expanded_fine','old_fine'),
                   ('原数据时细分','old_fine','old_coarse'),('补数据后细分','expanded_fine','expanded_coarse'),
                   ('两者一起相对原方案','expanded_fine','old_coarse')]
                for title,a,b in contrasts:
                    ds={k:(get(a)[k]-get(b)[k]) if get(a)[k] is not None else None for k in cols}
                    effects.append(dict(region=region,arm=arm,title=title,seed=seed,values=ds))
                both={}
                for k in cols:
                    seq=[get(c)[k] for c in ('expanded_fine','old_fine','expanded_coarse','old_coarse')]
                    both[k]=seq[0]-seq[1]-seq[2]+seq[3] if all(x is not None for x in seq) else None
                effects.append(dict(region=region,arm=arm,title='交互项（差中差）',seed=seed,values=both))
        for cell in NAMES:
            for seed in SEEDS:
                a=scores[region,cell,'joint',seed];b=scores[region,cell,'camera',seed]
                effects.append(dict(region=region,arm=cell,title='加入点云',seed=seed,values={k:a[k]-b[k] if a[k] is not None else None for k in cols}))
    for r in effects:
        deltas.append([REG[r['region']],ARMS.get(r['arm'],NAMES.get(r['arm'])),r['title'],r['seed'],
                       *[None if r['values'][k] is None else 100*r['values'][k] for k in cols]])
    csv_file('同种子配对差值.csv',['区域','方法或训练条件','配对变化','种子',*[c+'（百分点）' for c in cols]],deltas)
    def values(region,c,a,k):return [scores[region,c,a,s][k] for s in SEEDS]
    def stat(region,c,a,k):return fmt(mean(values(region,c,a,k)))
    style='body{font:16px/1.65 system-ui,sans-serif;max-width:1110px;margin:40px auto;padding:0 23px;color:#213a34}h1,h2{line-height:1.3}h2{margin-top:34px}a{color:#126066}.scroll{overflow-x:auto}table{border-collapse:collapse;min-width:650px;width:100%;border-top:2px solid #203b34;border-bottom:2px solid #203b34;margin:12px 0}thead{border-bottom:1px solid #29423b}th,td{padding:7px 10px;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}img,video{width:100%;height:auto}summary{cursor:pointer}'
    body=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>不同作业区补样与障碍细分对照</title><style>'+style+'</style><main><h1>不同作业区补样与不可通行区域细分</h1>']
    body.append('<p>训练帧从 1,333 增至 1,361。每种采样和标注设置在仅相机及相机加点云两种输入下配对训练，三个种子各 80 轮。测量位置使用同一相机像素，未标注和无实测点的位置跳过。所有数值来自实际锁定权重。</p>')
    body.append('<p><strong>这批样本上，维持四类监督并补入 28 帧的误报率最低。</strong>在新路段同为 90% 道路召回时，仅相机的不可通行区误报从 17.25% 降到 10.93%，相机加点云从 18.89% 降到 12.99%。两种输入的三个种子都受益。补数据后再加入子类监督，两项误报分别回升 3.51 和 2.00 个百分点。南区同召回下细分则略有改善。样本来自定向选取的新场景，帧数与场景内容的作用无法单独估计。</p>')
    body.append('<p>补数据并维持四类监督时，南区相机加点云相对仅相机的未收割作物、道路、已收区、不可通行区 IoU 差值依次为 −1.65、−0.26、−0.88、+0.88 个百分点。新路段上，沟坎仍最容易被报成道路。仅相机的沟坎误报由 73.43% 降至 47.16%，相机加点云由 79.36% 降至 55.80%。新路段仅七帧，入选时车辆位置相距最多 17.0 米，没有可评分的已收区，跨地块结论还需其他路段及独立人工标注复核。</p>')
    body.append('<h2>相同道路召回率下的不可通行区误报</h2><p>表中为百分比，括号内是三个随机种子的最小值至最大值。数值越低，代表在同样找回 90% 真道路时，误判成道路的不可通行区越少。南区和新路段分别匹配召回率，新路段的这张表描述其判别能力。</p>')
    body.append(table(['训练条件','南区仅相机','南区加点云','新路段仅相机','新路段加点云'],
               [[cn,*[interval(values(reg,c,a,cols[0])) for reg in REG for a in ARMS]] for c,cn in NAMES.items()]))
    body.append('<h2>南区锁定阈值在新路段的表现</h2><p>每个模型先在南区找回至少 90% 真道路，存下阈值，再原样应用于新路段。误报率与实得道路召回率需一起解读。阈值使用道路线性输出与其余最大线性输出之差。'+link('thresholds_lock.json','阈值锁定记录')+'</p>')
    body.append(table(['训练条件','仅相机误报','仅相机召回','加点云误报','加点云召回'],
              [[cn,*[stat('new_field',c,a,k) for a in ARMS for k in cols[1:3]]] for c,cn in NAMES.items()]))
    body.append('<h2>四类区域的分割 IoU</h2><p>使用默认四类最大得分，不加道路阈值。每个种子先累计区域内全部有效实测像素再算 IoU，表中为三个种子的均值。缺少真值的类别记为空，完整四类 mIoU 仅在四类均有真值时计算。</p>')
    for region in REG:
        counts=val[region]['support'];body.append('<h3>'+REG[region]+'</h3><p>依次为未收割作物、道路、已收区、不可通行区，真值实测位置数为 '+ '、'.join(f'{n:,}' for n in counts)+'。</p>')
        body.append(table(['训练条件','传感器',*CLASSES,'四类 mIoU'],
             [[cn,an,*[stat(region,c,a,k) for k in [*cols[6:],cols[5]]]] for c,cn in NAMES.items() for a,an in ARMS.items()]))
    body.append('<h2>同种子配对差值</h2><p>以下差值以百分点计，按 2411、7351、9817 的顺序给出。负值表示新做法减少了在 90% 道路召回率下的误报。交互项等于补数据后的细分增量减去原数据上的细分增量。</p>')
    for region in REG:
        body.append('<h3>'+REG[region]+'</h3>');srows=[]
        for title in ['粗类时补数据','原数据时细分','补数据后细分','两者一起相对原方案','交互项（差中差）']:
            row=[title]
            for a in ARMS:
                q=[r['values'][cols[0]] for r in effects if (r['region'],r['arm'],r['title'])==(region,a,title)]
                row.extend(['/'.join(fmt(x,True) for x in q),fmt(mean(q),True)])
            srows.append(row)
        body.append(table(['配对变化','仅相机三种子','仅相机均值','加点云三种子','加点云均值'],srows))
    body.append('<p>'+link('同种子配对差值.csv','所有指标、种子与点云增量的配对差值')+'　'+link('逐种子成绩.csv','每一组原始成绩')+'</p>')
    body.append('<h2>哪些不可通行对象被报成道路</h2><p>新路段按子类计算误报，占对应子类全部有效实测位置的比例。阈值来自各模型在整个新路段的 90% 道路召回工作点。此处人员有 3,956 个点，沟渠或陡坎有 3,897 个点。其余确认为不可通行且没有试标这三种子类的位置单独统计。外部车辆或农机缺少可用于子类评分的真值。</p>')
    srows=[]
    for c,cn in NAMES.items():
        for a,an in ARMS.items():
            run=[val['new_field']['runs'][f'{s}/{c}_{a}']['subtypes'] for s in SEEDS]
            srows.append([cn,an,*[fmt(mean([r[t]['matched_rate'] for r in run])) for t in ('person','vehicle','ditch','other_or_unspecified')]])
    body.append(table(['训练条件','传感器','人员','外部车辆或农机','沟渠或陡坎','其余已确认父类'],srows))
    body.append('<h2>作业区、样本和试标</h2><p>对工程和采集盘的 145 个目录做了录包筛查，75 个含原始数据库。对 11 月 18 日另做逐分片检查，找到导航掉线前与相机同步的有效固定解。ToDesk、VOC 导出和修改过的旧标注按相机原帧归并。8 月 29 日抽到室内设备测试。11 月多段采集与冻结南北区地理上重合。</p>')
    sr=[]
    for ses,r in audit['sessions'].items():
        mi,ma=r['nearest_frozen_m'];sr.append([ses,'补训练' if r['role']=='train_add' else '新路段评测',r['frames'],f'{mi:.1f}–{ma:.1f}',f"{r['span_s']:.1f}",f"{r['max_selected_location_separation_m']:.1f}"])
    body.append(table(['原始录包','用途','帧数','距最近旧标注位置（米）','首末跨度（秒）','入选位置最大间距（米）'],sr))
    body.append('<p>9 月 2 日为与旧九月标签有空间间隔的作业区。10 月包含另一路线、田块及与旧作业区邻近的院口。不能把新增的每段录包都计为独立田块。新增九月 4 帧按 R2 静态外参投影，其余新增帧的补偿状态见来源清单。留出路段在最近旧标注相机位置 630.5 米以外。同一路段内的帧关联很强。原始图像和导航时间、会话分组及标签版本均有记录。</p>')
    body.append('<p>保留原图上的人工四类父标签。旧训练集 38 帧作子类目视试标，其中 37 帧有对应实测点。28 个新增训练帧中有 17 帧能提供子类实测点。人员、外部车辆或农机、沟渠或陡坎分别由原图可辨的内部区域监督。不清楚的区域保持未知。新增的父类及所有新子类均由 Codex 目视试标，待独立人工复核。</p>')
    body.append('<p>'+link('不可通行区细分试标.html','原图、掩膜和可编辑 LabelMe 标注')+'　'+link('area_audit.json','地理距离、去重与实测支持核验')+'　'+link('new_sensor_manifest.json','新图像与点云逐帧来源')+'　'+link('survey.json','原始录包筛查记录')+'</p>')
    body.append('<h2>训练协议与曲线</h2><p>沿用冻结 DINOv2-S/14 当前 RGB 表示、车辆坐标系实测点特征和原训练集归一化。细分训练额外读取已有特征的三分类头，每步每类抽取 32 个已知位置，辅助损失权重固定 0.20。两种标注设置的四类输出结构、父类监督和预测方式一致。两种数据量每轮均作 42 次更新、1,333 个帧次，每帧抽 128 个位置。扩充组每轮随机轮换 28 个旧帧次给新帧，以相同训练预算检验补数据效果。试标在拟合前登记，参数拟合仅用训练侧监督。全部第 80 轮权重锁定后才计算南区和留出路段成绩。三个种子的旧粗分基线均重现旧权重，南区混淆矩阵完全一致。</p><img src="三种子训练曲线.png" alt="四种条件和两类传感器的三种子训练曲线">')
    body.append('<p>'+link('训练进度.html','逐批与逐轮日志')+'　'+link('split_plan.json','冻结协议')+'　'+link('weights_lock.json','全部 24 份权重')+'　'+link('scores.json','各组原始混淆矩阵与误报分子分母')+'　'+link('field_frames.json','新路段逐帧成绩')+'</p>')
    body.append('<h2>原图、试标与分割预测</h2><video controls preload="metadata" poster="新路段同屏样例.jpg" src="新路段八种预测同屏.mp4"></video><p>七幅实测原图按曝光时刻排列，每幅展示 3 秒，使用种子 2411。相邻有效像素的四类区域导出作业边界。'+link('新路段八种预测同屏.mp4','下载八种预测同屏视频')+'</p></main></html>')
    (D/'作业区补样与障碍细分对照.html').write_text('\n'.join(body))
    (D/'run_checks.json').write_text(json.dumps(dict(runs=checks,old_confusions_exact=True,models=24,seed_epochs=80,archived_south_support=sum(val['south']['support']),new_support=sum(val['new_field']['support'])),indent=2))
if __name__=='__main__':main()
