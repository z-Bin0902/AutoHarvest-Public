"""Create the illustrated four-class report and verify the released media and tables."""
import csv
import json
import subprocess
from html import escape

import numpy as np
from PIL import Image
from pixel_spec import ARMS, CLASSES, NAMES, OUT, SEEDS, contract, digest, folder, read, save_json
from media import curves, input_example, paired_iou_figure, prediction_media
from progress import STYLE, atomic_html
from train_semantic import metric

METHODS=('rgb',*ARMS)
KEYS=('miou','iou_0','iou_1','iou_2','iou_3')
HEAD=['整图 mIoU',*CLASSES]
def table(titles,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(str(s))+'</th>' for s in titles)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'

def area_table(scope):
    scores=scope['scores']
    rows=[]
    for m in METHODS:
        cells=[]
        for k in KEYS:
            value=scores[m][k]
            cells.append(f"{100*value['mean']:.2f} ± {100*value['sample_sd']:.2f}")
        rows.append([NAMES[m],*cells])
    return table(['方法',*HEAD],rows)

def deltas(scope):
    pairs=scope['paired_points']
    rows=[]
    for a,b in (('measured','rgb'),('local_fill','rgb'),('local_fill','measured')):
        group=pairs[a+'-'+b]
        cells=[f"{group[k]['mean']:+.2f}" for k in KEYS]
        rows.append([NAMES[a]+' 减 '+NAMES[b],*cells,' / '.join(f'{v:+.2f}' for v in group['miou']['seeds'])])
    return table(['同种子配对',*HEAD,'各次整图差值'],rows)

def recording_table():
    rows=[]
    for m in METHODS:
        sessions={}
        for s in SEEDS:
            scores=read(OUT/'scores'/f'test_{m}_{s}.json')['scores']
            for session,cm in scores['session_confusion'].items():
                _,miou=metric(np.array(cm))
                sessions.setdefault(session,[]).append(miou)
        rows.append([NAMES[m],*[f'{100*np.mean(sessions[k]):.2f}' for k in sorted(sessions)]])
    protocol,lock=contract()
    from pixel_spec import manifest
    counts={}
    for r in manifest('test',protocol,lock):
        counts[r['session']]=counts.get(r['session'],0)+1
    return table(['方法',*[f'{k.split("_harvest_")[0]}（{counts[k]} 帧）' for k in sorted(counts)]],rows)

def main():
    results=read(OUT/'结果.json')
    assert results['seal']==digest(OUT/'评测权重锁定.json')
    north=results['scopes']['test']; south=results['scopes']['validation']
    input_example()
    curves()
    paired_iou_figure(north)
    prediction_media()
    rule=read(OUT/'cache_complete.json')['by_role']
    imgs={n:Image.open(OUT/n).size for n in ('前融合输入实录.png','九组训练曲线.png','北区四类IoU配对差值.png','北区同帧分割对照.png')}
    for n in imgs:
        with Image.open(OUT/n) as im: im.verify()
    video='北区标注帧分割对照.mp4'
    cmd=['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries',
         'stream=width,height,codec_name,nb_read_frames,avg_frame_rate,duration','-of','json',str(OUT/video)]
    stream=json.loads(subprocess.check_output(cmd))['streams'][0]
    assert stream['codec_name']=='h264' and int(stream['nb_read_frames'])==160 and stream['avg_frame_rate']=='5/1'
    for filename,count in [('九组逐轮训练指标.csv',720),('南北区各次成绩.csv',18),('四类分割指标汇总.csv',30),('同种子配对提升.csv',30)]:
        with (OUT/filename).open() as f: assert len(list(csv.DictReader(f)))==count
    mi=north['paired_points']['measured-rgb']['miou']['mean']
    fi=north['paired_points']['local_fill-measured']['miou']['mean']
    fr=north['paired_points']['local_fill-rgb']['miou']['mean']
    page=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>像素级前融合的四类语义区域分割</title><style>'+STYLE+
          'main{max-width:1040px;margin:auto}figure{margin:22px 0}img,video{max-width:100%;height:auto}figcaption{color:#4c6066;font-size:14px;padding-top:6px}h2{margin-top:35px}.scroll{overflow:auto}th,td{font-variant-numeric:tabular-nums}a:focus{outline:2px solid #21817a}@media print{body{margin:0;max-width:100%;font-size:11px}table,figure{break-inside:avoid}video{display:none}h2{break-after:avoid}}'+
          '</style></head><body><main><h1>相机与激光雷达像素级前融合的四类区域分割</h1>']
    page.append(f'<p>北区 160 帧上，只加入实测点相比纯 RGB 的整图 mIoU 变化为 <b>{mi:+.2f}</b> 个百分点。相同模型再加入局部估计深度相比实测点变化为 <b>{fi:+.2f}</b> 个百分点，相比纯 RGB 为 <b>{fr:+.2f}</b> 个百分点。</p>')
    page.append('<p>两种前融合各独立训练三个配对种子，每次 80 轮、13,360 次参数更新。纯 RGB 对照复用同种子的原 80 轮训练。1,333 帧用于训练，370 帧南区数据用于逐轮验证。每个种子按南区整图 mIoU 最高轮次选择权重，锁定九个模型后统一在北区评分。北区已用于此前的研究比较，空间划分按作业区。</p>')
    page.append('<h2>北区测试</h2><p>每个模型都对同一批有效像素预测未收割作物、道路、已收区、不可通行区。整图 mIoU 对四类 IoU 等权平均。下表为三个种子的均值 ± 样本标准差，数值以百分数表示。</p>'+area_table(north))
    page.append('<p>以下差值先在同一种子内相减，单位为百分点。最右列依次给出种子 2411、7351、9817 的整图差值。</p>'+deltas(north))
    page.append('<figure><img src="北区四类IoU配对差值.png" alt="三次配对训练在四类区域及整图上的变化"><figcaption>菱形为三种子的平均差值，空心圆为各次配对差值。竖线右侧表示增加该输入后 IoU 上升。</figcaption></figure>')
    zones=results['north_evidence_zones']
    total=sum(sum(z['labeled_pixels_by_class']) for z in zones.values())
    strata=[]
    for key,label in [('measured','有实测深度'),('estimated','仅有局部估计'),('empty','两种深度均为空')]:
        z=zones[key]
        strata.append([label,f"{100*sum(z['labeled_pixels_by_class'])/total:.2f}%",
                       *[f"{100*z['miou'][m]['mean']:.2f}" for m in METHODS]])
    page.append('<h2>按像素处的深度来源比较</h2><p>三种方法对相同的北区人工标注像素评分。各行的像素位置与类别构成不同，同行横向比较可观察改动在哪些位置产生影响。数值为三个种子的平均 mIoU（%）。</p>'+table(['该像素的位置','占有效标注像素',*[NAMES[m] for m in METHODS]],strata))
    page.append('<h2>同一帧中的实物和四类区域</h2><figure><img src="北区同帧分割对照.png" alt="北区原图、人工区域标注、深度来源与三种模型预测"><figcaption>采用种子 2411 的南区最佳权重。画面取北区样本数较多的录包按时间排序的中间帧，选择与模型成绩无关。</figcaption></figure>')
    page.append(f'<video controls preload="metadata" poster="北区同帧分割对照.png" src="{video}"></video><p><a href="{video}">打开北区 160 张标注帧的分割测试视频</a>。按录包时间排序，每秒展示 5 张。实录中相邻标注帧的时间间隔不等。</p>')
    page.append('<h2>南区验证</h2>'+area_table(south)+deltas(south))
    page.append('<h2>输入与空洞</h2><p>两组在第一层输入同尺寸的 RGB、光轴深度、雷达坐标系高度、反射强度、实测掩码和独立的估计深度。前七个通道逐像素一致。仅后一组在估计通道写入数值，同一相机像素有多个实测回波时保留光轴深度最近的有效点。</p>')
    page.append('<p>将 SegFormer MiT-B0 的第一层输入扩为八通道，复制原有 RGB 权重并将五个新增通道的权重初始化为零。开训前按种子核对初始权重与 RGB 输出，并实测各启用通道可收到梯度。输出和训练监督均为四类区域，未标注像素在损失和评分中忽略。</p>')
    page.append('<p>仅在 3 个工作像素半径内至少有两个实测点、且其中深度极差不超过 0.5 米时，用最近点的深度填入空洞。估计只传播一次，高度和强度只在实测位置赋值。实测深度布置于 416 × 320 画布，有效图像部分为 416 × 318。深度通道上限为 50 米，近饱和值达到 49.9 米的点不参与估计。</p>')
    coverage=[[label,r['frames'],f"{100*r['measured_pixel_fraction_median']:.2f}%",f"{100*r['additional_pixel_fraction_median']:.2f}%"] for key,label in [('train','训练'),('validation','南区验证'),('test','北区测试')] for r in [rule[key]]]
    page.append(table(['划分','帧数','有实测回波的像素','新增有估计值的像素'],coverage))
    page.append('<figure><img src="前融合输入实录.png" alt="相机原图和分别存储的实测、估计深度"><figcaption>表内占比取各帧中位数，图例为一个南区实录帧。</figcaption></figure>')
    page.append('<h2>训练曲线和选模</h2><figure><img src="九组训练曲线.png" alt="三种方法三个种子各 80 轮的损失和验证 mIoU"><figcaption>上、中、下三排分别为训练损失、验证损失和验证 mIoU。空心圆标示按验证成绩选取的轮次。</figcaption></figure>')
    lookup={(x['method'],x['seed']):x['epoch'] for x in results['selected']}
    page.append(table(['方法','种子 2411','种子 7351','种子 9817'],[[NAMES[m],*[lookup[m,s] for s in SEEDS]] for m in METHODS]))
    page.append('<h2>北区逐录包 mIoU</h2><p>各录包单独汇总像素混淆矩阵，表中为三个配对种子的平均百分数。</p>'+recording_table())
    page.append('<p>'+ '　·　'.join(f'<a href="{f}">{label}</a>' for f,label in [('九组逐轮训练指标.csv','逐轮指标'),('四类分割指标汇总.csv','区域 IoU 与整图 mIoU'),('同种子配对提升.csv','配对差值'),('南北区各次成绩.csv','各次验证与测试'),('评测权重锁定.json','选中权重'),('protocol.json','实验设置')])+'</p></main></body></html>')
    doc='四类语义区域分割结果.html'
    atomic_html(OUT/doc,''.join(page))
    files=[doc,*imgs,video,'九组逐轮训练指标.csv','四类分割指标汇总.csv','同种子配对提升.csv','南北区各次成绩.csv','结果.json','评测权重锁定.json','分割画面索引.json']
    save_json(OUT/'交付核验.json',{'north_frames':160,'epochs':720,'new_runs':6,'locked_models':9,'image_sizes':imgs,
                               'video':stream,'sha256':{n:digest(OUT/n) for n in files}})
    print('Verified 18 evaluations, 720 epoch rows, four figures and a 160-frame H.264 video',flush=True)

if __name__=='__main__':
    main()
