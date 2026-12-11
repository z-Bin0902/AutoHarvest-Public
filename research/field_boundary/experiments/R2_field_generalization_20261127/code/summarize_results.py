"""Recompute every metric from the 370 per-frame records and produce the Chinese development report."""
import base64,csv,hashlib,html,json,os,zipfile
from pathlib import Path
import numpy as np
from report_plots import areas,curves

ROOT=Path(__file__).resolve().parents[1]
MODEL={'rgb':'仅 RGB','early':'相机和雷达早期融合','spatial':'早期融合＋局部交叉注意力','full':'再加 GNSS/IMU 跨帧融合'}
LEVEL={'east_400':'十月东区 400','east_more_same':'十月东区 730','east_plus_west':'十月东区 400＋西区 330',
       'all_october':'十月东西区合计 1,304','all_train':'十月东西区＋九月，合计 1,333'}
AREA={'sep_area':'九月训练区','oct_west':'十月西区','oct_east':'十月东区','nov_south':'十一月南区','nov_north':'十一月北区'}
ROLE={'train':'训练','validation':'验证','heldout':'封存'}
METRICS=['语义 mIoU','三类平均边界 F1','接茬线 F1','道路边 F1','不可通行区边 F1'];SEEDS=(2411,7351,9817)
def read(p):return json.loads((ROOT/p).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def formatted(x):return f'{x:.2f}'
def stat(values):
    v=np.asarray(values);return f'{v.mean():.2f} ± {v.std(ddof=1):.2f}'
def table(headers,rows):
    row=lambda cells,t:'<tr>'+''.join(f'<{t}>{html.escape(str(c))}</{t}>' for c in cells)+'</tr>'
    return '<div class="scroll"><table><thead>'+row(headers,'th')+'</thead><tbody>'+''.join(row(x,'td') for x in rows)+'</tbody></table></div>'
def fig(path,caption):
    p=ROOT/path;kind='jpeg' if p.suffix=='.jpg' else 'png'
    bits=base64.b64encode(p.read_bytes()).decode()
    return f'<figure><img alt="{html.escape(caption)}" src="data:image/{kind};base64,{bits}"><figcaption>{html.escape(caption)}</figcaption></figure>'
def by_session():
    rows=list(csv.DictReader((ROOT/'split/work_area_split.csv').open(encoding='utf-8-sig')))
    group={r['sample_id']:r['session'] for r in rows if r['role']=='validation'}
    sessions=sorted(set(group.values()));counts={};records=[]
    for model in ('rgb','full'):
        for seed in SEEDS:
            run=ROOT/('runs' if seed==2411 else f'replicates/{seed}')/(model+'__all_train')
            frames=json.loads((run/'validation_frames.json').read_text())
            for session in sessions:
                selected=[v for v in frames if group[v['sample_id']]==session]
                bc=np.array([v['boundary'] for v in selected]);cm=np.sum([v['confusion'] for v in selected],axis=0)
                ct=bc.sum(0);positives=(bc[:,:,3]>0).sum(0).tolist()
                assert counts.setdefault(session,positives)==positives
                iou=np.divide(cm.diagonal(),np.maximum(1,cm.sum(0)+cm.sum(1)-cm.diagonal()))
                pr=ct[:,0]/np.maximum(1,ct[:,1]);re=ct[:,2]/np.maximum(1,ct[:,3])
                f=2*pr*re/np.maximum(pr+re,1e-30)
                records.append([session,MODEL[model],seed,len(selected),*positives,f'{iou.mean()*100:.5f}',
                                *[f'{v*100:.5f}' if n>0 else '' for v,n in zip(f,ct[:,3])],*[int(v) for v in ct[:,1]]])
    with (ROOT/'南区逐录包指标.csv').open('w',encoding='utf-8-sig',newline='') as file:
        out=csv.writer(file);out.writerow(['原始录包','模型','种子','验证帧数','有接茬线帧','有道路边帧','有不可通行边帧','四类语义 mIoU (%)','接茬线 F1 (%)','道路边 F1 (%)','不可通行区边 F1 (%)','预测接茬线像素','预测道路边像素','预测不可通行边像素']);out.writerows(records)
    return len(sessions),sum(v[1]>0 for v in counts.values())
def confirm():
    cfg=read('protocol.json');cohort=read('split/cohorts.json');audit=read('split/split_audit.json')
    assert sha(ROOT/'split/work_area_split.csv')==audit['split_csv_sha256']
    assert sha(ROOT/'split/cohorts.json')==cfg['cohort_sha256']
    for n,d in cfg['code_sha256'].items():assert sha(ROOT/'code'/n)==d
    pool=cohort['train_levels'];valid=cohort['validation'];held=cohort['heldout']
    sets=[set(pool['all_train']),set(valid),set(held)]
    assert [len(s) for s in sets]==[1333,370,160] and not any(sets[i]&sets[j] for i,j in ((0,1),(0,2),(1,2)))
    registry=list(csv.DictReader((ROOT/'split/work_area_split.csv').open(encoding='utf-8-sig')))
    assert len(registry)==1864 and sum(r['semantic_usable']=='False' for r in registry)==1
    for name in ('session','family'):
        assignments={}
        for r in registry:assert assignments.setdefault(r[name],r['role'])==r['role']
    assert set(pool['east_more_same'])&set(pool['east_plus_west'])==set(pool['east_400'])
    assert len(pool['east_more_same'])==len(pool['east_plus_west'])==730
    detailed=[];results={};digest={};checks=[]
    for seed in SEEDS:
        runroot=ROOT/('runs' if seed==2411 else f'replicates/{seed}')
        proto=cfg if seed==2411 else json.loads((runroot/'protocol.json').read_text())
        assert {k:v for k,v in cfg.items() if k!='seed'}=={k:v for k,v in proto.items() if k!='seed'}
        sig=hashlib.sha256(json.dumps(proto,sort_keys=True).encode()).hexdigest()
        for model,level in cfg['runs']:
            run=runroot/(model+'__'+level);s=json.loads((run/'metrics.json').read_text())
            assert s['signature']==sig and s['validation']==len(valid) and s['train']==len(pool[level]) and s['heldout_evaluated'] is False
            records=json.loads((run/'validation_frames.json').read_text())
            assert [r['sample_id'] for r in records]==valid
            cm=np.sum([r['confusion'] for r in records],axis=0);ct=np.sum([r['boundary'] for r in records],axis=0)
            ious=cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1)-cm.diagonal())
            p=ct[:,0]/np.maximum(ct[:,1],1);recall=ct[:,2]/np.maximum(ct[:,3],1)
            f=2*p*recall/np.maximum(p+recall,1e-30)
            vals=np.r_[ious.mean(),f.mean(),f]
            np.testing.assert_allclose(vals,[s['miou'],s['boundary_macro_f1'],*s['boundary_f1']],rtol=1e-10,atol=1e-10)
            assert np.array_equal(ct,s['boundary_counts']) and np.isfinite(vals).all()
            trace=[json.loads(x) for x in (run/'progress.jsonl').read_text().splitlines() if x.strip()]
            assert all(any(v['phase']==ph and v['step']==count for v in trace) for ph,count in [('warm',336),('fine',168)])
            cp=run/'fine_complete.pt'
            assert cp.stat().st_size>7_000_000
            with zipfile.ZipFile(cp) as z:assert z.testzip() is None
            label=f'{seed}/{model}__{level}';digest[label]=sha(cp)
            checks.append({'seed':seed,'configuration':model+'__'+level,'validation_ids_recounted':len(records),
                           'skipped_warm':max(v['skipped_updates'] for v in trace if v['phase']=='warm'),
                           'skipped_fine':max(v['skipped_updates'] for v in trace if v['phase']=='fine')})
            values=100*vals;results.setdefault((model,level),[]).append(values)
            detailed.append([seed,MODEL[model],LEVEL[level],s['train'],370,*[f'{v:.6f}' for v in values],os.path.relpath(cp,ROOT)])
    methods={k:np.stack(v) for k,v in results.items()}
    with (ROOT/'逐次训练指标.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(['随机种子','模型','样本范围','训练帧','验证帧',*[x+' (%)' for x in METRICS],'权重相对路径']);wr.writerows(detailed)
    with (ROOT/'指标汇总.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(['模型','样本范围','训练帧','验证帧','重复次数',*[k+' '+s for k in METRICS for s in ('均值 (%)','标准差 (百分点)')]])
        for (m,l),v in methods.items():
            wr.writerow([MODEL[m],LEVEL[l],len(pool[l]),370,3,*[f'{z:.6f}' for j in range(v.shape[1]) for z in (v[:,j].mean(),v[:,j].std(ddof=1))]])
    (ROOT/'结果复核.json').write_text(json.dumps(dict(verified_fits=len(checks),each_validation_frames=370,heldout_evaluated=False,cohort_sha256=cfg['cohort_sha256'],
        repeated_metrics_match_independent_recount=True,checkpoint_sha256=digest,final_updates=checks),indent=2),encoding='utf-8')
    return methods,audit
def build():
    a,s=confirm();session_count,road_sessions=by_session();areas(ROOT);curves(ROOT,a)
    weights=read('权重复核.json');assert weights['loadable']==24 and weights['finite'] and weights['matching_architecture']
    d=read('diagnostics/validation_diagnostic.json');g=read('diagnostics/short_unknown_gaps.json');pack=read('annotation_candidates/发布校验.json')
    direct=d['variants']['full']['direct'];derived=d['variants']['full']['derived']
    gtrain=g['subsets']['train'];gval=g['subsets']['validation'];full=a['full','all_train'];rgb=a['rgb','all_train']
    diff=full-rgb;new=a['full','east_plus_west']-a['full','east_more_same']
    signed=lambda v:f'{v:+.2f}'
    parts=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>田间作业边界 · 跨作业区验证</title><style>
    *{box-sizing:border-box}body{margin:0;color:#20363c;background:#f3f6f5;font:16px/1.72 system-ui,"Noto Sans CJK SC",sans-serif}main{max-width:1110px;margin:24px auto;padding:34px 45px 40px;background:#fff}h1,h2{line-height:1.35;color:#142c37}h1{font-size:34px;margin:6px 0 12px}h2{font-size:23px;margin:38px 0 12px;border-top:1px solid #d6e1df;padding-top:19px}p{margin:9px 0}section{padding:12px 16px;border-left:3px solid #167778;background:#f0f7f6}a{color:#0a626d;text-underline-offset:3px}figure{margin:18px 0}img{width:100%;height:auto;display:block}figcaption,.small{font-size:14px;color:#4d6068}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0 14px}td,th{padding:7px 9px;text-align:right;border-bottom:1px solid #d9e1e3;white-space:nowrap;font-variant-numeric:tabular-nums}th{background:#eef3f3}td:first-child,th:first-child{text-align:left}nav{display:flex;gap:14px;flex-wrap:wrap;margin-top:18px}@media(max-width:700px){main{margin:0;padding:16px}h1{font-size:26px}}@media print{body{background:white}main{max-width:none;margin:0;padding:0}h2,table,figure{break-inside:avoid}a{color:inherit}}</style><main>
    <h1>田间作业边界的跨作业区验证</h1><p class="small">AutoHar 第一篇论文 · R2 外参 · 2026 年 11 月 27 日 · 开发实验</p>''']
    parts.append(f'<section><p>用同一南区的 370 帧评价 8 组配置，每组分别训练 3 次。在 1,333 帧上，完整模型和仅 RGB 的三类平均边界 F1 分别为 <b>{full[:,1].mean():.2f}%</b> 和 <b>{rgb[:,1].mean():.2f}%</b>。三次配对差值为 {", ".join(signed(x) for x in diff[:,1])} 个百分点。</p><p>训练区另有 {gtrain["no_strict_positive_but_one_px_gap_frames"][0]} 帧出现未收区、单像素未知带、已收区依次相邻，但整帧没有现规则认可的接茬线。这个位置值得对照原图逐段复核。</p></section>')
    parts.append('<nav><a href="指标汇总.csv">下载三次训练汇总</a><a href="逐次训练指标.csv">逐次指标及权重位置</a><a href="南区逐录包指标.csv">南区逐录包结果</a><a href="split/work_area_split.csv">逐帧分组</a><a href="annotation_candidates/下一轮标注包.zip">原图标注包</a><a href="diagnostics/标注复核页.html">18 张原有标注图文复核</a><a href="diagnostics/标注优先复核.csv">复核像素坐标</a></nav>')
    parts.append('<h2>作业区与有效样本</h2><p>将轨迹重合的录包和标注版本整组归属。10 月 7 日与 8 日归东区，11 月 11 日有一段录包归北区。共登记 1,864 个唯一观测，其中一张训练区图没有有效语义像素。标注帧中 1,863 张有同步固定定位，另一张按整段会话归入北区。各行后三列是有该类参考边界的帧数，同一张图可以贡献多类。</p>')
    parts.append(table(['作业区','用途','登记帧','有效帧','接茬线','道路边','不可通行区边'],[[AREA[k],ROLE[s['area_stats'][k]['role']],s['area_stats'][k]['frames'],s['area_stats'][k]['semantic_usable'],*s['area_stats'][k]['positive_by_type']] for k in AREA]))
    parts.append(fig('作业区划分.png','同一月份的轨迹画在同一坐标系。11 月南区用于验证，北区 160 帧保持封存，北区道路边目前只有 1 帧阳性。'))
    parts.append(f'<p>南区 {session_count} 段录包中，有 {road_sessions} 段含道路边参考像素。逐录包结果里，某一类别没有参考边界时 F1 留空，同时保留模型报出的像素数。整区结果仍计入这些录包的误报。</p>')
    parts.append('<p>田块清单尚缺。本文的划分单位为作业区，尚未核实到地籍田块。南区含早期工程用过的 80 张标注，本轮各模型均从公开 ADE20K 的 MiT-B0 权重重新训练。三次训练反映随机种子的波动，独立验证地点仍只有一个。</p>')
    parts.append('<h2>相机、点云与跨帧信息</h2><p>四种模型使用同一 MiT-B0 编码器、解码器和密集预测头。依次加入投影到图像的回波特征（RGB、坐标、斜距、强度、扫描线差分及有效标记）、点与图块的双向局部交叉注意力，以及 GNSS/IMU 相对位姿引导的历史图像特征。历史特征按重投影与光流一致性加权，历史缺失时由当前帧完成预测。</p>')
    parts.append(table(['模型',*METRICS],[[MODEL[m],*[stat(a[m,'all_train'][:,j]) for j in range(5)]] for m in MODEL]))
    temporal=d['validation_temporal_support']
    parts.append(f'<p>表中为均值 ± 样本标准差，单位为百分数。完整模型相对 RGB 的语义 mIoU 变化 {signed(diff[:,0].mean())} 个百分点，平均边界 F1 变化 {signed(diff[:,1].mean())} 个百分点。南区全部 1/16 尺度图块中，只有 {temporal["fraction"]*100:.1f}% 获得非零的实测跨帧权重。现有结果不足以支持增加交叉注意力和位姿引导后能稳定提升跨作业区边界定位的论文结论。</p>')
    parts.append('<h2>同样增加 330 帧，来自哪里</h2><p>以十月东区按时间均匀抽取的同一批 400 帧为起点。一组再加东区 330 帧，另一组加西区 330 帧。分别训练两种 730 帧方案，再训练全部十月数据，最后加入九月的 29 帧。各组优化步数相同。</p>')
    parts.append(table(['完整模型的训练数据','接茬线 / 道路 / 不可通行阳性帧',*METRICS],[[LEVEL[l],' / '.join(map(str,s['levels'][l]['positive_by_type'])),*[stat(a['full',l][:,j]) for j in range(5)]] for l in LEVEL]))
    parts.append(fig('学习曲线.png','两条曲线分别经过两种等量的 730 帧方案。每个位置使用同一南区验证集，零起点纵轴和具体数值见表。'))
    parts.append(f'<p>同为 730 帧，加入西区相对加入东区的平均边界 F1 差值为 {signed(new[:,1].mean())} 个百分点。两组分别只有 74 和 138 张道路边阳性帧，西区这批数据本身没有道路边阳性帧，其中十月四日正式归档所用监督区域也较窄。这个对照同时改变了场景和标签覆盖率。固定训练预算下，400 帧组和 1,333 帧组的平均取样次数分别约为每帧 10.1 和 3.0 次，样本量曲线也受训练轮数影响。</p>')
    parts.append('<h2>模型在哪些地方容易出错</h2><p>在主随机种子 2411 的完整模型上，用同一份输出做了两个诊断。一个直接阈值化边界预测，另一个从四类语义预测的水平、垂直接触面取边。两者都使用南区同一份参考边界和两像素容差。精确率表示报出的像素中有多少接近参考线，召回率表示多少参考线像素附近有预测。</p>')
    parts.append(table(['边界类别','预测头精确率 (%)','预测头召回率 (%)','预测头 F1 (%)','语义接触面 F1 (%)','预测头像素 / 参考像素'],[[name,formatted(u['precision']*100),formatted(u['recall']*100),formatted(u['f1']*100),formatted(v['f1']*100),f"{u['prediction_to_truth']:.0f} 倍"] for name,u,v in zip(['接茬线','道路边','不可通行区边'],direct,derived)]))
    parts.append(fig('diagnostics/验证预测对照.jpg','从三个不同验证会话中，按相应类别已标出的边界像素数取中位样本。每行依次为原图、参考边界、模型边界头、语义预测的类间接触面。粉色为接茬线，蓝色为道路边，橙色为不可通行区边。未知区压暗，参考线与语义接触面仅在展示时加粗。'))
    parts.append('<h2>训练标注中的细缝</h2><p>在原分辨率 1,624 × 1,240 上逐行、逐列扫描四类区域。下表统计某类整帧没有严格边界，但在原图上出现过一段“已知类别—1 像素未知—另一已知类别”的帧数。原来的边界提取要求区域直接四邻接并通过邻域有效性检查。</p>')
    parts.append(table(['作业区','检查项目','接茬线','道路边','不可通行区边'],[[lab,kind,*item[key]] for lab,item in [('训练区',gtrain),('南区验证',gval)] for kind,key in [('有直接接触的原标签','strict_positive_frames'),('无该类参考线，存在 1 像素细缝','no_strict_positive_but_one_px_gap_frames'),('其中至少有 32 对上述端点','no_strict_positive_and_32_one_px_endpoint_pairs')]]))
    parts.append(fig('diagnostics/标注缝隙对照.png','三组例子均来自训练区。左图框出位置，中图放大原图，右图保持原始标注像素。亮粉色标出恰好隔开一对相关类别的单个未知像素，灰色为其余未知。'))
    parts.append(f'<p>两个区域即使共享同一条多边形边，在含边界像素的栅格化下也可能同时占用同一列，而现有数据将重叠像素置为未知。这个机制可在两个贴边矩形上复现。真实画面还可能存在细沟、草带或标注不确定性，需逐图确认。已整理 {g["priority_review_frames"]} 个训练帧供优先复核。</p>')
    parts.append(f'<h2>下一轮标注</h2><p>已逐张查看候选实拍，选取 {pack["frames"]} 张原分辨率照片。每张均已从原消息核对图像和对应雷达，最大绝对时差 {pack["max_abs_lidar_offset_ms"]:.1f} ms，所有相机帧均与现有 1,864 帧去重。包内给出直接接壤、沟埂遮隔和收割转换的提示。日期或图像相近不足以确认新田块，来源相同的会话仍应保持成组。优先确认北区的直接田路接触，并从不同位置补充可见接茬线。</p>')
    parts.append('<p>建议在四类区域以外，独立标出三类可见边界折线，保留被遮挡和无法确认的位置。按顺序先复核训练和验证标注，再锁定标签与评测口径、重跑模型，最后一次性评估北区。</p>')
    parts.append('<h2>训练与指标口径</h2><p>原图等比例缩放并补边至 416 × 320。每次先冻结编码器训练 336 步，再端到端训练 168 步，每批 8 帧，固定最终检查点，未使用随机图像增强。种子为 2411、7351、9817。语义 mIoU 对四类取平均。边界以概率阈值 0.5 输出，每类在有监督区域累加像素，以欧氏 2 个工作分辨率像素计算边界匹配，再平均三类 F1。容差约合原图 7.8 像素。边界结果按图像像素计，不代表地面米制误差。</p>')
    parts.append('<p>每次训练的验证结果均从 370 个逐帧计数重新计算。24 份最终权重逐一载入对应网络，核验结构、数值和文件完整性。作业区和各子集在训练开始前锁定。</p><nav><a href="protocol.json">主协议</a><a href="replication_plan.json">重复训练协议</a><a href="结果复核.json">结果复核与权重指纹</a><a href="权重复核.json">模型载入复核</a><a href="diagnostics/validation_diagnostic.json">边界诊断明细</a><a href="annotation_candidates/候选清单.csv">候选原图索引</a></nav></main></html>')
    temp=ROOT/'实验结果.working';temp.write_text(''.join(parts),encoding='utf-8');temp.replace(ROOT/'实验结果.html')
    print('Recounted and exported',len(SEEDS)*len(a),'fits.',flush=True)
if __name__=='__main__':build()
