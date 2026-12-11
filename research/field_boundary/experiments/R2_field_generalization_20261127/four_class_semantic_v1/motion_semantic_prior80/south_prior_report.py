"""Standalone human-readable check of the projected previous-frame semantics."""
import base64
import json
from pathlib import Path

folder=Path(__file__).resolve().parent
data=json.loads((folder/'南区前帧传播核验.json').read_text())
names={'common':'全部有历史对应的标注像素','boundary5':'其中，距四类交界不超过 5 像素',
       'motion_lt_1px':'像移小于 1 像素','motion_1_to_3px':'像移 1 至小于 3 像素','motion_ge_3px':'像移至少 3 像素'}
counts=data['counts']
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>南区历史语义预测核验</title><style>body{max-width:980px;margin:34px auto;padding:0 20px;color:#182e32;font:16px/1.65 system-ui}h1{font-size:29px}h2{font-size:21px}table{border-collapse:collapse;width:100%;border-top:2px solid;border-bottom:2px solid;font-variant-numeric:tabular-nums}td,th{padding:7px;text-align:right}td:first-child,th:first-child{text-align:left}thead tr{border-bottom:1px solid}p{max-width:84ch}section{overflow-x:auto}a{color:#00686a}</style><main><h1>南区历史语义预测核验</h1>'''
page+=f"<p>在已固定的 370 张南区图中，有 {counts['frames_with_forecast']} 张具备历史点云对应。统计覆盖 {counts['common_labeled']:,} 个标注像素，占全部南区标注像素的 {100*counts['common_labeled']/counts['all_labeled']:.2f}%。</p>"
page+='''<p>将同一前帧 RGB 模型产生的四类概率分别保持原位，或按当时可用的 GNSS、IMU 和激光点云预测 100 毫秒后的位置。两种方法在完全相同的目标像素上用人工区域标签评分。当前帧图像只在后续训练的融合模型中参与判断。</p>'''
def table(rows,seed_column):
    heads=['范围']+(['随机种子'] if seed_column else [])+['像素数','原位复制 mIoU','运动投影 mIoU','差值（百分点）']
    out='<section><table><thead><tr>'+''.join(f'<th>{v}</th>' for v in heads)+'</tr></thead><tbody>'
    for r in rows:
        values=[names[r['区域']]]+([r['种子']] if seed_column else [])+[f"{r['同一批标注像素']:,}",f"{r['原位复制_mIoU百分比']:.2f}%",f"{r['车辆运动投影_mIoU百分比']:.2f}%",f"{r['差值_百分点']:+.3f}"]
        out+='<tr>'+''.join(f'<td>{v}</td>' for v in values)+'</tr>'
    return out+'</tbody></table></section>'
page+='<h2>三个随机种子的平均结果</h2>'+table([x for x in data['summary'] if x['种子']=='三种子均值'],False)
page+=f"<p>工作分辨率为 416 × 320，有标注且有对应的像素中，预测像移的中位数为 {data['labeled_displacement_px']['median']:.2f} 像素。实录前后帧的实际间隔中位数为 {data['actual_interval_ms']['median']:.2f} 毫秒。</p>"
page+='<h2>逐种子核对</h2>'+table([x for x in data['summary'] if x['种子']!='三种子均值' and x['区域'] in ('common','boundary5')],True)
csv=base64.b64encode(b'\xef\xbb\xbf'+(folder/'南区前帧传播对照.csv').read_bytes()).decode('ascii')
page+=f'<p><a download="南区前帧传播对照.csv" href="data:text/csv;base64,{csv}">下载全部分组的 CSV</a>　<a href="训练曲线.html">查看正在训练的融合模型</a></p></main></html>'
(folder/'南区历史预测核验.html').write_text(page,encoding='utf-8')
