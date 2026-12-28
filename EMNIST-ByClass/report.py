"""Render a standalone, script-free HTML summary from the verified tables."""
from data_io import *
import json,csv,html
# The committed tables work without the datasets or any prediction caches.
if '--run' not in sys.argv:
    OUT = ROOT / 'results'

def build():
    d=json.loads((OUT/'summary.json').read_text())
    def readcsv(name):
        with (OUT/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
    grid=readcsv('positions.csv')
    cl=readcsv('classes.csv')
    names={'bispectrum':'双谱 · INT8','phase':'相位补偿 · INT8','phase358':'相位补偿 · 358 B','phase299':'相位补偿 · 299 B','mag153':'幅度谱 · 153 B'}
    body=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EMNIST ByClass 平移实验</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:36px 20px 48px;max-width:1020px;color:#132f3f;background:#fbfcfb;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}
h1,h2{letter-spacing:-.02em;line-height:1.3}h1{font-size:clamp(26px,4vw,38px);margin:6px 0 14px}h2{margin:6px 0 12px}header{font-size:13px;color:#176454;font-weight:700;letter-spacing:.09em}
p{max-width:850px}small{color:#495d66}section{margin-top:32px;padding-top:24px;border-top:1px solid #bbcdcd;break-inside:avoid}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}
th,td{padding:9px 10px;border-bottom:1px solid #dce4e4}th{color:#35596c;font-weight:600}th:first-child,td:first-child{text-align:left}
.grid{border-spacing:3px;border-collapse:separate}.grid td,.grid th{text-align:center;border:0;padding:7px 5px}.grid th{color:#465d68}.grid td{border-radius:3px}
.center{outline:2px solid #193947;font-weight:700}a{color:#12675c;text-decoration:underline;text-underline-offset:3px}summary{cursor:pointer;color:#12675c;font-weight:600;margin:15px 0}code{font:700 16px monospace}strong{color:#09584d}
</style>
<header>EMNIST BYCLASS &nbsp; / &nbsp; 62 类手写字符</header><h1>字符移动后，识别结果有多稳定？</h1>''']
    best=d['models']['bispectrum']
    body.append(f"<p>双谱模型在原图上答对 <strong>{best['clean_correct']:,} / {d['test']:,}</strong> 张。在未损失任何非零像素的 {d['intact_pairs']:,} 次平移中，有 <strong>{best['intact_flips']:,}</strong> 次改变了预测。这个指标也包括始终预测错误的样本。</p>")
    body.append('<div class="scroll"><table><tr><th>模型</th><th>原图</th><th>81 个位置平均</th><th>最差位置</th><th>宏平均召回率¹</th><th>未裁切时改判</th></tr>')
    for name,title in names.items():
        s=d['models'][name]
        body.append(f'<tr><td><a href="#{name}">{title}</a></td>'+''.join(f'<td>{s[k]:.2f}%</td>' for k in ('clean_pct','mean_81_pct','worst_pct','macro_recall_pct'))+f'<td>{s["intact_flips"]:,}</td></tr>')
    body.append('''</table></div><small>¹ 逐类计算原图召回率，再对 62 个类别等权平均。压缩版的字节数包含推理代码和内嵌权重，INT8 版的参数量另列。</small>
<p>用官方训练集的 697,932 张图重新拟合权重。每个位置都对 116,323 张测试图重新预测。图像仅做统一转置以恢复书写方向，未做居中或平移增强。向右和向下为正，边界外补零。81 个位置包含原图，未裁切一致率排除原图。</p>
<p>表内为各位置的准确率（%）。黑框标记原图，底色按相对原图的变化着色。<span style="background:#d7eee8">绿色表示持平或提高</span>，<span style="background:#f3b598">橙色越深表示降幅越大</span>。悬停可查看该位置的未裁切样本数。</p>''')
    for name,title in names.items():
        s=d['models'][name]
        rows={(int(r['dy']),int(r['dx'])):r for r in grid if r['model']==name}
        u=s['groups']
        unit="源码和权重" if name not in ('bispectrum','phase') else "量化参数"
        body.append(f'<section id="{name}"><h2>{title}</h2><small>{unit}共 {s["bytes"]:,} 字节。原图准确率按真实标签分组，数字 {u["digits"]["accuracy_pct"]:.2f}%，大写字母 {u["upper"]["accuracy_pct"]:.2f}%，小写字母 {u["lower"]["accuracy_pct"]:.2f}%。</small>')
        body.append('<div class="scroll"><table class="grid"><tr><th>↓ 行 / 列 →</th>'+''.join(f'<th>{j}</th>' for j in range(-4,5))+'</tr>')
        for i in range(-4,5):
            body.append(f'<tr><th>{i}</th>')
            for j in range(-4,5):
                r=rows[i,j]
                v=float(r['accuracy_pct'])
                loss=s['clean_pct']-v
                f=min(max(loss/2.5,0),1)
                color=tuple(round(a+(b-a)*f) for a,b in zip((215,238,232),(235,139,94)))
                css='center' if (i,j)==(0,0) else ''
                body.append(f'<td class="{css}" title="未裁切 {r["intact"]} 张，改判 {r["intact_flips"]} 张" style="background:rgb{color}">{v:.2f}</td>')
            body.append('</tr>')
        body.append('</table></div><details><summary>展开查看 62 类的原图识别结果</summary><div class="scroll"><table><tr><th>真实字符</th><th>样本</th><th>正确</th><th>召回率</th><th>最常误判为</th><th>该误判次数</th></tr>')
        for r in cl:
            if r['model']==name:
                body.append(f'<tr><td><code>{r["character"]}</code></td><td>{r["n"]}</td><td>{r["correct"]}</td><td>{float(r["recall_pct"]):.2f}%</td><td><code>{r["top_error"]}</code></td><td>{r["top_error_count"]}</td></tr>')
        body.append('</table></div></details><a href="#">回到总表</a></section>')
    body.append('<section><h2>被边界裁掉的内容有多少？</h2><p>下表仅看双谱模型。按图像损失的灰度总和占原图的比例分组，每组都用同一批样本比较平移前后，排除零位移。非零像素全部保留时，输出保持不变。被裁掉的灰度越多，改判越频繁。</p><div class="scroll"><table><tr><th>灰度损失</th><th>平移对数</th><th>平移前</th><th>平移后</th><th>改判率</th></tr>')
    for r in readcsv('ink_effects.csv'):
        if r['model']!='bispectrum':continue
        band=html.escape(r['ink_lost'].replace('none','0%'))
        body.append(f'<tr><td>{band}</td><td>{int(r["count"]):,}</td>'+''.join(f'<td>{float(r[k]):.2f}%</td>' for k in ('original_pct','shifted_pct','flip_pct'))+'</tr>')
    body.append('</table></div></section>')
    body.append('<p><small>数据来源为 <a href="https://www.nist.gov/itl/products-and-services/emnist-dataset">NIST EMNIST ByClass</a>。本次实验只评估单字符、整数像素平移，不涵盖旋转、缩放或自然场景。</small></p></html>')
    (ROOT/'EMNIST-ByClass.html').write_text(''.join(body),encoding='utf8')
if __name__=='__main__':build()
