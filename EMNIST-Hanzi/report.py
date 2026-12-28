"""A standalone HTML report, calculated from the archived panel and clean tests."""
from evaluate import *
# The committed tables work without the datasets or any prediction caches.
if '--run' not in sys.argv:
    OUT = ROOT / 'results'

def build():
    stats=json.loads((OUT/'summary.json').read_text(encoding='utf8'))
    diag=json.loads((OUT/'compact_diagnostics.json').read_text(encoding='utf8'))
    models=stats['models']
    def read_csv(name):
        with (OUT/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    rows=read_csv('positions')
    letters=read_csv('classes')
    names={'g':'相位补偿 INT8','b':'双谱 INT8','phase360':'相位补偿 360 B','phase301':'相位补偿 301 B','mag154':'幅度谱 154 B'}
    body=['''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>3,817 类中英文手写字符识别</title><style>
*{box-sizing:border-box}body{margin:auto;max-width:1020px;padding:30px 20px;color:#163548;background:#fcfdfc;font:16px/1.68 system-ui,"Microsoft YaHei",sans-serif}
h1,h2{line-height:1.35;margin:10px 0}h1{font-size:clamp(26px,4vw,40px)}h2{font-size:23px}section{border-top:1px solid #c5d8d5;padding:18px 0;margin-top:18px}
header,a,strong,summary{color:#006355}header{font-size:13px;font-weight:700;letter-spacing:.08em}p{max-width:850px}small{color:#466073}
.scroll{overflow-x:auto}table{width:100%;white-space:nowrap;border-collapse:collapse;text-align:right;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:9px 10px;border-bottom:1px solid #dce6e5}th{color:#38596b}th:first-child,td:first-child{text-align:left}
.grid{border-spacing:3px;border-collapse:separate}.grid td,.grid th{text-align:center;border:0;padding:6px 5px}.grid td{border-radius:3px}
.center{outline:2px solid #203c49;font-weight:700}summary{cursor:pointer;font-weight:600}details{margin:18px 0}
</style></head><body><header>EMNIST BYCLASS × CASIA-OLHWDB 1.1</header><h1>加入 3,755 个汉字后，识别表现如何？</h1>
<p>用 1,596,505 张训练图拟合五个分类器。每张测试图都从数字、大小写英文字母和汉字共 3,817 个类别中选一个。中文来自 240 位训练书写者和另外 60 位测试书写者。将笔迹转成 28×28 灰度图后，模型只读取图像。</p>
<section><h2>全量原图测试</h2><p>共 340,882 张，包含 224,559 张汉字和 116,323 张数字与字母。下表各项均为准确率，按真实标签分组。</p>
<div class="scroll"><table><tr><th>模型</th><th>总体</th><th>汉字</th><th>数字和字母</th><th>数字</th><th>大写</th><th>小写</th></tr>''']
    for name,title in names.items():
        g=models[name]['groups']
        body.append(f'<tr><td>{title}</td>'+''.join(f'<td>{g[q]["clean_pct"]:.2f}%</td>' for q in GROUPS)+'</tr>')
    body.append('</table></div><small>INT8 相位版的参数占 717,596 字节，双谱版占 2,442,880 字节。三份压缩程序的字节数包含源码和权重。</small></section>')
    body.append('<section><h2>平移测试</h2><p>随机种子 3817。汉字每类取 3 张，数字与字母每类约取 5%，共 17,078 张。对每张图在横、纵各 −4 至 +4 像素的 81 个位置分别重新预测。空白处补零。平均分和最差位置包含边界裁切。改判数只统计非零像素全部保留且非原位的图像对。</p>')
    for grp,title in [('hanzi','汉字样本'),('all','全部抽样字符')]:
        body.append(f'<h3>{title}</h3><div class="scroll"><table><tr><th>模型</th><th>样本原图</th><th>81 处均值</th><th>最低</th><th>未裁切对照</th><th>未裁切改判</th></tr>')
        for name,model in names.items():
            g=models[name]['groups'][grp]
            body.append(f'<tr><td>{model}</td><td>{g["panel_clean_pct"]:.2f}%</td><td>{g["mean81_pct"]:.2f}%</td><td>{g["worst_pct"]:.2f}%</td><td>{g["intact_pairs"]:,}</td><td>{g["intact_flips"]:,}</td></tr>')
        body.append('</table></div>')
    body.append('</section><section><h2>11,265 张汉字的逐位置准确率</h2><p>向下和向右为正，数值单位为 %。深色框标出原位。橙色越深，准确率相对原位的降幅越大。绿色表示与原图接近或更高。</p>')
    for name in ('g','b'):
        data={(int(r['dy']),int(r['dx'])):float(r['accuracy_pct']) for r in rows if r['model']==name and r['group']=='hanzi'}
        body.append(f'<h3>{names[name]}</h3><div class="scroll"><table class="grid"><tr><th>↓ 行 / 列 →</th>'+''.join(f'<th>{j}</th>' for j in range(-4,5))+'</tr>')
        for i in range(-4,5):
            body.append(f'<tr><th>{i}</th>')
            for j in range(-4,5):
                v=data[i,j]
                loss=max(0,min(1,(data[0,0]-v)/4))
                color=tuple(round(a+(b-a)*loss) for a,b in zip((220,241,233),(238,151,102)))
                cl='center' if i==j==0 else ''
                body.append(f'<td class="{cl}" style="background:rgb{color}">{v:.2f}</td>')
            body.append('</tr>')
        body.append('</table></div>')
        body.append('<p>原图中最常见的汉字误判有 '+'、'.join(f'{a} → {b}（{n} 次）' for a,b,n in models[name]['top_hanzi_confusions'][:5])+'。</p>')
    body.append('</section><section><h2>极限压缩的限制</h2><p>以单字符编码生成一整行类别权重时，所有汉字对应的指数都已超过 64。偶数底数的幂在 64 位整数运算中归零。数字与英文字母排在前 62 类，靠后的汉字无法利用这部分特征。其他限制还包括标签顺序、类别频率及搜索预算。</p><div class="scroll"><table><tr><th>程序</th><th>特征总数</th><th>对全部汉字权重为零的特征数</th><th>全部原图中预测为汉字的次数</th></tr>')
    for name,d in diag.items():
        body.append(f'<tr><td>{names[name]}</td><td>{d["features"]}</td><td>{d["zero_on_every_hanzi"]}</td><td>{d["hanzi_predictions_across_all_images"]}</td></tr>')
    body.append('''</table></div></section>
<p>此处采用随机分组训练的线性分类器。不同数据源的笔宽、留白及采集方式不同。结果仅适用于本次联合单字符任务。平移后不改判也可能是一直判断错误。</p>
<small>数据来自 <a href="https://www.nist.gov/itl/products-and-services/emnist-dataset">NIST EMNIST</a> 与 <a href="https://nlpr.ia.ac.cn/databases/handwriting/Download.html">CASIA-OLHWDB</a>。CASIA 数据仅用于学术研究。C.-L. Liu et al., CASIA Online and Offline Chinese Handwriting Databases, ICDAR 2011.</small></body></html>''')
    (ROOT/'EMNIST-Hanzi.html').write_text(''.join(body),encoding='utf8')
if __name__=='__main__':build()
