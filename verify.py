"""Recompute all reported counts and check the literal classifiers on fresh samples."""
from audit import *
def main():
    if not __debug__:
        raise RuntimeError('Run this verification without -O')
    if not all((OUT / name).is_file() for name in ('grid.npz','literal.npy')):
        raise SystemExit('First run python literal_check.py and python grid.py')
    data=np.load(OUT/'grid.npz',allow_pickle=False)
    literal_predictions=np.load(OUT/'literal.npy',allow_pickle=False)
    x,y=dataset()
    assert np.array_equal(y,data['labels'])
    pred=data['predictions']
    assert np.array_equal(data['models'],list(FILES))
    assert pred.shape==(5,9,9,len(x)) and pred.max()<=9
    assert np.array_equal(literal_predictions,pred[:,4,4])
    kept=data['intact'].copy()
    assert kept[4,4].all()
    rows=list(csv.DictReader((REFERENCE/'positions.csv').open()))
    assert len(rows)==len(FILES)*81
    rows={(r['file'],int(r['dy']),int(r['dx'])):r for r in rows}
    idx=np.random.default_rng(88298).choice(len(y),8,replace=False)
    expected=json.loads((REFERENCE/'metrics.json').read_text())['models']
    for dy in range(-4,5):
        for dx in range(-4,5):
            image=shift(x,dy,dx)
            ok=kept[dy+4,dx+4]
            assert np.array_equal(ok,image.sum((1,2))==x.sum((1,2)))
            for j,n in enumerate(FILES):
                p=pred[j,dy+4,dx+4]
                assert np.array_equal(p[idx],literal(j,image[idx]))
                row=rows[n+'.py',dy,dx]
                assert int(row['correct'])==int((p==y).sum())
                assert int(row['no_foreground_lost'])==ok.sum()
                assert int(row['prediction_changes_when_intact'])==np.sum((p!=literal_predictions[j])&ok)
    kept[4,4]=False
    for j,n in enumerate(FILES):
        info=expected[n]
        match=pred[j]==y
        assert int((ROOT/(n+'.py')).stat().st_size)==info['bytes']
        assert keys[j]==info['key_bytes']
        assert info['sha256']==FILES[n]
        assert match[4,6].sum()==info['right2']
        assert match[7,4].sum()==info['down3']
        dy,dx=info['worst_dy_dx']
        assert match[dy+4,dx+4].sum()==info['worst_correct']
        assert np.sum(match[4,4])==info['clean_correct']
        assert np.sum(match,axis=-1).min()==info['worst_correct']
        assert round(100*match.mean(),5)==info['mean_pct']
        assert match.all((0,1)).sum()==info['correct_at_all']
        assert kept.sum()==info['intact_pairs']
        assert ((pred[j]!=pred[j,4,4])&kept).sum()==info['intact_changes']
        print(n,info['bytes'],info['clean_correct'],info['worst_correct'],info['intact_changes'],flush=True)
    print('Verified literal predictions, file sizes, grid, counts and 3,240 additional comparisons.')
if __name__=='__main__':main()
