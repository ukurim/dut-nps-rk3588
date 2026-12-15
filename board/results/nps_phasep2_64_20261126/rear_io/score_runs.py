"""Re-score the fixed and real-time rear-output A/B with the existing project scorer."""
from pathlib import Path
import sys
import json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'flow_ab'))
from quality import labels, score

def main():
    gt=labels()
    result={}
    for dataset,runs in [('fixed',(1,)),('clean',(1,2,3,4))]:
        result[dataset]={}
        for arm in ('current','bound'):
            docs=[]
            for run in runs:
                for clip in (1,4,15):
                    phase='live' if dataset=='clean' else 'fixed'
                    d=json.loads((HERE/dataset/f'{run}_{clip}_{arm}'/f'{phase}_1_1_2.json').read_text())
                    assert d['nps_score']==0.23267723619937897
                    docs.append((run,clip,d))
            result[dataset][arm]=score(docs,gt)
    assert result['fixed']['current']==result['fixed']['bound']
    (HERE/'quality_summary.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    main()
