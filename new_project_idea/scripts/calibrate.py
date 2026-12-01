"""Estimate unsupervised boundary-gap thresholds on a separate calibration split.

The quantiles initialize a controller; they do not optimize answer quality. Compare
quality under fixed ratios on this calibration split before adopting thresholds.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from adaptive_kvpress.adaptive_knorm import AdaptiveKnormPress
from adaptive_kvpress.inference import run_example
from adaptive_kvpress.model import load_model
from scripts.common import ROOT, load_config, load_jsonl

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default=str(ROOT/'config.yaml')); p.add_argument('--dataset',default=str(ROOT/'data/calibration.jsonl'))
    a=p.parse_args(); cfg=load_config(a.config); model,tokenizer=load_model(**cfg['model'])
    press=AdaptiveKnormPress(candidate_ratios=tuple(cfg['compression']['candidate_ratios']),medium_threshold=0.0,high_threshold=0.0)
    for row in load_jsonl(a.dataset):
        run_example(model,tokenizer,row,device=cfg['model']['device'],max_new_tokens=1,press=press,repeats=1,warmups=0)
    gaps=sorted(s['score_separation'] for s in press.statistics)
    if len(gaps)<2: raise SystemExit('Need at least two recorded layer/example gaps to estimate thresholds')
    low=gaps[int((len(gaps)-1)*.5)]; high=gaps[int((len(gaps)-1)*.8)]
    result={'medium_threshold':low,'high_threshold':max(low,high),'method':'50th/80th percentiles of calibration boundary gaps; quality not optimized','num_layer_observations':len(gaps)}
    out=ROOT/cfg['results_dir']/'calibration_thresholds.json'; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f'Wrote {out}. Review calibration quality tradeoffs before copying thresholds into config.yaml.')
if __name__=='__main__': main()
