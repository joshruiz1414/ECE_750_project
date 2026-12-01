"""GPU and end-to-end preflight for model, KVPress, and the adaptive controller."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from kvpress import KnormPress
from adaptive_kvpress.adaptive_knorm import AdaptiveKnormPress
from adaptive_kvpress.inference import run_example
from adaptive_kvpress.model import load_model
from scripts.common import ROOT, load_config, load_jsonl

def main():
    if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable; sanity check targets the configured GPU')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    cfg=load_config(); model,tokenizer=load_model(**cfg['model']); sample=load_jsonl(ROOT/'data/sample.jsonl')[0]
    print('Knorm:', KnormPress(compression_ratio=.25))
    med=cfg['adaptive']['medium_threshold']; high=cfg['adaptive']['high_threshold']
    if med is None or high is None: raise SystemExit('Run scripts/calibrate.py and fill adaptive thresholds first')
    press=AdaptiveKnormPress(candidate_ratios=tuple(cfg['compression']['candidate_ratios']),medium_threshold=med,high_threshold=high)
    result=run_example(model,tokenizer,sample,device=cfg['model']['device'],max_new_tokens=16,press=press,repeats=1,warmups=0)
    if not press.statistics: raise RuntimeError('No compression statistics were recorded')
    print('Generated:',result['prediction']); print('Stats:',press.statistics)
if __name__=='__main__': main()
