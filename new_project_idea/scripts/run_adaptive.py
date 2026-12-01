import argparse, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from adaptive_kvpress.adaptive_knorm import AdaptiveKnormPress
from adaptive_kvpress.inference import run_example
from adaptive_kvpress.metrics import exact_match, token_f1
from adaptive_kvpress.model import load_model
from scripts.common import ROOT, load_config, load_jsonl, write_jsonl

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default=str(ROOT/'config.yaml')); p.add_argument('--dataset'); a=p.parse_args(); cfg=load_config(a.config)
    press=AdaptiveKnormPress(candidate_ratios=tuple(cfg['compression']['candidate_ratios']),**cfg['adaptive'])
    model,tokenizer=load_model(**cfg['model']); output=[]
    for row in load_jsonl(a.dataset or cfg['evaluation']['dataset']):
        start=len(press.statistics)
        result=run_example(model,tokenizer,row,device=cfg['model']['device'],max_new_tokens=cfg['evaluation']['max_new_tokens'],press=press,
            repeats=cfg['evaluation']['timing_runs'],warmups=cfg['evaluation']['warmup_runs'])
        result.update({'id':row['id'],'reference':row['answer'],'method':'adaptive_knorm','exact_match':exact_match(result['prediction'],row['answer']),
            'token_f1':token_f1(result['prediction'],row['answer']),'compression_statistics':press.statistics[start:]})
        output.append(result)
    out=ROOT/cfg['results_dir']; write_jsonl(out/'adaptive_knorm.jsonl',output)
    write_jsonl(out/'adaptive_layers.jsonl',[s for row in output for s in row['compression_statistics']])
    print(f'Saved {len(output)} examples and per-layer compression statistics')
if __name__=='__main__': main()
