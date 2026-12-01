import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptive_kvpress.baseline import make_baseline
from adaptive_kvpress.inference import run_example
from adaptive_kvpress.metrics import exact_match, token_f1
from adaptive_kvpress.model import load_model
from scripts.common import ROOT, load_config, load_jsonl, write_jsonl

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--compression', type=float, choices=[0, .25, .5, .75], required=True)
    parser.add_argument('--config', default=str(ROOT/'config.yaml')); parser.add_argument('--dataset')
    args = parser.parse_args(); cfg = load_config(args.config)
    model, tokenizer = load_model(**cfg['model']); output = []
    for row in load_jsonl(args.dataset or cfg['evaluation']['dataset']):
        result = run_example(model, tokenizer, row, device=cfg['model']['device'], max_new_tokens=cfg['evaluation']['max_new_tokens'],
            press=make_baseline(args.compression), repeats=cfg['evaluation']['timing_runs'], warmups=cfg['evaluation']['warmup_runs'])
        result.update({'id':row['id'], 'reference':row['answer'], 'method':'none' if args.compression == 0 else f'knorm_{args.compression:.2f}',
            'compression_ratio':args.compression, 'exact_match':exact_match(result['prediction'],row['answer']), 'token_f1':token_f1(result['prediction'],row['answer'])})
        output.append(result)
    name = 'no_compression' if args.compression == 0 else f'knorm_{int(args.compression*100)}'
    write_jsonl(ROOT/cfg['results_dir']/f'{name}.jsonl', output); print(f'Saved {len(output)} examples')
if __name__ == '__main__': main()
