"""Aggregate saved JSONL runs. Missing methods are omitted; no results are fabricated."""
import argparse, json
from pathlib import Path
import pandas as pd
from common import ROOT, load_config

def main():
    p=argparse.ArgumentParser(); p.add_argument('--results-dir'); a=p.parse_args(); cfg=load_config()
    folder=Path(a.results_dir or ROOT/cfg['results_dir']); rows=[]
    for file in sorted(folder.glob('*.jsonl')):
        if file.name=='adaptive_layers.jsonl': continue
        with open(file,encoding='utf-8') as stream: records=[json.loads(line) for line in stream if line.strip()]
        if records:
            frame=pd.DataFrame(records); row={'method':records[0].get('method',file.stem),'examples':len(frame)}
            for key in ['exact_match','token_f1','latency_seconds','latency_std_seconds','tokens_per_second','peak_memory_bytes']:
                if key in frame and frame[key].notna().any(): row[key]=float(frame[key].mean())
            stats=[s for record in records for s in record.get('compression_statistics',[])]
            if stats:
                row.update({'mean_compression_ratio':sum(s['compression_ratio'] for s in stats)/len(stats),
                    'mean_entries_before':sum(s['entries_before'] for s in stats)/len(stats),'mean_entries_after':sum(s['entries_after'] for s in stats)/len(stats)})
            rows.append(row)
    if not rows: raise SystemExit(f'No result JSONL files found in {folder}')
    table=pd.DataFrame(rows); print(table.to_string(index=False)); folder.mkdir(parents=True,exist_ok=True); table.to_csv(folder/'comparison.csv',index=False)
if __name__=='__main__': main()
