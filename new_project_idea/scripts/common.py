from pathlib import Path
import json
import yaml

ROOT = Path(__file__).resolve().parents[1]
def load_config(path=ROOT / "config.yaml"):
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)
def load_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]
def write_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        for row in rows: stream.write(json.dumps(row, ensure_ascii=False) + "\n")
