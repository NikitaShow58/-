import json
import torch


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sync(device):
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
