"""部署地址和运行参数统一在此修改。"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/10/带caseID对话.json"
OUTPUT = ROOT / "results/all_sft.json"
BATCH_SIZE = 2
HISTORY_TURNS = 5
RETRIEVER = {"url": "http://localhost:8089/process", "timeout": 30, "retries": 2}
SERVICES = {
    "query": dict(urls=["http://127.0.0.1:8861/v1"], model="query-predictor", max_tokens=1024, timeout=120, retries=2),
    "tree": dict(urls=["http://127.0.0.1:8860/v1"], model="topic-generator", max_tokens=4096, timeout=300, retries=2),
    "policy": dict(urls=["http://127.0.0.1:8862/v1"], model="policy-predictor", max_tokens=1024, timeout=120, retries=2),
    "general": dict(urls=[f"http://localhost:{port}/v1" for port in (8848,8849,8850)], model="qwen3-32b", max_tokens=2048, timeout=120, retries=2),
}
API_KEY = "EMPTY"
