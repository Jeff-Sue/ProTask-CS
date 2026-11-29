import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.scu_rag import rag
from utils.multi_api import parallel_inference_dual_servers
import json
import copy
from api import test_pipeline
from tqdm import tqdm
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

data_path= "/home/aarc/CuhkszTeam/nas1/RUNTIME/data_processing/案例推荐筛选/data/10/带caseID对话.json"
with open(data_path, "r", encoding="utf-8") as f:
    data = json.load(f)
    data = list(data.items())[:300]

    tasks = []   # 每个任务包含 input + 元信息
    for dialog_id, dialogue_content in data:
        dialogue_history = []
        for turn_id, turn in enumerate(dialogue_content["text"]):
            if "用户" in turn:
                dialogue_history.append(f"user: {turn['用户']}")
            else:
                current_turn = f"assistant: {turn['客服']}"
                if "案例链接:" in current_turn:
                    tasks.append({
                        "input_text": "\n".join(dialogue_history),
                        "dialog_id": dialog_id,
                        "turn_id": turn_id,
                        "golden": current_turn
                    })
                dialogue_history.append(current_turn)
    
    save_data = []
    max_workers = 8  # 可根据机器/接口限流调到 4/8/16

    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:        
            future_to_meta = {
                    ex.submit(test_pipeline, t["input_text"], session): t
                    for t in tasks
                }
            for fut in tqdm(as_completed(future_to_meta), total=len(future_to_meta)):
                meta = future_to_meta[fut]
                result = fut.result()
                result["dialog_id"] = meta["dialog_id"]
                result["turn_id"] = meta["turn_id"]
                result["golden"] = meta["golden"]
                save_data.append(result)

save_path = f"/home/aarc/CuhkszTeam/nas1/RUNTIME/Baselines/HUAWEI基线/data/10/HUAWEI静态单轮2.json"
with open(save_path, "w", encoding="utf-8") as f:
    json.dump(save_data, f, indent=2, ensure_ascii=False)
