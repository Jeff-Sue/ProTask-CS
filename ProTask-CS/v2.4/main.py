"""四模块调度与静态多轮回放。导入本文件不会调用外部服务。"""
import argparse
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from modules.pre_policy import PrePolicy
from modules.retriever import Retriever
from modules.knowledge_tree import KnowledgeTree
from modules.post_policy import PostPolicy
from services.client import Client
from services.config import DATA, OUTPUT, BATCH_SIZE, HISTORY_TURNS

def init_memory():
    return {
        "issue_state": {
            "current_issue": "",
            "query_history": []
        },
        "dialog_state": {
            "compressed_history": []
        },
        "evidence_state": {
            "active_cases": [],
            "topic_structure": {}
        },
        "interaction_state": {
            "stage": "Start",
            "last_action": "",
            "last_information": {},
            "action_history": []
        }
    }

def update_interaction_memory(memory, policy_state):
    label = str(policy_state.get("label", "")).strip()
    information = policy_state.get("information")

    if information is None:
        information = {}
    elif not isinstance(information, dict):
        information = {}

    interaction = memory["interaction_state"]

    interaction["last_action"] = label
    interaction["last_information"] = copy.deepcopy(information)
    interaction["action_history"].append({
        "label": label,
        "information": copy.deepcopy(information)
    })

    if label in {"AskMissingSlot", "AskClarification"}:
        interaction["stage"] = "Clarification"
    elif label in {"ExplainedResponse", "CaseRecommendation"}:
        interaction["stage"] = "Resolution"
    elif label == "Handoff":
        interaction["stage"] = "End"

    return memory

def run_turn(user, state, history, modules, dialog_id='', turn_id=0):
    """在副本上执行，失败不提交半轮状态。返回 (本轮结果, 新状态)。"""
    state = copy.deepcopy(state)
    pre_policy, retriever, knowledge_tree, post_policy = modules
    pre = pre_policy.run(user, state)
    state['issue_state'] = pre['issue_state']
    if pre['trigger']['evidence_mode'] == 'retrieve_new_evidence':
        cases = retriever.search(state['issue_state']['current_issue'], history)
        tree = knowledge_tree.build(state['issue_state']['current_issue'], history, cases, dialog_id, turn_id)
        state['evidence_state'] = {'active_cases':cases,'topic_structure':tree}
    post = post_policy.run(user, state)
    update_interaction_memory(state, post['policy'])
    result = {'turn_id':turn_id,'dialog_id':dialog_id,'user':user,'dialogue_history':history,
        'query':pre['query'],'trigger':pre['trigger'],
        'evidence':copy.deepcopy(state['evidence_state']['active_cases']),
        'topic_structure':copy.deepcopy(state['evidence_state']['topic_structure']), **post}
    return result, state


def run_dialogue(dialog_id, item, modules):
    state = init_memory()
    history = ''
    turns = []
    for index, message in enumerate(item['text']):
        if '用户' not in message:
            if '客服' in message:
                history += f"客服: {message['客服']}\n"
            continue
        user = message['用户']
        history += f'用户: {user}\n'
        golden = item['text'][index+1].get('客服','') if index+1 < len(item['text']) else ''
        result, state = run_turn(user,state,history,modules,dialog_id,index//2)
        result['golden_response'] = golden
        turns.append(result)
        # 静态回放：与原版一致，下一轮使用数据集客服回复。
        state['dialog_state']['compressed_history'].append({'user':user,'assistant':golden})
        state['dialog_state']['compressed_history'] = state['dialog_state']['compressed_history'][-HISTORY_TURNS:]
    return {'turns':turns,'final_memory':state}


def create_modules(client=None):
    client = client or Client()
    return PrePolicy(client), Retriever(client), KnowledgeTree(client), PostPolicy(client)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', '--data_path', default=str(DATA))
    parser.add_argument('--output', '--output_path', default=str(OUTPUT))
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int, default=300)
    parser.add_argument('--batch-size','--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--no-resume','--no_resume', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1 or args.start < 0 or args.limit < 0:
        parser.error('batch-size 必须为正数；start/limit 不能为负数')
    data = json.loads(Path(args.data).read_text(encoding='utf-8'))
    items = list(data.items())[args.start:args.start+args.limit]
    output = Path(args.output)
    results = json.loads(output.read_text(encoding='utf-8')) if output.exists() and not args.no_resume else {}
    pending = [(key,item) for key,item in items if key not in results]
    modules = create_modules()
    failed = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.batch_size) as pool:
        for start in range(0,len(pending),args.batch_size):
            batch = pending[start:start+args.batch_size]
            futures = [(key,pool.submit(run_dialogue,key,item,modules)) for key,item in batch]
            for key,future in futures:
                try:
                    results[key] = future.result()
                    print(f'完成: {key}', flush=True)
                except Exception as exc:
                    failed.append(key)
                    print(f'失败（未保存，可续跑）: {key}: {exc}', flush=True)
            temporary = output.with_suffix(output.suffix+'.tmp')
            temporary.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
            temporary.replace(output)
    if failed:
        raise SystemExit(f'{len(failed)} 个对话失败，请排查后续跑: {failed}')


if __name__ == '__main__':
    main()
