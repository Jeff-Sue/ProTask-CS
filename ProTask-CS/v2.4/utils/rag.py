import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


def rag(query, chat_content, use_chat):
    payload = {
        "query": query,
        "max_doc_num": 20,
        "index": "full_document",
        "search_strategy": "lexical&semantic",
        "use_chat": use_chat,
        "chat_content": chat_content,
        "chat_index": "full_document_ft_4_11",
        "chat_search_strategy": "semantic_title"
    }

    url = "http://10.67.43.6:9701/search"

    # 禁止 requests 读取系统代理环境变量
    session = requests.Session()
    session.trust_env = False

    response = session.post(
        url,
        json=payload,
        timeout=30
    )
    response.raise_for_status()
    result = response.json()

    cases = []
    occur_id = []

    for item in result["es_response"]["hits"]["hits"]:
        case_id = item["_source"]["caseId"]

        if case_id in result["case_ids"]:
            if case_id not in occur_id:
                occur_id.append(case_id)

                cases.append({
                    "case_id": case_id,
                    "title": item["_source"]["title"],
                    "content": item["_source"]["content"]
                })

    return cases

def zefeng_rag(dialog_history, query):
    payload = {
        "dialogue": dialog_history,
        "query": query,
    }
    cases = []
    url = "http://localhost:8089/process"
    response = requests.post(url, json=payload)
    response.raise_for_status()
    result = response.json()
    # print(result)
    occur_id = []


    # for item in result["result"]:
    #     case = {}
    #     if item["case_id"] in result["retrieved_case_ids"]:
    #         if item["case_id"] not in occur_id:
    #             occur_id.append(item["case_id"])
    #             cases = cases + str(item["case_id"]) + "\n"
    #             cases = cases + str(item["pruned_context"]) + "\n"
    for item in result["cases"]:
        case = {}
        case['case_id'] = item["case_id"]
        case['title'] = item["title"]
        case['keywords'] = item["keywords"]
        case['content'] = item["content"]
        cases.append(case)
    return cases


# def batch_zefeng_rag(dialog_history_list, query_list, max_doc_num=16):
#     results = [None] * len(dialog_history_list)
#     with ThreadPoolExecutor(max_workers=max_doc_num) as executor:
#         future_to_index = {
#             executor.submit(zefeng_rag, dialog): i
#             for i, dialog in enumerate(dialog_history_list)
#         }
#         with tqdm(total=len(dialog_history_list), desc="Processing") as pbar:
#             for future in as_completed(future_to_index):
#                 idx = future_to_index[future]
#                 results[idx] = future.result()
#                 pbar.update(1)
#     return results


def batch_zefeng_rag(dialog_history_list, query_list, max_doc_num=64):
    if len(dialog_history_list) != len(query_list):
        raise ValueError("dialog_history_list and query_list must have the same length.")

    results = [None] * len(dialog_history_list)
    with ThreadPoolExecutor(max_workers=max_doc_num) as executor:
        future_to_index = {
            executor.submit(zefeng_rag, dialog, query): i
            for i, (dialog, query) in enumerate(zip(dialog_history_list, query_list))
        }
        with tqdm(total=len(dialog_history_list), desc="Processing") as pbar:
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                results[idx] = future.result()
                pbar.update(1)
    return results
