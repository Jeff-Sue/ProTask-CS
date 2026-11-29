import requests
import os
import sys
import re
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

def clean_html(raw_html):
    # 去除所有 HTML 标签
    clean = re.sub(r'<[^>]+>', '', raw_html)
    # 去除多余空白
    clean = re.sub(r'\s+', ' ', clean).strip()
    clean.replace('&nbsp','')
    return clean


def split_role(input_pure_text):
    input_text_split = input_pure_text.split('\n')
    new_input_text_split = []
    new_input_text_line = ""

    for input_text_line in input_text_split:
        line = input_text_line.strip()

        # 遇到新角色行：先保存上一段，再开启新段
        if line.startswith('user:') or line.startswith('assistant:'):
            if new_input_text_line:
                new_input_text_split.append(new_input_text_line.strip())
            new_input_text_line = line
        else:
            # 非角色行，拼接到当前段（保留换行）
            if new_input_text_line:
                new_input_text_line += '\n' + line
            else:
                # 兼容文本开头不是 user/assistant 的情况
                new_input_text_line = line

    # 收尾
    if new_input_text_line:
        new_input_text_split.append(new_input_text_line.strip())

    return new_input_text_split


def process_input_pure_text(input_pure_text):
    test_input = {
        "session_id": "abc123",
        "FLAG_AIG_completed": False,
        "old_messages": [],
        "new_messages": [],
        "language": "zh",
    }
    new_input_text_split = split_role(input_pure_text)
    
    for input_text_line in new_input_text_split:
        if '用户：' in input_text_line or '用户:' in input_text_line:
            tmp_role = 'user'
            text_content = input_text_line[3:].strip()
        elif 'user:' in input_text_line or 'user：' in input_text_line:
            tmp_role = 'user'
            text_content = input_text_line[5:].strip()
        elif 'robot:' in input_text_line or len(input_text_line)<3:
            continue
        else:
            tmp_role = 'assistant'
            if '坐席助手' in input_text_line:
                text_content = input_text_line[5:].strip()
            elif 'assistant' in input_text_line:
                text_content = input_text_line[10:].strip()
            else:
                text_content = input_text_line[3:].strip()
        msg = {'role': tmp_role, 'content': {"text": text_content, "files": []}}
        test_input['new_messages'].append(msg)
    return test_input


def split_role(text):
    pattern = re.compile(r'(user|assistant)\s*[：:]\s*(.*?)(?=(?:\n(?:user|assistant)\s*[：:])|\Z)', re.S)
    result = []
    for role, content in pattern.findall(text):
        result.append(f"{role}: {content}")
    return result


def test_pipeline(input_pure_text, session=None):
    url = "http://10.67.43.14:8276/start_support_assistant"
    headers = {"Content-Type": "application/json"}

    # # 第一种输入方式，直接使用标准格式
    # test_input = {
    #     "session_id": "abc123",
    #     "FLAG_AIG_completed": False,
    #     "old_messages": [],
    #     "new_messages": [
    #         {"role": "agent", "content": {"text": "您好，您已接入IT热线，请问有什么可以帮您的？", "files": []}},
    #         {
    #             "role": "user",
    #             "content": {
    #                 "text": "english?",
    #                 "files": []
    #             }
    #         },
    #     ],
    #     "language": "zh",
    # }

    # 第二种输入方式，使用前处理函数
    # input_pure_text = '''user: welink语音 提示 检测到隐私权限设置 启动异常2025-10-14 17:29:15。我的语音其他人听不到，别人听不到我的声音'''

    test_input = process_input_pure_text(input_pure_text)
    # print("模型输入：", test_input)

    payload = test_input
    start_time = time.time()

    ## 多个并发请求
    sess = session or requests.Session()
    response = sess.post(url, json=payload, headers=headers)
    # response = requests.post(url, json=payload, headers=headers)
    end_time = time.time()
    if response.status_code == 200:
        result = response.json()
        result['model_input'] = test_input
        result['dialogue_content'] = split_role(input_pure_text)
        result['cost_time'] = end_time-start_time
        # print("\nreturn结果:", clean_html(str(result)))
        with open("res.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        # print(f"\n本次耗时：{end_time-start_time}秒")
    else:
        print("请求失败:", response.status_code, response.text)

    return result

if __name__ == "__main__":
    test_pipeline()




