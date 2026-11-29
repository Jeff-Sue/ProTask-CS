"""华为客服客户端。无导入副作用；每个对话使用独立 session_id。"""
import html
import os
import re
import requests

URL = os.getenv('HUAWEI_BASELINE_URL', 'http://10.67.43.14:8276/start_support_assistant')
TIMEOUT = float(os.getenv('HUAWEI_BASELINE_TIMEOUT', '120'))


def clean_html(text):
    text = re.sub(r'<(?:br\s*/?|/p|/div)>', '\n', text, flags=re.I)
    return html.unescape(re.sub(r'<[^>]+>', '', text)).strip()


def extract_reply(data):
    path = os.getenv('HUAWEI_RESPONSE_PATH', '').strip()
    if path:
        value = data
        for key in path.split('.'):
            value = value[int(key)] if isinstance(value, list) else value[key]
        if isinstance(value, str) and value.strip():
            return clean_html(value)
        raise ValueError('HUAWEI_RESPONSE_PATH 指向的字段不是有效文本')
    # 仅识别常见的明确回复字段；未知结构必须确认，不能把整个 JSON 当回复。
    if isinstance(data, str) and data.strip():
        return clean_html(data)
    if isinstance(data, dict):
        for key in ('response', 'answer', 'reply', 'text'):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return clean_html(value)
        for key in ('data', 'result'):
            if isinstance(data.get(key), dict):
                try:
                    return extract_reply(data[key])
                except ValueError:
                    pass
    raise ValueError('未识别华为回复字段，请配置 HUAWEI_RESPONSE_PATH，例如 data.answer；返回字段：' + ','.join(data.keys() if isinstance(data, dict) else []))


def reply(history, session_id, transport=None):
    messages = [{'role': m['role'], 'content': {'text': m['content'], 'files': []}} for m in history]
    payload = dict(session_id=session_id, FLAG_AIG_completed=False,
                   old_messages=[], new_messages=messages, language='zh')
    # 保留原接口全历史输入约定，不推测 old_messages 的增量协议。
    sender = transport or requests
    response = sender.post(URL, json=payload, timeout=TIMEOUT)
    response.raise_for_status()
    data = response.json()
    return extract_reply(data), data


def test_pipeline(input_pure_text, session=None, session_id=None):
    """兼容旧文本调用；返回原始 JSON 和回复，不写共享 res.json。"""
    import uuid
    pattern = r'(user|assistant)\s*[：:]\s*(.*?)(?=\n(?:user|assistant)\s*[：:]|\Z)'
    history = [{'role': role, 'content': text.strip()} for role, text in re.findall(pattern, input_pure_text, re.S)]
    if not history or history[-1]['role'] != 'user':
        raise ValueError('输入必须包含 user: 且最后一条为用户消息')
    import time
    messages = [{'role': m['role'], 'content': {'text': m['content'], 'files': []}} for m in history]
    payload = dict(session_id=session_id or 'baseline_' + uuid.uuid4().hex,
                   FLAG_AIG_completed=False, old_messages=[], new_messages=messages, language='zh')
    started = time.perf_counter()
    response = (session or requests).post(URL, json=payload, timeout=TIMEOUT)
    response.raise_for_status()
    raw = response.json()
    if not isinstance(raw, dict):
        raise ValueError('批量接口预期返回 JSON 对象')
    result = dict(raw)
    result.update(model_input=payload, dialogue_content=[m['role'] + ': ' + m['content'] for m in history],
                  cost_time=time.perf_counter()-started)
    return result
