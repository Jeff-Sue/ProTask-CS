"""网络传输与 JSON 解析；不包含业务决策。依赖在调用时加载。"""
import json
import re
import time
import threading
from .config import SERVICES, RETRIEVER, API_KEY

def parse_json_object(value):
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    value = re.sub(r"<think>.*?</think>", "", value, flags=re.S).strip()
    candidates = [value]
    candidates += re.findall(r"```(?:json)?\s*(.*?)```", value, flags=re.I | re.S)
    start, end = value.find("{"), value.rfind("}")
    if start >= 0 and end > start:
        candidates.append(value[start : end + 1])
    for item in candidates:
        try:
            parsed = json.loads(item.strip())
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            pass
    return {}

class Client:
    def __init__(self):
        self.clients = {}
        self.index = 0
        self.lock = threading.Lock()

    def call_llm(self, service, prompt, data, validate=None):
        from openai import OpenAI
        config = SERVICES[service]
        error = None
        max_tokens = config['max_tokens']
        for attempt in range(config['retries'] + 1):
            try:
                with self.lock:
                    url = config['urls'][self.index % len(config['urls'])]
                    self.index += 1
                    if url not in self.clients:
                        self.clients[url] = OpenAI(base_url=url, api_key=API_KEY, timeout=config['timeout'], max_retries=0)
                    client = self.clients[url]
                user = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
                options = {}
                if service == 'policy':
                    options['extra_body'] = {'chat_template_kwargs': {'enable_thinking': False}}
                elif service == 'general':
                    options.update(top_p=0.5, presence_penalty=1.5,
                        extra_body={'top_k': 1, 'chat_template_kwargs': {'enable_thinking': False}})
                elif service == 'tree':
                    options['frequency_penalty'] = 0 if attempt == 0 else 0.2
                response = client.chat.completions.create(model=config['model'],
                    messages=[{'role':'system','content':prompt},{'role':'user','content':user}],
                    temperature=0.2 if service == 'tree' and attempt else 0,
                    max_tokens=max_tokens, **options)
                choice = response.choices[0]
                if choice.finish_reason == 'length':
                    raise ValueError('模型输出被截断')
                result = parse_json_object(choice.message.content)
                if not result:
                    raise ValueError('模型未返回有效 JSON 对象')
                return validate(result) if validate else result
            except Exception as exc:
                error = exc
                context = re.search(r'maximum context length is (\d+) tokens', str(exc), re.I)
                tokens = re.search(r'\((\d+) in the messages,', str(exc))
                if context and tokens:
                    allowed = int(context.group(1)) - int(tokens.group(1)) - 128
                    if allowed < 64:
                        break
                    max_tokens = min(max_tokens, allowed)
                if attempt < config['retries']:
                    time.sleep(min(2 ** attempt, 4))
        raise RuntimeError(f'{service} 调用失败: {error}') from error

    def call_retriever(self, query, history):
        import requests
        for attempt in range(RETRIEVER['retries'] + 1):
            try:
                response = requests.post(RETRIEVER['url'], json={'dialogue':history,'query':query}, timeout=RETRIEVER['timeout'])
                response.raise_for_status()
                return response.json()['cases']
            except Exception:
                if attempt == RETRIEVER['retries']:
                    raise
                time.sleep(min(2 ** attempt, 4))
