"""网页与四模块的适配层；每个浏览器会话持有独立实例。"""
import copy
import time
from main import init_memory, create_modules, run_turn
from services.config import HISTORY_TURNS

class MemoryAgent:
    def __init__(self, mode='single', show_state=False):
        self.memory = init_memory()
        self.last_turn_state = {}
        self.turn = 0

    def reply(self, history):
        if not history or history[-1]['role'] != 'user':
            raise ValueError('最后一条消息必须为用户输入')
        user = history[-1]['content']
        text = ''.join(('用户' if m['role']=='user' else '客服') + ': ' + m['content'] + '\n' for m in history)
        started = time.perf_counter()
        # 按需建立网络客户端，避免 Gradio 深拷贝带锁对象。
        modules = create_modules()
        latency = {}
        def timed(obj, method, key):
            original = getattr(obj, method)
            def wrapped(*args, **kwargs):
                begin = time.perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    latency[key] = (time.perf_counter()-begin)*1000
            setattr(obj, method, wrapped)
        for obj, method, key in (
            (modules[0],'predict_query','query_ms'),(modules[0],'predict_trigger','trigger_ms'),
            (modules[1],'search','rag_ms'),(modules[2],'build','topic_ms'),
            (modules[3],'predict_policy','policy_ms'),(modules[3],'generate_response','response_ms')):
            timed(obj, method, key)
        result, state = run_turn(user, self.memory, text, modules, 'web', self.turn)
        reply = result['response']
        state['dialog_state']['compressed_history'].append({'user':user,'assistant':reply})
        state['dialog_state']['compressed_history'] = state['dialog_state']['compressed_history'][-HISTORY_TURNS:]
        latency['total_ms'] = (time.perf_counter()-started)*1000
        self.memory = state
        self.turn += 1
        self.last_turn_state = dict(query=result['query'],trigger=result['trigger'],
            evidence=copy.deepcopy(state['evidence_state']),policy=result['policy'],response=reply,latency=latency)
        return reply
