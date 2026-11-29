"""动态会话与四模块适配。会话只提交完整成功的一轮。"""
import copy
import threading
import time
import uuid
from datetime import datetime

from main import init_memory, create_modules, run_turn
from services.config import HISTORY_TURNS


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


class MemoryAgent:
    def __init__(self, mock=False):
        self.memory = init_memory()
        self.turn = 0
        self.mock = mock
        self.last_turn_state = {}

    def reply(self, history):
        user = history[-1]['content']
        text = ''.join(('用户' if m['role'] == 'user' else '客服') + ': ' + m['content'] + '\n' for m in history)
        started = time.perf_counter()
        if self.mock:
            # 仅供 --mock 界面测试，页面上会明确标识，不请求内部服务。
            time.sleep(2)
            self.last_turn_state = dict(query={'query_mode':'rewrite','query_text':user,'reason':'模拟输出'},
                trigger={'trigger':False,'evidence_mode':'no_evidence_needed','reason':'界面测试'},
                evidence=copy.deepcopy(self.memory['evidence_state']),
                policy={'label':'AskMissingSlot','information':{'dimension':'错误提示'},'reason':'模拟输出'},
                latency={'total_ms':(time.perf_counter()-started)*1000})
            reply = '**这是界面测试回复，未调用内部模型。**\n\n请补充具体错误提示，或描述出现问题的步骤。'
        else:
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
                (modules[0], 'predict_query', 'query_ms'), (modules[0], 'predict_trigger', 'trigger_ms'),
                (modules[1], 'search', 'rag_ms'), (modules[2], 'build', 'topic_ms'),
                (modules[3], 'predict_policy', 'policy_ms'), (modules[3], 'generate_response', 'response_ms')):
                timed(obj, method, key)
            client = modules[0].client
            try:
                result, state = run_turn(user, self.memory, text, modules, 'web', self.turn)
            finally:
                # 不把网络连接和锁保存在会话中；每轮结束后释放客户端。
                for connection in getattr(client, 'clients', {}).values():
                    try:
                        connection.close()
                    except Exception:
                        pass
            self.memory = state
            reply = result['response']
            latency['total_ms'] = (time.perf_counter()-started)*1000
            self.last_turn_state = dict(query=result['query'], trigger=result['trigger'],
                evidence=copy.deepcopy(state['evidence_state']), policy=result['policy'], latency=latency)
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError('模型没有返回有效回复')
        self.memory['dialog_state']['compressed_history'].append({'user':user, 'assistant':reply})
        self.memory['dialog_state']['compressed_history'] = self.memory['dialog_state']['compressed_history'][-HISTORY_TURNS:]
        self.turn += 1
        self.last_turn_state['response'] = reply
        return reply


class Session:
    """请求令牌防止重复提交，以及重启后的旧请求回写。"""
    def __init__(self, mock=False):
        self.lock = threading.RLock()
        self.mock = mock
        self.reset()

    def reset(self):
        with self.lock:
            self.session_id = 'web_' + uuid.uuid4().hex
            self.created_at = now()
            self.agent = MemoryAgent(self.mock)
            self.history = []
            self.trace = []
            self.feedback = {}
            self.pending = None
            self.error = ''

    def begin(self, user):
        with self.lock:
            if self.pending:
                return None
            token = uuid.uuid4().hex
            self.pending = token
            self.error = ''
            return token, copy.deepcopy(self.agent), self.history + [{'role':'user', 'content':user}]

    def commit(self, token, agent, history, reply):
        with self.lock:
            if token != self.pending:
                return False
            self.agent = agent
            self.history = history + [{'role':'assistant', 'content':reply}]
            snap = agent.last_turn_state
            self.trace.append(dict(turn=len(self.trace)+1, user=history[-1]['content'], response=reply,
                query_state=copy.deepcopy(snap.get('query', {})), trigger_state=copy.deepcopy(snap.get('trigger', {})),
                evidence_state=copy.deepcopy(snap.get('evidence', {})), policy_state=copy.deepcopy(snap.get('policy', {})),
                latency=copy.deepcopy(snap.get('latency', {})), created_at=now()))
            self.pending = None
            return True

    def fail(self, token, error):
        with self.lock:
            if token != self.pending:
                return False
            self.pending = None
            self.error = str(error)
            return True

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(dict(session_id=self.session_id, created_at=self.created_at,
                history=self.history, trace=self.trace, feedback=self.feedback))
