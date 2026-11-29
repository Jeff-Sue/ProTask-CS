"""会话级 1:1 随机盲测。python ab_test/web.py [--mock] [--port 7867]"""
import argparse
import copy
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time
import uuid
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gradio as gr
from huawei_baseline import reply as huawei_reply
from web_platform.agent import MemoryAgent

LOG_DIR = Path(os.getenv('AB_LOG_DIR', str(ROOT / 'ab_test' / 'logs')))
MOCK = False


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


class Conversation:
    def __init__(self):
        self.session_id = 'ab_' + uuid.uuid4().hex
        self.model_type = secrets.choice(('huawei', 'zhice'))
        self.agent = MemoryAgent(mock=MOCK) if self.model_type == 'zhice' else None
        self.created_at = now()
        self.history = []
        self.turns = []
        self.events = []
        self.lock = threading.Lock()

    def save(self):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        data = dict(session_id=self.session_id, experiment='it_support_ab_v1',
                    model_type=self.model_type, mock=MOCK, created_at=self.created_at,
                    updated_at=now(), turns=self.turns, events=self.events)
        path = LOG_DIR / (self.session_id + '.json')
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
        tmp.replace(path)



# Gradio state stores only a session key, never locks or shared agent state.
SESSIONS = {}
REGISTRY_LOCK = threading.Lock()


def new_chat(key=None):
    c = Conversation()
    with c.lock:
        c.save()
    with REGISTRY_LOCK:
        SESSIONS[c.session_id] = c
        if key:
            SESSIONS.pop(key, None)
    return c.session_id, [], '', '新会话已开始。', gr.update(choices=[], value=None)


def send(user, key):
    user = (user or '').strip()
    c = SESSIONS.get(key)
    if c is None:
        key, _, _, _, _ = new_chat()
        c = SESSIONS[key]
    if not user:
        return key, c.history, '', '请输入问题。', gr.update()
    if not c.lock.acquire(blocking=False):
        return key, c.history, user, '正在处理上一条消息。', gr.update()
    try:
        history = c.history + [{'role': 'user', 'content': user}]
        begin = time.perf_counter()
        agent = copy.deepcopy(c.agent)
        try:
            if MOCK:
                answer = '【界面模拟测试】请补充出现问题时的具体情况。'
                raw = {'mock': True}
            elif c.model_type == 'huawei':
                answer, raw = huawei_reply(history, c.session_id)
            else:
                answer = agent.reply(history)
                raw = agent.last_turn_state
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError('服务未返回有效回复')
        except Exception as error:
            c.events.append(dict(type='request_error', model_type=c.model_type,
                                 user=user, error=str(error), created_at=now()))
            c.save()
            return key, c.history, user, '本次请求失败，请重试；会话分组保持不变。', gr.update()
        turns = c.turns + [dict(turn=len(c.turns)+1, model_type=c.model_type,
             user=user, response=answer, latency_ms=(time.perf_counter()-begin)*1000,
             raw=raw, feedback=None, feedback_history=[], created_at=now())]
        # 保存成功才提交这一轮，磁盘失败时保留输入以便明确处理。
        previous = c.turns
        c.turns = turns
        try:
            c.save()
        except Exception:
            c.turns = previous
            raise
        c.agent = agent
        c.history = history + [{'role': 'assistant', 'content': answer}]
        choices = [(f'第 {n} 轮', n) for n in range(1, len(turns)+1)]
        return key, c.history, '', '请选择轮次评价回复。', gr.update(choices=choices, value=len(turns))
    finally:
        c.lock.release()


def feedback(key, turn, rating, reason, comment):
    c = SESSIONS.get(key)
    if c is None or turn is None or not rating:
        return '请先选择已完成的轮次和评价。'
    with c.lock:
        index = int(turn)-1
        if not 0 <= index < len(c.turns):
            return '该轮次不存在。'
        item = dict(model_type=c.model_type, rating=rating, reason=reason,
                    comment=comment or '', created_at=now())
        old = copy.deepcopy(c.turns[index])
        c.turns[index]['feedback'] = item
        c.turns[index]['feedback_history'].append(item)
        try:
            c.save()
        except Exception:
            c.turns[index] = old
            raise
    return f'第 {turn} 轮评价已保存。'


def build():
    with gr.Blocks(title='IT 助手体验测试') as demo:
        gr.Markdown('# IT 助手体验测试\n描述遇到的问题，并评价每轮回复。' + ('\n**模拟模式：未连接真实服务。**' if MOCK else ''))
        state = gr.State('')
        chat = gr.Chatbot(label='咨询对话', height=480)
        user = gr.Textbox(label='你的问题', placeholder='输入问题，按 Enter 发送')
        with gr.Row():
            send_button = gr.Button('发送', variant='primary')
            restart = gr.Button('新建会话')
        status = gr.Markdown('正在初始化会话…')
        with gr.Group():
            turn = gr.Dropdown(label='评价哪一轮', choices=[])
            rating = gr.Radio(['满意', '不满意'], label='回复评价')
            reason = gr.Dropdown(['没理解我的问题','重复或多余询问','推荐结果不对','回复内容有问题','其他'], label='问题类型（可选）')
            comment = gr.Textbox(label='补充意见（可选）')
            submit = gr.Button('保存评价')
        outputs = [state, chat, user, status, turn]
        demo.load(new_chat, inputs=state, outputs=outputs)
        # 所有状态写入串行执行，避免重启、发送及评价相互覆盖。
        opts = dict(concurrency_id='ab-actions', concurrency_limit=1)
        send_button.click(send, [user,state], outputs, show_progress='minimal', **opts)
        user.submit(send, [user,state], outputs, show_progress='minimal', **opts)
        restart.click(new_chat, state, outputs, **opts)
        submit.click(feedback, [state,turn,rating,reason,comment], status, **opts)
    return demo


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mock', action='store_true')
    parser.add_argument('--port', type=int, default=7867)
    args = parser.parse_args()
    MOCK = args.mock
    build().queue().launch(server_name='0.0.0.0', server_port=args.port, share=False)
