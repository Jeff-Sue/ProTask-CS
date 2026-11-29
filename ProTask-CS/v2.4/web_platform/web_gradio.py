"""内网交互 Demo：python web_platform/web_gradio.py（Gradio 6）。"""
import argparse
import logging
import os
import sys
import threading
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
from web_platform.agent import Session, now
from web_platform.logger import LogWriter
from web_platform.styles import CSS
from web_platform.ui import render_decision, render_trace

REASONS = ['没理解我的问题', '重复或多余询问', '推荐结果不对', '回复内容有问题', '其他']


def build_app(mock=False):
    sessions = {}
    sessions_lock = threading.Lock()
    writer = LogWriter()

    def session(key):
        with sessions_lock:
            if key not in sessions:
                sessions[key] = Session(mock)
            return sessions[key]

    def release(key):
        with sessions_lock:
            old = sessions.pop(key, None)
        if old:
            old.reset()  # 令仍在运行的请求失效。

    def choice(data, number):
        return f'{data["session_id"]}:{number}'

    def selected(data, selected_turn):
        try:
            sid, number = selected_turn.rsplit(':', 1)
            number = int(number)
            if sid == data['session_id'] and 1 <= number <= len(data['trace']):
                return number
        except (AttributeError, TypeError, ValueError):
            pass
        return None

    def completed_view(key, status='就绪', input_text=''):
        data = session(key).snapshot()
        count = len(data['trace'])
        choices = [(f'第 {i} 轮', choice(data, i)) for i in range(1, count+1)]
        return (data['history'], gr.update(value=input_text, interactive=True), gr.update(interactive=True),
            status, gr.update(visible=bool(count)), gr.update(choices=choices, value=choices[-1][1] if choices else None),
            '', gr.update(visible=False), None, '', render_decision(data), render_trace(data), gr.update(visible=not count))

    def chat(user, key):
        user = (user or '').strip()
        if not user:
            return
        current = session(key)
        begun = current.begin(user)
        if begun is None:
            return  # 同一会话不再启动第二个请求，也不覆盖已有加载状态。
        token, agent, history = begun
        try:
            yield (history + [{'role':'assistant', 'content':'🤔 正在思考…'}],
                gr.update(value='', interactive=False), gr.update(interactive=False), '正在生成回复',
                gr.update(visible=False), gr.skip(), '', gr.update(visible=False), None, '',
                gr.skip(), gr.skip(), gr.update(visible=False))
            reply = agent.reply(history)
            with current.lock:
                if not current.commit(token, agent, history, reply):
                    return
                writer.submit(current.snapshot())
            yield completed_view(key, '回复已完成 · 可继续追问')
        except Exception as exc:
            logging.exception('会话 %s 执行失败', current.session_id)
            if current.fail(token, exc):
                yield completed_view(key, '⚠️ 本轮未完成，输入已保留。请点击发送重试；详细错误见服务器终端。', user)
        finally:
            # 浏览器取消生成器时，也释放该会话的占用标记。
            current.fail(token, '请求已取消')

    def reset(key):
        session(key).reset()
        return completed_view(key, '已开始新会话')

    def inspect_turn(key, selected_turn):
        data = session(key).snapshot()
        number = selected(data, selected_turn)
        if not number:
            return gr.skip(), '', gr.update(visible=False), None, ''
        feedback = data['feedback'].get(number)
        message = ('已记录：' + ('满意' if feedback['rating']=='positive' else '不满意')) if feedback else ''
        return render_decision(data, number), message, gr.update(visible=False), None, ''

    def positive(key, selected_turn):
        return feedback(key, selected_turn, 'positive', '', '')

    def negative(key, selected_turn, reason, comment):
        if reason not in REASONS:
            return '请选择不满意原因。', gr.update(visible=True), gr.skip()
        return feedback(key, selected_turn, 'negative', reason, comment)

    def feedback(key, selected_turn, rating, reason, comment):
        current = session(key)
        with current.lock:
            data = current.snapshot()
            number = selected(data, selected_turn)
            if not number:
                return '该轮次已失效，请选择当前会话中的回复。', gr.update(visible=False), gr.skip()
            current.feedback[number] = dict(rating=rating, reason_text=reason or None,
                reason=({'没理解我的问题':'misunderstanding','重复或多余询问':'repeated_or_unnecessary_question',
                    '推荐结果不对':'wrong_result','回复内容有问题':'response_problem','其他':'other'}.get(reason)),
                comment=(comment or '').strip(), created_at=now())
            data = current.snapshot()
        queued = writer.submit(data)
        text = f'第 {number} 轮：已记录' + ('满意，谢谢反馈。' if rating=='positive' else '不满意，谢谢反馈。')
        if not queued:
            text += ' ⚠️ 保存队列已满，请稍后重新提交。'
        return text, gr.update(visible=False), render_trace(data)

    def save_status(key):
        current = session(key)
        state = writer.get_status(current.session_id)
        return {'saved':'反馈与轨迹已保存', 'pending':'记录正在后台保存…',
                'error':'⚠️ 记录保存失败，请联系测试负责人并重新提交反馈。'}.get(state, '')

    with gr.Blocks(title='IT 智能助手 · 测试平台', analytics_enabled=False) as demo:
        key = gr.State(lambda: uuid.uuid4().hex, time_to_live=3600, delete_callback=release)
        with gr.Row(elem_id='app-header'):
            gr.HTML('<div class="brand"><div class="brand-mark">IT</div><div><h1>IT 智能助手</h1><p>内部测试 · 提问、追问，并留下你的反馈</p></div></div>')
            new_chat = gr.Button('＋ 新建会话', elem_id='new-chat', scale=0)
        if mock:
            gr.Markdown('**界面演示模式** · 当前使用模拟回复，不连接内部模型。', elem_id='mock-banner')
        with gr.Row(elem_id='workspace'):
            with gr.Column(scale=7, elem_id='chat-column'):
                conversation = gr.Chatbot(value=[], label='对话', show_label=False, elem_id='conversation',
                    height=470, placeholder='<div style="text-align:center;padding:40px 12px"><h2>有什么 IT 问题？</h2><p>描述现象、报错或已经尝试的操作，我们一起找解决办法。</p></div>',
                    sanitize_html=True, render_markdown=True, layout='bubble', buttons=['copy'])
                with gr.Row(elem_id='example-row') as examples:
                    example_buttons = [gr.Button(text, size='sm') for text in ['VPN 无法连接', '邮箱登录失败', '软件安装遇到问题']]
                status = gr.Markdown('就绪', elem_id='status')
                with gr.Row(elem_id='composer'):
                    user_input = gr.Textbox(placeholder='描述你的 IT 问题…', show_label=False, lines=1, max_lines=4, scale=10, elem_id='input-box')
                    send = gr.Button('发送 ↑', variant='primary', scale=0, elem_id='send-button')
                with gr.Row(visible=False, elem_id='feedback-row') as feedback_row:
                    turn = gr.Dropdown(choices=[], label='评价 / 查看轮次', scale=2, min_width=120)
                    good = gr.Button('👍 满意', size='sm', scale=0)
                    bad = gr.Button('👎 不满意', size='sm', scale=0)
                feedback_result = gr.Markdown('', elem_id='feedback-result')
                with gr.Column(visible=False) as negative_panel:
                    reason = gr.Radio(REASONS, label='哪里需要改进？')
                    comment = gr.Textbox(label='补充说明（可选）', lines=2, max_length=2000)
                    submit_feedback = gr.Button('提交反馈', size='sm')
                saved = gr.Markdown('', elem_classes=['muted'])
            with gr.Column(scale=3, elem_id='dev-column'):
                # 原生展开在浏览器完成；不发送后端事件、不进入模型队列。
                with gr.Accordion('开发者面板 · 四模块与执行轨迹', open=False, elem_id='dev-panel'):
                    with gr.Column(elem_id='dev-content'):
                        gr.Markdown('与左侧共用同一个 Agent。选择轮次可查看当轮决策。')
                        decision = gr.HTML('<div class="dev-empty">完成一轮对话后查看内部决策。</div>')
                        with gr.Accordion('运行轨迹', open=False):
                            trace = gr.HTML('<p class="muted">暂无执行轨迹。</p>')
        outputs = [conversation, user_input, send, status, feedback_row, turn, feedback_result,
                   negative_panel, reason, comment, decision, trace, examples]
        chat_event = gr.on(triggers=[send.click, user_input.submit], fn=chat, inputs=[user_input,key], outputs=outputs,
            show_progress='hidden', concurrency_limit=8, trigger_mode='once', api_name=False)
        new_chat.click(reset, inputs=[key], outputs=outputs, queue=False, show_progress='hidden',
            cancels=[chat_event], api_name=False)
        for button in example_buttons:
            button.click(lambda text: text, inputs=[button], outputs=user_input, queue=False, show_progress='hidden', api_name=False)
        turn.input(inspect_turn, inputs=[key,turn], outputs=[decision,feedback_result,negative_panel,reason,comment], queue=False, show_progress='hidden', api_name=False)
        good.click(positive, inputs=[key,turn], outputs=[feedback_result,negative_panel,trace], queue=False, show_progress='hidden', api_name=False)
        bad.click(lambda: gr.update(visible=True), outputs=negative_panel, queue=False, show_progress='hidden', api_name=False)
        submit_feedback.click(negative, inputs=[key,turn,reason,comment], outputs=[feedback_result,negative_panel,trace], queue=False, show_progress='hidden', api_name=False)
        gr.Timer(3).tick(save_status, inputs=[key], outputs=saved, queue=False, show_progress='hidden', api_name=False)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mock', action='store_true', help='使用明确标识的模拟回复测试界面')
    parser.add_argument('--host', default=os.environ.get('IT_DEMO_HOST','0.0.0.0'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('IT_DEMO_PORT','7866')))
    args = parser.parse_args()
    if int(gr.__version__.split('.')[0]) != 6:
        raise SystemExit('此版本需要 Gradio 6，请安装 web_platform/requirements.txt。')
    demo = build_app(mock=args.mock)
    tree_script = '() => {\n' + Path(__file__).with_name('tree_view.js').read_text(encoding='utf-8') + '\n}'
    demo.queue(max_size=32).launch(server_name=args.host, server_port=args.port, share=False,
        show_error=False, css=CSS, js=tree_script, theme=gr.themes.Soft(primary_hue='blue', neutral_hue='slate',
            font=['Arial', 'Microsoft YaHei', 'sans-serif'], font_mono=['Consolas', 'monospace']))


if __name__ == '__main__':
    main()
