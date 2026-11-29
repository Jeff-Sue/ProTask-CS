"""无需内部服务：python -m unittest web_platform.test_demo -v。"""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from web_platform.agent import Session, MemoryAgent
from web_platform.logger import LogWriter
from web_platform.ui import render_decision, render_tree
from main import create_modules
from test_pipeline import FakeClient

class SessionTests(unittest.TestCase):
    def complete(self, session, text='VPN 不通'):
        token, agent, history = session.begin(text)
        with patch('web_platform.agent.create_modules', return_value=create_modules(FakeClient())):
            reply = agent.reply(history)
        self.assertTrue(session.commit(token, agent, history, reply))
        return reply

    def test_reply_history_and_isolation(self):
        first, second = Session(), Session()
        reply = self.complete(first)
        self.assertEqual(first.agent.memory['dialog_state']['compressed_history'][0]['assistant'], reply)
        self.assertEqual(first.history[-1]['content'], reply)
        self.assertEqual(second.history, [])
        self.assertNotEqual(first.session_id, second.session_id)

    def test_duplicate_and_reset(self):
        session = Session()
        token, agent, history = session.begin('old')
        self.assertIsNone(session.begin('duplicate'))
        session.reset()
        current_token, _, _ = session.begin('new')
        self.assertFalse(session.commit(token, agent, history, 'old reply'))
        self.assertFalse(session.fail(token, 'old failure'))
        self.assertEqual(session.pending, current_token)
        self.assertEqual(session.history, [])

    def test_failure_and_retry(self):
        session = Session()
        self.complete(session)
        original = session.snapshot()
        token, _, _ = session.begin('retry me')
        self.assertTrue(session.fail(token, 'service offline'))
        self.assertEqual(session.snapshot(), original)
        self.assertIsNotNone(session.begin('retry me'))

    def test_parallel_sessions(self):
        sessions = [Session(), Session()]
        jobs = [threading.Thread(target=lambda s=s: s.begin('hello')) for s in sessions]
        for job in jobs: job.start()
        for job in jobs: job.join()
        self.assertTrue(all(s.pending for s in sessions))
        self.assertNotEqual(sessions[0].pending, sessions[1].pending)

    def test_tree_and_escaping(self):
        tree = {'dimension':'系统', 'branches':[{'condition':'<script>bad</script>', 'case_ids':['KT1'],
            'next':{'dimension':'版本', 'branches':[{'condition':'Windows 11','case_ids':['KT1']}]}}]}
        result = render_tree(tree)
        self.assertIn('Windows 11', result)
        self.assertIn('&lt;script&gt;', result)
        self.assertNotIn('<script>', result)

    def test_four_modules(self):
        session = Session()
        self.complete(session)
        result = render_decision(session.snapshot())
        for text in ['Pre-policy', 'Retriever', 'Knowledge Tree', 'Post-policy', 'KT1']:
            self.assertIn(text, result)

    def test_log_feedback_and_order(self):
        session = Session()
        self.complete(session)
        with tempfile.TemporaryDirectory() as directory:
            writer = LogWriter(directory)
            writer.submit(session.snapshot())
            session.feedback[1] = {'rating':'positive'}
            writer.submit(session.snapshot())
            writer.flush()
            data = json.loads((Path(directory)/(session.session_id+'.json')).read_text())
            self.assertEqual(data['turns'][0]['feedback']['rating'], 'positive')
            self.assertEqual(writer.get_status(session.session_id), 'saved')

    def test_log_failure(self):
        session = Session()
        self.complete(session)
        with tempfile.TemporaryDirectory() as directory:
            blocker = Path(directory)/'file'
            blocker.write_text('not a directory')
            writer = LogWriter(blocker)
            with self.assertLogs(level='ERROR'):
                writer.submit(session.snapshot())
                writer.flush()
            self.assertEqual(writer.get_status(session.session_id), 'error')

class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from web_platform.web_gradio import build_app
        cls.temp = tempfile.TemporaryDirectory()
        cls.writer = LogWriter(cls.temp.name)
        with patch('web_platform.web_gradio.LogWriter', return_value=cls.writer):
            cls.app = build_app(mock=True)
        cls.callbacks = {fn.fn.__name__: fn.fn for fn in cls.app.fns.values() if fn.fn}

    @classmethod
    def tearDownClass(cls):
        cls.writer.flush()
        cls.temp.cleanup()

    def test_thinking_then_response(self):
        event = self.callbacks['chat']('测试消息', 'normal')
        first = next(event)
        self.assertEqual(first[0][-1]['content'], '🤔 正在思考…')
        self.assertFalse(first[1]['interactive'])
        with patch('web_platform.agent.time.sleep'):
            final = next(event)
        self.assertIn('界面测试回复', final[0][-1]['content'])
        self.assertTrue(final[1]['interactive'])
        self.assertEqual(len(final), 13)
        event.close()

    def test_reset_during_generation(self):
        old = self.callbacks['chat']('old', 'reset')
        next(old)
        view = self.callbacks['reset']('reset')
        self.assertEqual(view[0], [])
        with patch('web_platform.agent.time.sleep'):
            self.assertEqual(list(old), [])
            final = list(self.callbacks['chat']('new', 'reset'))[-1]
        self.assertEqual(final[0][0]['content'], 'new')
        self.assertEqual(len(final[0]), 2)

    def test_error_restores_input(self):
        event = self.callbacks['chat']('keep this', 'error')
        next(event)
        with patch.object(MemoryAgent, 'reply', side_effect=RuntimeError('offline')), self.assertLogs(level='ERROR'):
            final = next(event)
        self.assertEqual(final[1]['value'], 'keep this')
        self.assertEqual(final[0], [])
        event.close()

    def test_feedback_stale_turn(self):
        with patch('web_platform.agent.time.sleep'):
            view = list(self.callbacks['chat']('test', 'feedback'))[-1]
        selected = view[5]['value']
        result = self.callbacks['positive']('feedback', selected)
        self.assertIn('满意', result[0])
        self.callbacks['reset']('feedback')
        result = self.callbacks['positive']('feedback', selected)
        self.assertIn('失效', result[0])

if __name__ == '__main__':
    unittest.main()
