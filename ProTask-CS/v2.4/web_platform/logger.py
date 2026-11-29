"""单写入线程按顺序保存快照；NAS 写入不阻塞聊天响应。"""
import copy
import atexit
import time
import json
import logging
import os
import queue
import threading
from pathlib import Path
from datetime import datetime

LOG_DIR = Path(os.environ.get('IT_DEMO_LOG_DIR', str(Path(__file__).parent / 'logs')))


def build_session_log(state):
    turns = []
    for item in state['trace']:
        item = dict(item)
        item['feedback'] = state['feedback'].get(item['turn'])
        turns.append(item)
    return dict(session_id=state['session_id'], created_at=state['created_at'],
        updated_at=datetime.now().astimezone().isoformat(timespec='seconds'), turns=turns)


class LogWriter:
    def __init__(self, directory=LOG_DIR):
        self.directory = Path(directory)
        self.queue = queue.Queue(maxsize=256)
        self.status = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True, name='demo-log-writer').start()
        atexit.register(self.flush)

    def submit(self, state):
        data = copy.deepcopy(build_session_log(state))
        key = data['session_id']
        with self.lock:
            revision = self.status.get(key, (0, ''))[0] + 1
            self.status[key] = (revision, 'pending')
            try:
                self.queue.put_nowait((revision, data))
            except queue.Full:
                self.status[key] = (revision, 'error')
                logging.error('日志队列已满，会话 %s 未保存', key)
                return False
        return True

    def get_status(self, key):
        with self.lock:
            return self.status.get(key, (0, ''))[1]

    def flush(self, timeout=3):
        deadline = time.monotonic() + timeout
        while self.queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.05)
        if self.queue.unfinished_tasks:
            logging.warning('仍有 %s 条记录等待保存，退出前未完成', self.queue.unfinished_tasks)

    def _run(self):
        while True:
            revision, data = self.queue.get()
            key = data['session_id']
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                path = self.directory / (key + '.json')
                temporary = path.with_suffix('.json.tmp')
                temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
                temporary.replace(path)
                with self.lock:
                    if self.status.get(key, (None,))[0] == revision:
                        self.status[key] = (revision, 'saved')
            except Exception:
                logging.exception('无法保存会话 %s', key)
                with self.lock:
                    if self.status.get(key, (None,))[0] == revision:
                        self.status[key] = (revision, 'error')
            finally:
                self.queue.task_done()
