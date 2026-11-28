"""从空会话开始动态测试：python3 chat.py。输入 /exit 退出。"""
from main import create_modules, init_memory, run_turn
from services.config import HISTORY_TURNS


def main():
    state = init_memory()
    modules = create_modules()
    history = ''
    turn = 0
    print('动态对话测试：输入消息后回车，输入 /exit 退出。')
    try:
        while True:
            user = input('\n用户: ').strip()
            if user == '/exit':
                break
            if not user:
                continue

            current_history = history + f'用户: {user}\n'
            print('正在生成回复……', flush=True)
            try:
                result, next_state = run_turn(
                    user, state, current_history, modules,
                    dialog_id='chat', turn_id=turn,
                )
            except Exception as exc:
                print(f'本轮失败: {exc}\n状态未更新，可重新输入。', flush=True)
                continue

            reply = result['response']
            next_state['dialog_state']['compressed_history'].append(
                {'user': user, 'assistant': reply}
            )
            next_state['dialog_state']['compressed_history'] = (
                next_state['dialog_state']['compressed_history'][-HISTORY_TURNS:]
            )
            state = next_state
            history = current_history + f'客服: {reply}\n'
            turn += 1
            print(f'客服: {reply}', flush=True)
    except (EOFError, KeyboardInterrupt):
        pass
    print('\n对话已结束。')


if __name__ == '__main__':
    main()
