"""只负责展示四模块快照；不执行模型和检索。"""
import html
from web_platform.tree import render_tree, case_ids


def esc(value):
    return html.escape(str(value))


def render_decision(state, turn=None):
    traces = state['trace']
    if not traces:
        return '<div class="dev-empty">完成一轮对话后，在这里查看四模块的决策、案例与耗时。</div>'
    turn = int(turn or len(traces))
    if not 1 <= turn <= len(traces):
        return '<p>请选择有效轮次。</p>'
    item = traces[turn-1]
    query, trigger = item['query_state'], item['trigger_state']
    evidence, policy = item['evidence_state'], item['policy_state']
    cases, tree = evidence.get('active_cases', []), evidence.get('topic_structure', {})
    latency = item.get('latency', {})
    info = policy.get('information') or {}
    chosen = case_ids(info.get('case_id')) if isinstance(info, dict) else []
    actions = {'CaseRecommendation':'推荐案例', 'ExplainedResponse':'解释解答', 'AskMissingSlot':'补充信息',
               'AskClarification':'澄清问题', 'ProcessAcknowledgement':'确认与回应', 'Handoff':'转交处理'}
    action = actions.get(policy.get('label'), policy.get('label', '暂无动作'))
    retrieved = trigger.get('evidence_mode') == 'retrieve_new_evidence'
    mode = trigger.get('evidence_mode')
    route = {'retrieve_new_evidence':'重新检索', 'reuse_existing_evidence':'复用已有案例', 'no_evidence_needed':'跳过检索'}.get(mode, mode)
    def seconds(*names):
        found = [latency[k] for k in names if k in latency]
        return f'{sum(found)/1000:.2f}s' if found else '未执行'
    def section(number, title, duration, body):
        return f'<section class="module-card"><header><span class="module-num">{number}</span><b>{title}</b><small>{duration}</small></header>{body}</section>'
    case_html = ''.join('<details><summary>' + esc(c.get('case_id','')) + ' · ' + esc(c.get('title','')) + '</summary><pre>' + esc(str(c.get('content',''))[:6000]) + ('\n…内容较长，更多请查看日志。' if len(str(c.get('content',''))) > 6000 else '') + '</pre></details>' for c in cases[:20])
    result = f'<div class="decision-meta">第 {turn} 轮 · 总耗时 {seconds("total_ms")}</div>'
    steps = [query.get('query_text') or '本轮无新检索问题', f'{route} · 持有 {len(cases)} 个案例',
        '生成知识树' if retrieved else ('复用知识树' if tree else '暂无知识树'), action + (' · ' + '、'.join(chosen) if chosen else '')]
    result += '<div class="execution-summary"><b>本轮执行过程</b><ol>' + ''.join('<li>' + esc(step) + '</li>' for step in steps) + '</ol></div>'
    result += section('01', 'Pre-policy', seconds('query_ms','trigger_ms'),
        f'<div class="tags"><span>{esc(query.get("query_mode",""))}</span><span>{esc(route)}</span></div><p>{esc(query.get("query_text") or "本轮无新检索问题")}</p><details><summary>决策原因</summary><p>Query：{esc(query.get("reason",""))}</p><p>Trigger：{esc(trigger.get("reason",""))}</p></details>')
    result += section('02', 'Retriever', seconds('rag_ms'), f'<p>{esc(route)} · 当前持有 {len(cases)} 个案例</p>' + (case_html or '<p class="muted">暂无案例</p>'))
    result += section('03', 'Knowledge Tree', seconds('topic_ms'),
        '<p>' + ('本轮重新生成' if retrieved else '保留已有知识空间；本轮没有重建') + '</p>' + render_tree(tree, cases, chosen, f'第 {turn} 轮 · ' + ('新生成' if retrieved else '复用已有树')))
    readable = []
    if chosen:
        titles = {str(c.get('case_id')): c.get('title','') for c in cases}
        readable.append('<p><b>选中案例</b><br>' + '<br>'.join(esc(cid) + ' · ' + esc(titles.get(cid, '当前证据中未找到')) for cid in chosen) + '</p>')
    if isinstance(info, dict):
        for key, title in [('dimension','待确认信息'), ('candidate_values','候选情况'), ('target','处理渠道')]:
            if info.get(key):
                text = '、'.join(map(str, info[key])) if isinstance(info[key], list) else str(info[key])
                readable.append(f'<p><b>{title}</b><br>{esc(text)}</p>')
    result += section('04', 'Post-policy', seconds('policy_ms','response_ms'),
        f'<div class="tags"><span>{esc(action)}</span></div>' + ''.join(readable) + f'<p class="muted">{esc(policy.get("reason",""))}</p>')
    return result



def render_trace(state):
    if not state['trace']:
        return '<p class="muted">暂无执行轨迹。</p>'
    rows = []
    for item in reversed(state['trace'][-20:]):
        feedback = state['feedback'].get(item['turn'], {})
        label = {'positive':'满意', 'negative':'不满意'}.get(feedback.get('rating'), '未评价')
        rows.append(f'<tr><td>{item["turn"]}</td><td>{esc(item["user"][:70])}</td><td>{esc(item["policy_state"].get("label",""))}</td><td>{label}</td></tr>')
    return '<p class="muted">最近 20 轮；选择“评价 / 查看轮次”可查看对应决策。</p><div class="trace-table"><table><thead><tr><th>轮次</th><th>用户输入</th><th>动作</th><th>反馈</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>'
