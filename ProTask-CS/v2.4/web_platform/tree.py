"""将现有知识树转成展示节点；不推断 Query 路径或修改知识结构。"""
import html
import json


def case_ids(values):
    if isinstance(values, (str, int)):
        values = [values]
    if not isinstance(values, (list, tuple)):
        return []
    return list(dict.fromkeys(str(v).strip() for v in values if v is not None and str(v).strip()))


def build_tree_data(tree, cases=None, selected=None, context=''):
    available = {str(c.get('case_id')): c for c in cases or [] if isinstance(c, dict) and c.get('case_id') is not None}
    selected = set(case_ids(selected))
    nodes, warnings = [], []
    limit = 180

    def add(kind, label, ids=(), known=None):
        if len(nodes) >= limit:
            warning = '树较大，当前展示前 180 个节点；完整结构保留在评测日志中。'
            if warning not in warnings:
                warnings.append(warning)
            return None
        ids = case_ids(ids)
        node = dict(id=f'n{len(nodes)}', kind=kind, label=str(label or '未命名维度'),
            case_ids=ids, available=[cid for cid in ids if cid in available],
            selected=[cid for cid in ids if cid in selected], children=[])
        if known:
            node['known'] = known
        nodes.append(node)
        return node

    def group(ids):
        ids = case_ids(ids)
        label = ids[0] if len(ids) == 1 else f'{len(ids)} 个案例'
        node = add('cases', label, ids)
        if node:
            node['subtitle'] = str(available.get(ids[0], {}).get('title', '点击查看案例')) if len(ids) == 1 else '点击展开案例列表'
        return node

    def connect(parent, child, label='', relation='branch'):
        if child:
            parent['children'].append(dict(id=child['id'], label=str(label or '未命名条件'), relation=relation))

    def walk(data, depth=0):
        if not isinstance(data, dict) or depth > 16:
            if depth > 16:
                warnings.append('部分深层节点未展开；完整结构保留在评测日志中。')
            return None
        node = add('dimension', data.get('dimension') or data.get('topic'), known=data.get('known'))
        if node is None:
            return None
        branches = data.get('branches')
        if not isinstance(branches, list):
            warnings.append('该节点缺少有效 branches，未猜测它的子结构。')
            return node
        for branch in branches:
            if not isinstance(branch, dict):
                continue
            ids = case_ids(branch.get('case_ids'))
            condition = branch.get('condition', '')
            next_node = branch.get('next')
            if isinstance(next_node, dict) and next_node:
                child = walk(next_node, depth+1)
                if child:
                    # 该分支持有但没有继续下分的通用案例，单独关联到中间层。
                    children_ids = set()
                    for sub in next_node.get('branches', []) if isinstance(next_node.get('branches'), list) else []:
                        if isinstance(sub, dict):
                            children_ids.update(case_ids(sub.get('case_ids')))
                    remaining = [cid for cid in ids if cid not in children_ids]
                    if remaining:
                        connect(child, group(remaining), '本层保留案例', 'related')
                    child['branch_case_ids'] = ids
                connect(node, child, condition)
            else:
                connect(node, group(ids), condition)
        return node

    root = walk(tree) if isinstance(tree, dict) and tree else None
    details = {}
    for cid, case in available.items():
        content = str(case.get('content') or '')
        details[cid] = dict(case_id=cid, title=str(case.get('title') or cid), content=content[:24000],
            truncated=len(content) > 24000, selected=cid in selected)
    represented = {cid for node in nodes for cid in node['case_ids']}
    missing = represented - set(available)
    if missing:
        warnings.append(f'树中有 {len(missing)} 个案例未在当前 active_cases 中找到，以白色标示。')
    return dict(root=root['id'] if root else None, nodes=nodes, cases=details, context=str(context),
        warnings=list(dict.fromkeys(warnings)), case_count=len(represented), available_count=len(available))


def render_tree(tree, cases=None, selected=None, context=''):
    if not tree:
        return '<p class="muted">本轮没有知识树。</p>'
    data = build_tree_data(tree, cases, selected, context)
    encoded = html.escape(json.dumps(data, ensure_ascii=False, separators=(',', ':')), quote=True)
    # 无脚本时仍提供简洁的文字回退，条件全部转义。
    labels = []
    for node in data['nodes']:
        labels.append(html.escape(node['label']))
        labels.extend(html.escape(edge['label']) for edge in node['children'])
    fallback = ' · '.join(labels)
    return (f'<div class="tree-widget" data-tree="{encoded}">'
            '<div class="tree-toolbar"><span>知识空间预览</span>'
            '<button type="button" data-tree-open>⛶ 放大查看</button></div>'
            '<div class="tree-preview" role="img" aria-label="知识树预览"></div>'
            f'<p class="tree-fallback">{fallback}</p>'
            '<p class="tree-caption">白色圆点：维度 · 绿色卡片：当前持有案例 · 蓝框：本轮推荐案例</p>'
            '</div>')
