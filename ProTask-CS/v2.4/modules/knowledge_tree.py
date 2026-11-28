"""基于案例构建知识树；仅在案例重新检索后调用。"""
import json
from services.client import Client
TREE_PROMPT = '你是企业内部 IT 客服知识系统的 Topic Structure Builder。根据输入构建完整、可用于案例推荐和信息澄清的层级判别树。\n规则：\n1. Query 和 dialogue_history 是用户状态的事实来源；cases 是案例适用条件与差异的知识来源。不得假定用户没有提供的条件。\n2. 根节点包含 dimension、known、branches；known 仅记录 Query 或对话已经确认的条件。每个分支包含 condition、case_ids，可选 note、next；next 包含 dimension、branches。\n3. 每个 dimension 只对应一个明确的判别属性，同级条件必须可比较；仅在有真实判别价值时继续通过 next 细化。\n4. 根层分支的 case_ids 并集必须覆盖所有输入案例，不得创造案例；同一个案例有适用依据时可出现在不同分支。\n5. 子分支的 case_ids 必须属于其父分支；父分支可保留无需进一步细分的通用案例。\n6. 在信息充分时组织支持案例推荐的合理适用路径；信息不足时组织尚需确认的关键判别维度。不得强造或排除条件。\n7. 仅输出合法 JSON 对象，字段为 dialog_id、turn_id、topic_structure_tree。不要 Markdown、解释或额外内容。'
INSTRUCTION = '根据以下输入生成完整的 Topic Structure Tree，只输出 JSON。'

class KnowledgeTree:
    def __init__(self, client=None, prompt=TREE_PROMPT):
        self.client = client or Client()
        self.prompt = prompt

    def build(self, query, history, cases, dialog_id='', turn_id=0):
        data = dict(dialog_id=dialog_id, turn_id=turn_id, query=query, dialogue_history=history, cases=cases)
        def validate(result):
            tree = result.get('topic_structure_tree')
            if not isinstance(tree, dict) or not tree:
                raise ValueError('缺少有效 topic_structure_tree')
            return tree
        return self.client.call_llm('tree', self.prompt,
            INSTRUCTION + '\n' + json.dumps(data, ensure_ascii=False, separators=(',',':')), validate)
