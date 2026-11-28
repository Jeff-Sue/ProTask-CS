"""无需华为服务的调度契约测试：python3 -m unittest -v。"""
import copy
import unittest
from main import create_modules, init_memory, run_dialogue, run_turn

class FakeClient:
    def __init__(self):
        self.calls = []
        self.query_count = 0

    def call_llm(self, service, prompt, data, validate=None):
        self.calls.append((service, copy.deepcopy(data)))
        if service == 'query':
            self.query_count += 1
            result = dict(query_mode='rewrite' if self.query_count == 1 else 'reuse',query_text='VPN连接失败',reason='test')
        elif service == 'tree':
            result = {'topic_structure_tree':{'dimension':'系统','known':{},'branches':[{'condition':'Windows','case_ids':['KT1']}]}}
        elif service == 'policy':
            result = dict(label='CaseRecommendation',information={'case_id':'KT1'},reason='test')
        elif 'current_query' in data:
            result = dict(trigger=not bool(data['evidence_state']['active_cases']),evidence_mode='reuse_existing_evidence' if data['evidence_state']['active_cases'] else 'retrieve_new_evidence',reason='test')
        else:
            assert data['evidence'][0]['case_id'] == 'KT1'
            result = {'response':'模型生成回复'}
        return validate(result) if validate else result

    def call_retriever(self, query, history):
        self.calls.append(('search',query))
        return [dict(case_id='KT1',title='VPN',keywords=[],content='处理步骤')]

class PipelineTests(unittest.TestCase):
    def test_replay_reuse_and_tree_feedback(self):
        client = FakeClient()
        result = run_dialogue('d1',{'text':[{'用户':'VPN不通'},{'客服':'真实客服回复'},{'用户':'Windows'},{'客服':'第二次真实回复'}]},create_modules(client))
        self.assertEqual(len(result['turns']),2)
        self.assertEqual(sum(name=='search' for name,_ in client.calls),1)
        self.assertEqual(sum(name=='tree' for name,_ in client.calls),1)
        query_inputs = [data for name,data in client.calls if name=='query']
        self.assertTrue(query_inputs[1]['topic_structure'])
        self.assertEqual(query_inputs[1]['dialogue_state']['compressed_history'][0]['assistant'],'真实客服回复')
        self.assertEqual(result['turns'][0]['response'],'模型生成回复')

    def test_state_is_not_mutated(self):
        state = init_memory()
        before = copy.deepcopy(state)
        run_turn('VPN',state,'用户: VPN',create_modules(FakeClient()))
        self.assertEqual(state,before)

    def test_module_failure_propagates(self):
        client = FakeClient()
        def fail(query, history):
            raise RuntimeError('retriever offline')
        client.call_retriever = fail
        with self.assertRaises(RuntimeError):
            run_turn('VPN',init_memory(),'用户: VPN',create_modules(client))

if __name__ == '__main__':
    unittest.main()
