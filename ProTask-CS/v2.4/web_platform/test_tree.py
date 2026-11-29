"""知识树转换测试：不会连接 LLM。"""
import copy
import html
import json
import re
import unittest
from web_platform.tree import build_tree_data, render_tree
from web_platform.ui import render_decision

TREE = {'dimension':'设备类型', 'known':{}, 'branches':[
    {'condition':'Windows', 'case_ids':['A','B','G'], 'next':{'dimension':'VPN 类型','branches':[
        {'condition':'SSL','case_ids':['A']}, {'condition':'IPSec','case_ids':['B']}]}},
    {'condition':'Mac','case_ids':['C']},
    {'condition':'另一种场景','case_ids':['A','B']} ]}
CASES = [dict(case_id=cid,title='案例 '+cid,content='处理步骤 '+cid) for cid in ['A','B','C','G']]

class TreeTests(unittest.TestCase):
    def test_conditions_stay_on_edges_and_dimensions_are_nodes(self):
        data=build_tree_data(TREE,CASES,['A'])
        self.assertEqual([n['label'] for n in data['nodes'] if n['kind']=='dimension'], ['设备类型','VPN 类型'])
        labels=[e['label'] for n in data['nodes'] for e in n['children']]
        for label in ['Windows','Mac','SSL','IPSec']:self.assertIn(label,labels)
        self.assertNotIn('Linux',labels)

    def test_general_case_preserved_without_invented_condition(self):
        data=build_tree_data(TREE,CASES)
        vpn=next(n for n in data['nodes'] if n['label']=='VPN 类型')
        edge=next(e for e in vpn['children'] if e['relation']=='related')
        child=next(n for n in data['nodes'] if n['id']==edge['id'])
        self.assertEqual(child['case_ids'], ['G'])

    def test_repeated_case_and_selected_groups(self):
        data=build_tree_data(TREE,CASES,['A'])
        repeated=[n for n in data['nodes'] if 'A' in n['case_ids']]
        self.assertEqual(len(repeated),2)
        self.assertTrue(all(n['selected']==['A'] for n in repeated))
        self.assertEqual(data['case_count'],4)

    def test_missing_case_is_not_marked_available(self):
        data=build_tree_data(TREE,CASES[:1],['B'])
        node=next(n for n in data['nodes'] if n['case_ids']==['B'])
        self.assertEqual(node['available'],[])
        self.assertEqual(node['selected'],['B'])
        self.assertTrue(data['warnings'])

    def test_html_payload_roundtrip_and_no_script_injection(self):
        tree=copy.deepcopy(TREE)
        tree['dimension']='</div><script>alert("x")</script>'
        result=render_tree(tree,CASES,['A'])
        self.assertNotIn('<script>',result)
        payload=re.search(r'data-tree="([^"]+)"',result).group(1)
        data=json.loads(html.unescape(payload))
        self.assertEqual(data['nodes'][0]['label'],tree['dimension'])

    def test_limits_and_empty_cases(self):
        tree={'dimension':'large','branches':[{'condition':str(i),'case_ids':[str(i)]} for i in range(300)]}
        data=build_tree_data(tree)
        self.assertLessEqual(len(data['nodes']),180)
        self.assertTrue(data['warnings'])
        empty=build_tree_data({'dimension':'empty','branches':[]})
        self.assertEqual(len(empty['nodes']),1)
        self.assertEqual(empty['case_count'],0)

    def test_summary_replaces_raw_snapshot(self):
        state={'trace':[{'query_state':{'query_text':'VPN'},'trigger_state':{'evidence_mode':'retrieve_new_evidence'},
            'evidence_state':{'active_cases':CASES,'topic_structure':TREE},'policy_state':{'label':'CaseRecommendation','information':{'case_id':'A'}},'latency':{}}]}
        output=render_decision(state)
        self.assertIn('本轮执行过程',output)
        self.assertIn('推荐案例',output)
        self.assertNotIn('原始执行快照',output)
        self.assertNotIn('raw-state',output)

if __name__=='__main__':unittest.main()
