"""检索案例；HTTP 请求交给 services.client。"""
from services.client import Client

class Retriever:
    def __init__(self, client=None):
        self.client = client or Client()

    def search(self, query, history=''):
        if not query.strip():
            raise ValueError('检索 query 不能为空')
        cases = self.client.call_retriever(query, history)
        if not isinstance(cases, list):
            raise ValueError('Retriever cases 必须是列表')
        result = []
        for case in cases:
            if not isinstance(case, dict) or not all(k in case for k in ('case_id','title','keywords','content')):
                raise ValueError('Retriever 案例字段不完整')
            result.append({k:case[k] for k in ('case_id','title','keywords','content')})
        return result
