import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from rag_agent.core import Agent, Index, Chunk, Ollama, cosine, load_corpus
from rag_agent.server import handler_for

class FakeModel:
    def __init__(self, decisions=()):
        self.decisions = iter(decisions)
    def decide(self, system, payload):
        return next(self.decisions)
    def embed(self, inputs):
        return [[float("refund" in x.lower()), float("delivery" in x.lower()), 0.01] for x in inputs]

def decision(action, query="", answer="", citations=()):
    return dict(action=action, query=query, answer=answer, citations=list(citations))

class Tests(unittest.TestCase):
    def setUp(self):
        self.index = Index(load_corpus(Path("examples")))
    def test_returns(self):
        self.assertIn("returns", self.index.search("refund payment")[0].source)
    def test_delivery(self):
        self.assertIn("delivery", self.index.search("express shipping")[0].source)
    def test_security(self):
        self.assertIn("security", self.index.search("password reset")[0].source)
    def test_empty_retrieval(self):
        self.assertEqual(self.index.search("astronaut"), [])
    def test_hybrid(self):
        idx=Index([Chunk("D1","a","refund"), Chunk("D2","b","delivery")], FakeModel())
        self.assertEqual(idx.search("refund")[0].id,"D1")
    def test_cosine(self):
        self.assertAlmostEqual(cosine([1,1],[1,1]),1)
    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError): cosine([1],[1,2])
    def test_cited_answer(self):
        chunk=self.index.search("refund payment")[0]
        result=Agent(self.index,FakeModel([decision("answer",answer="5 business days",citations=[chunk.id])])).ask("refund payment")
        self.assertEqual(result["status"],"answered")
        self.assertEqual(result["sources"][0]["id"],chunk.id)
    def test_missing_citation(self):
        result=Agent(self.index,FakeModel([decision("answer",answer="unsupported")])).ask("refund payment")
        self.assertEqual(result["status"],"insufficient_evidence")
    def test_invented_citation(self):
        result=Agent(self.index,FakeModel([decision("answer",answer="unsupported",citations=["D999"] )])).ask("refund payment")
        self.assertEqual(result["status"],"insufficient_evidence")
    def test_inline_citation(self):
        chunk=self.index.search("refund payment")[0]
        result=Agent(self.index,FakeModel([decision("answer",answer="5 days [D999]",citations=[chunk.id])])).ask("refund payment")
        self.assertEqual(result["status"],"insufficient_evidence")
    def test_refinement(self):
        chunk=self.index.search("password reset")[0]
        result=Agent(self.index,FakeModel([decision("search",query="password reset"),decision("answer",answer="20 minutes",citations=[chunk.id])])).ask("account access")
        self.assertEqual(result["status"],"answered")
        self.assertEqual(len(result["trace"]),2)
    def test_budget(self):
        result=Agent(self.index,FakeModel([decision("search", query="refund"),decision("search",query="delivery")]),max_searches=1).ask("unknown")
        self.assertEqual(result["status"],"insufficient_evidence")
        self.assertEqual(len(result["trace"]),2)
    def test_invalid_action(self):
        result=Agent(self.index,FakeModel([decision("execute_shell",query="cat secrets")])).ask("refund")
        self.assertEqual(result["status"],"insufficient_evidence")
    def test_repeated_query(self):
        result=Agent(self.index,FakeModel([decision("search",query="refund")])).ask("refund")
        self.assertEqual(result["reason"],"invalid_or_repeated_search")
    def test_no_cloud(self):
        with self.assertRaises(ValueError): Ollama(base="https://example.com")
        with self.assertRaises(ValueError): Ollama(model="x:cloud")
    def test_symlink(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            (p/"good.md").write_text("test")
            (p/"bad.md").symlink_to("/etc/passwd")
            self.assertEqual(len(load_corpus(p)),1)
    def test_validation(self):
        with self.assertRaises(ValueError): Agent(self.index,FakeModel()).ask("")
    def test_http(self):
        chunk=self.index.search("refund")[0]
        agent=Agent(self.index,FakeModel([decision("answer",answer="5 business days",citations=[chunk.id])]))
        with ThreadingHTTPServer(("127.0.0.1",0),handler_for(agent)) as server:
            t=threading.Thread(target=server.serve_forever,daemon=True); t.start()
            base=f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(base+"/") as r: self.assertIn(b"Ask your documents",r.read())
                req=Request(base+"/ask",data=json.dumps({"question":"refund"}).encode(),headers={"Content-Type":"application/json"})
                with urlopen(req) as r: self.assertEqual(json.load(r)["status"],"answered")
                req=Request(base+"/ask",data=b'{"question":"refund"}',headers={"Content-Type":"application/json","Origin":"https://example.com"})
                with self.assertRaises(HTTPError) as e: urlopen(req)
                self.assertEqual(e.exception.code,403)
            finally:
                server.shutdown();t.join()
if __name__=="__main__":
    unittest.main()
