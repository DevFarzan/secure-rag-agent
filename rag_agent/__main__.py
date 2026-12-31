import argparse
import json
import sys
from pathlib import Path
from .core import Agent, Index, Ollama, load_corpus

def main():
    p = argparse.ArgumentParser(description="Local-first RAG knowledge agent")
    p.add_argument("--docs", type=Path, default=Path("examples"))
    p.add_argument("--model", default="qwen2.5:1.5b")
    p.add_argument("--embedding", default="nomic-embed-text")
    p.add_argument("--base", default="http://127.0.0.1:11434")
    p.add_argument("--lexical", action="store_true", help="No embedding model; still uses LLM for ask")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("search").add_argument("question")
    sub.add_parser("ask").add_argument("question")
    sub.add_parser("serve").add_argument("--port", type=int, default=8080)
    a = p.parse_args()
    try:
        model = Ollama(a.model, a.embedding, a.base)
        index = Index(load_corpus(a.docs), None if a.lexical else model)
        if a.command == "search":
            print(json.dumps([vars(c) for c in index.search(a.question)], indent=2))
        elif a.command == "ask":
            print(json.dumps(Agent(index, model).ask(a.question), indent=2))
        else:
            from .server import serve
            serve(Agent(index, model), a.port)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
