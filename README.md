# Secure RAG Agent

A local-first engineering portfolio demo for document-grounded question answering. The agent uses **hybrid retrieval (BM25 + dense vectors)**, a bounded, model-directed search loop, structured outputs and source validation. The included corpus contains fictional e-commerce policies, not customer data.

## Architecture

```mermaid
flowchart LR
  A[CLI or local web UI] --> B[Agent]
  B --> C[Hybrid retrieval]
  D[Local Markdown/TXT] --> E[Chunking]
  E --> C
  C --> F[Evidence with IDs]
  F --> G[Ollama LLM]
  G -->|Refine query, max 2| C
  G -->|Answer| H[Citation validation]
  G -->|Abstain| I[Insufficient evidence]
  H --> J[Answer + sources + trace]
```

## Getting started

Python 3.10+ and [Ollama](https://ollama.com/) are required for LLM inference. No Python dependencies or paid API keys. Run Ollama locally and download models (downloads require internet):

```bash
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
python -m rag_agent ask "How long do password reset links last?"
python -m rag_agent serve
```

Open http://127.0.0.1:8080. The small default model is chosen for memory-conscious experimentation; choose a larger local model with `--model` if hardware permits. Model output quality depends on the model; no live inference benchmark is claimed.

Without Ollama, deterministic lexical search runs immediately:

```bash
python -m rag_agent --lexical search "refund payment"
python -m unittest discover -s tests -v
```

For custom documents: save UTF-8 Markdown or TXT files in a local, preferably ignored directory, e.g. `data/`, then run `python -m rag_agent --docs data serve`. Indexing occurs on startup, in memory. **Do not commit confidential documents.** The `--lexical` mode disables dense embeddings but still needs an LLM for answers.

## Agent design

* Load bounded documents, with stable citation identifiers within an index.
* Rank passages using BM25 and cosine similarity, merge via reciprocal-rank fusion.
* Provide the model with bounded evidence and a JSON action schema.
* Allow at most two additional document searches. No network tools, shell execution, or file mutation is exposed to the model.
* Reject invalid or missing citations and unfamiliar actions; return source text and a retrieval trace.
* Serve a localhost UI and JSON endpoint (`POST /ask`, body `{"question":"..."}`).

## Examples

| Question | Evidence expected |
|---|---|
| When do password reset links expire? | Account security policy: 20 minutes |
| How soon is an approved refund issued? | Returns policy: 5 business days |
| Does express shipping qualify for free shipping? | Delivery policy: express charged separately |
| What is the headquarters phone number? | No evidence; abstain |

## Verification and limitations

The regression tests exercise lexical and hybrid ranking with deterministic fake embeddings, chunk loading, bounded agent actions, citation validation, failure cases and the loopback HTTP UI/API. Mock-model tests validate orchestration, **not real LLM factual accuracy or robustness**. Run a separate live-model evaluation before any production use. A valid citation ID does not prove that a statement is entailed by that source; source text remains visible for human review. Prompt injection instructions and restricted actions reduce risk but are not a guarantee. The service is a local educational demo, not a hardened multi-tenant deployment. Add authentication, authorization, rate limiting, persistent vector storage and an evidence-entailment evaluation for production. No real credentials, client documents, provider keys or model weights are included.

Ollama API references: [embeddings](https://docs.ollama.com/api/embed), [structured responses](https://docs.ollama.com/capabilities/structured-outputs).

## GitHub

GitHub stores this application source and can run its automated tests. The LLM runtime runs locally, not on GitHub Pages. A hosted live demo would require a separate inference host.

