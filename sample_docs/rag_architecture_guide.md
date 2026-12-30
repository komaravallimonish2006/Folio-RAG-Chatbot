# RAG Architecture Guide

## What Is Retrieval-Augmented Generation (RAG)?
Retrieval-Augmented Generation (RAG) improves large language model (LLM) answers by fetching relevant passages from an external knowledge base before generating a response. Instead of memorizing facts inside model weights, the system injects grounded context directly into the prompt.

## The Two Pipelines

### 1. Ingestion Pipeline
1. **Load Documents**: Parse PDFs, Markdown, HTML, CSV, or plain text into clean text along with metadata such as filename, page number, and section title.
2. **Chunk Text**: Divide long documents into overlapping windows of roughly 300 to 800 tokens (about 500 to 1,200 characters). Overlap of 10 to 15 percent keeps sentences and ideas intact across boundaries.
3. **Generate Embeddings**: Encode each chunk into a dense vector representing semantic meaning. Common options include `gemini-embedding-001` or local models such as `bge-m3`.
4. **Store & Index**: Save chunks, vectors, and metadata in a searchable store (such as Chroma, Qdrant, LanceDB, or PostgreSQL with `pgvector`).

### 2. Query Pipeline
1. **Embed the Query**: Convert the user's question into the same vector space (and tokenize it for keyword matching).
2. **Hybrid Retrieval**: Combine semantic vector similarity with lexical BM25 keyword search so exact IDs, acronyms, and conceptual queries both rank highly.
3. **Rerank (Optional)**: Take the top 15 to 25 candidates and apply a cross-encoder reranker to keep the best 3 to 6 chunks.
4. **Grounded Generation**: Pass the retrieved chunks inside the prompt with explicit rules to cite sources and admit when the answer is missing from the context.

## Best Practices for High Accuracy
- Clean tables, headers, and OCR artifacts before chunking.
- Split on natural boundaries like headings and paragraphs rather than arbitrary character offsets.
- Include metadata filters (tenant, date, department, document toggle) to enforce access control and reduce noise.
- Evaluate retrieval and answer faithfulness separately using a small golden set of 20 to 50 real questions.
- Always surface clickable citations so users can verify every claim against the source passage.
