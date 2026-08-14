#  Copyright © 2024 Dell Inc. or its subsidiaries. All Rights Reserved.

#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#       http://www.apache.org/licenses/LICENSE-2.0
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import asyncio
import hashlib
import json
import os
import sys
import urllib.parse

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

sys.stdin.reconfigure(encoding='utf-8')
sys.stdout.reconfigure(encoding='utf-8')

load_dotenv()

embeddings_model = "nomic-embed-text"
hf_embeddings_model = "nomic-ai/nomic-embed-text-v1.5"

chain = None
vectorstore = None
llm = None
vectorstore_source = None
vectorstore_directory = None

MAX_DOCUMENT_LENGTH = 1000 * 5 # ~Up to 1,000 words per document limit

# Retrieval transparency configuration (see .env.example)
RAG_TOP_K = int(os.environ.get('RAG_TOP_K') or 3)
# Chunks scoring at or below this relevance score are not passed to the model
RAG_MIN_SCORE = float(os.environ.get('RAG_MIN_SCORE') or 0.05)
# When the best retrieved chunk scores below this, the answer is flagged as weakly grounded
RAG_LOW_CONFIDENCE_THRESHOLD = float(os.environ.get('RAG_LOW_CONFIDENCE_THRESHOLD') or 0.35)

PROTOCOL_VERSION = 2

# Rough character-per-token ratio used to report the retrieval token budget
CHARS_PER_TOKEN = 4

def estimate_tokens(text):
    return max(1, len(text) // CHARS_PER_TOKEN) if text else 0

def send_message(message):
    state = { 'status': 'ready'}
    # merge message dict to state dict
    state.update(message)
    # One url-encoded JSON document per line: quote() escapes newlines so payloads
    # (including retrieved chunk text) can never break message framing
    print(urllib.parse.quote(json.dumps(state)), flush=True)

def get_chroma_path(source):
    if source is None:
        return f"./vectorstores/chroma_langchain_db"
    return f"./vectorstores/chroma_langchain_db-{source.encode('ascii', 'ignore').decode('ascii').replace(' ', '_').replace('(', '').replace(')', '')}"

def load_vectorstore(source=None):
    # Load example document
    global chain, vectorstore, llm, vectorstore_source, vectorstore_directory

    vectorstore_source = source if source is not None else "Default"

    if source is None:
        send_message({'status': 'error', 'message': f"No source provided"})
    chroma_path = get_chroma_path(source)
    vectorstore_directory = chroma_path

    if os.path.exists(chroma_path):
        send_message({'status': f"Loading vectorstore for {source}"})
        vectorstore = Chroma(
            embedding_function=HuggingFaceEmbeddings(
                model_name=hf_embeddings_model,
                model_kwargs={ 'trust_remote_code': True }
            ),
            persist_directory=chroma_path,
            collection_metadata={"hnsw:space": "cosine"},
        )
        send_message({'status': f"Loaded vectorstore for {source}"})
    else:
        send_message({'status': 'error', 'message': f"Could not find vectorstore for {source}"})
    
    return vectorstore


def chunk_id(doc):
    # Chroma record ids are not always exposed by the retriever, so fall back to a
    # content hash that stays stable across queries and app restarts
    doc_id = getattr(doc, 'id', None)
    if doc_id:
        return str(doc_id)
    digest = hashlib.sha1(
        f"{doc.metadata.get('source', '')}:{doc.page_content}".encode('utf-8')
    ).hexdigest()
    return f"sha1:{digest[:16]}"

def build_citation(index, doc, score, included):
    metadata = doc.metadata or {}
    text = doc.page_content[:MAX_DOCUMENT_LENGTH]
    return {
        'index': index,
        'id': chunk_id(doc),
        'source': metadata.get('source', 'Unknown source'),
        'page': metadata.get('page', metadata.get('page_number')),
        'section': metadata.get('section', metadata.get('title')),
        'score': round(float(score), 4),
        'text': text,
        'characters': len(doc.page_content),
        'truncated': len(doc.page_content) > MAX_DOCUMENT_LENGTH,
        'tokens': estimate_tokens(text),
        'included': included,
    }

async def retrieve(prompt):
    global chain, vectorstore, llm

    if vectorstore is None:
        return "Not yet loaded vectorstore", [], [], { 'query': prompt, 'error': 'Not yet loaded vectorstore' }

    docs = vectorstore.similarity_search_with_relevance_scores(prompt, k=RAG_TOP_K)

    # Every chunk the retriever returned is reported, flagged with whether it was
    # actually passed to the model. Citation numbers are stable across the whole
    # retrieved set, so the numbers the model is asked to cite match the UI list.
    citations = [
        build_citation(i + 1, doc, score, score > RAG_MIN_SCORE)
        for i, (doc, score) in enumerate(docs)
    ]
    docset = [
        (citation, doc) for citation, (doc, _) in zip(citations, docs) if citation['included']
    ]
    sources = [doc.metadata.get('source', 'Unknown source') for _, doc in docset]

    if len(docset) == 0:
        rag_prompt = f"""Answer the following question:
        {prompt}"""
    else:
        excerpts = '\n'.join(
            f"[{citation['index']}] (source: {citation['source']}) {citation['text']}"
            for citation, _ in docset
        )
        rag_prompt = f"""Given the following numbered excerpts from documents retrieved from similarity to the prompt (ordered with the most relevant information first):
        {excerpts}
        Cite the excerpts you use inline with their bracketed number, for example [1].
        Answer the following question:
        {prompt}"""

    top_score = citations[0]['score'] if len(citations) > 0 else None
    included_citations = [c for c in citations if c['included']]

    details = {
        'query': prompt,
        'top_k': RAG_TOP_K,
        'min_score': RAG_MIN_SCORE,
        'low_confidence_threshold': RAG_LOW_CONFIDENCE_THRESHOLD,
        'top_score': top_score,
        'low_confidence': top_score is None or top_score < RAG_LOW_CONFIDENCE_THRESHOLD,
        'retrieved_chunks': len(citations),
        'included_chunks': len(included_citations),
        'included_chunk_ids': [c['id'] for c in included_citations],
        'max_document_length': MAX_DOCUMENT_LENGTH,
        'chunk_tokens': sum(c['tokens'] for c in included_citations),
        'prompt_characters': len(rag_prompt),
        'prompt_tokens': estimate_tokens(rag_prompt),
    }

    return rag_prompt, sources, citations, details

async def retrieve_embeddings():
    global vectorstore_source, vectorstore, vectorstore_directory
    while True:
        query = input()
        q = urllib.parse.unquote(query)
        try:
            # parse q as json
            cmd = json.loads(q)
            if 'dataset' in cmd:
                load_vectorstore(cmd['dataset'])
                continue
        except:
            pass
        if q == "exit":
            break
        retrieval_result, sources, citations, details = await retrieve(q)
        send_message({
            "retrieval": retrieval_result,
            "role": "assistant",
            "sources": sources,
            "citations": citations,
            "retrieval_details": details,
            "protocol_version": PROTOCOL_VERSION,
            "vectorstore": vectorstore_source,
            "directory": vectorstore_directory,
        })

if __name__ == "__main__":
    try:
        loop = asyncio.new_event_loop()
        dataset = "2024 NBA Cup" if len(sys.argv) < 3 else sys.argv[2]
        if len(sys.argv) > 1 and sys.argv[1] == "embed":
            # load_vectorstore("2024 United States Grand Prix")
            load_vectorstore(dataset)
            loop.run_until_complete(retrieve_embeddings())
        
    except Exception as e:
        send_message({"status": "error", "message": str(e)})
        import traceback
        traceback.print_exc()
        raise e