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
import json
import os
import sys
import urllib.parse

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from agent import (MAX_DOCUMENT_LENGTH, Agent, AgentConfig, RetrievedDocument, Retriever,
                   StubGenerator)
from llm_bridge import BridgeGenerator

sys.stdin.reconfigure(encoding='utf-8')
sys.stdout.reconfigure(encoding='utf-8')

load_dotenv()

embeddings_model = "nomic-embed-text"
hf_embeddings_model = "nomic-ai/nomic-embed-text-v1.5"

chain = None
vectorstore = None
llm = None
vectorstore_source = None

agent = None
generator = None
active_turn = None
cancelled = False

# The multi-turn agent loop replaces the single-shot retrieval when enabled.
agent_enabled = os.environ.get('RAG_AGENT', 'true') != 'false'
# DEMO_STUB_LLM replaces the on-device model with a deterministic generator so the
# agent loop can be exercised without NPU silicon or the vendor SDKs.
stub_llm = os.environ.get('DEMO_STUB_LLM', 'false') == 'true'

def send_message(message):
    state = { 'status': 'ready'}
    # merge message dict to state dict
    state.update(message)
    print(urllib.parse.quote(json.dumps(state)), flush=True)

def get_chroma_path(source):
    if source is None:
        return f"./vectorstores/chroma_langchain_db"
    return f"./vectorstores/chroma_langchain_db-{source.encode('ascii', 'ignore').decode('ascii').replace(' ', '_').replace('(', '').replace(')', '')}"

def load_vectorstore(source=None):
    # Load example document
    global chain, vectorstore, llm, vectorstore_source

    vectorstore_source = source if source is not None else "Default"

    if source is None:
        send_message({'status': 'error', 'message': f"No source provided"})
    chroma_path = get_chroma_path(source)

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

    if agent_enabled:
        build_agent()

    return vectorstore


class ChromaRetriever(Retriever):
    """Chroma-backed retriever used by the agent loop and its document tools."""

    def __init__(self, store, source):
        self.store = store
        self.source = source

    @property
    def name(self):
        return self.source

    def search(self, query, k=3, source=None):
        search_filter = {'source': source} if source else None
        docs = self.store.similarity_search_with_relevance_scores(
            query, k=k, filter=search_filter)
        return [
            RetrievedDocument(
                content=doc.page_content,
                source=doc.metadata.get('source', 'unknown'),
                score=score,
            )
            for doc, score in docs
        ]

    def list_sources(self):
        sources = []
        try:
            for metadata in self.store.get(include=['metadatas'])['metadatas']:
                source = (metadata or {}).get('source')
                if source and source not in sources:
                    sources.append(source)
        except Exception as e:
            send_message({'status': f"Could not list ingested documents: {e}"})
        return sources


def emit_agent_event(event_type, payload):
    event = {'type': event_type}
    event.update(payload)
    send_message({'agent': event})


def emit_token(text):
    # Only the stub generator streams from here: tokens produced by the native
    # chat process are streamed to the renderer by the Electron main process.
    if text:
        send_message({'token': text})


def build_agent():
    global agent, generator

    config = AgentConfig.from_env()
    retriever = ChromaRetriever(vectorstore, vectorstore_source) if vectorstore is not None else None

    if stub_llm:
        generator = StubGenerator()
    else:
        generator = BridgeGenerator(send_message)

    agent = Agent(
        generator,
        retriever=retriever,
        config=config,
        emit=emit_agent_event,
        on_token=emit_token,
        is_cancelled=lambda: cancelled,
    )

    if stub_llm:
        # The stub decides which tool to call from the tool set it is given.
        generator.tools = agent.tools

    send_message({'status': f"Agent ready with {len(agent.tools)} local tools"})
    return agent


async def retrieve(prompt):
    global chain, vectorstore, llm

    if vectorstore is None:        
        return "Not yet loaded vectorstore"
    
    docs = vectorstore.similarity_search_with_relevance_scores(prompt, k=3)

    docset = [(doc, score) for doc, score in docs if score > 0.05]
    sources = [doc[0].metadata["source"] for doc in docset]
    
    if len(docset) == 0:
        rag_prompt = f"""Answer the following question:
        {prompt}"""
    else:
        rag_prompt = f"""Given the following information from documents retrieved from similarity to the prompt (ordered with the most relevant information first):
        {[doc[0].page_content[:MAX_DOCUMENT_LENGTH] for doc in docset]}
        Answer the following question:
        {prompt}"""

    return rag_prompt, sources


async def run_turn(question):
    global active_turn, cancelled

    if agent is None:
        build_agent()

    cancelled = False
    try:
        await agent.ask(question)
    except Exception as e:
        emit_agent_event('error', {'message': str(e)})
    finally:
        active_turn = None


async def handle_query(question):
    global active_turn

    if not agent_enabled:
        retrieval_result, sources = await retrieve(question)
        send_message({"retrieval": retrieval_result, "role": "assistant", "sources": sources, "vectorstore": vectorstore_source, "directory": vectorstore._persist_directory})
        return

    if active_turn is not None and not active_turn.done():
        emit_agent_event('error', {'message': 'A request is already running'})
        return

    # Run the agent as a task so generation replies and cancellations keep being
    # read from stdin while the turn is in flight.
    active_turn = asyncio.ensure_future(run_turn(question))


def cancel_turn():
    global cancelled

    cancelled = True
    if isinstance(generator, BridgeGenerator):
        generator.cancel_all()
    emit_agent_event('cancelled', {})


async def read_line():
    return await asyncio.get_event_loop().run_in_executor(None, sys.stdin.readline)


async def retrieve_embeddings():
    global vectorstore_source, vectorstore, cancelled

    while True:
        line = await read_line()
        if line == '':
            break
        q = urllib.parse.unquote(line.strip())
        if q == '':
            continue
        try:
            # parse q as json
            cmd = json.loads(q)
            if 'dataset' in cmd:
                load_vectorstore(cmd['dataset'])
                continue
            if 'generation' in cmd:
                if isinstance(generator, BridgeGenerator):
                    generator.handle_reply(cmd['generation'])
                continue
            if cmd.get('cancel'):
                cancel_turn()
                continue
            if cmd.get('reset'):
                if agent is not None:
                    agent.memory.reset()
                continue
            if 'query' in cmd:
                q = cmd['query']
        except json.JSONDecodeError:
            pass
        if q == "exit":
            break
        await handle_query(q)

if __name__ == "__main__":
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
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
