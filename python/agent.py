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

"""Multi-turn agentic RAG loop for the Dell Validated Design RAG application.

The agent is deliberately free of any heavy dependency (LangChain, Chroma,
embeddings) so the retrieval and tool logic can be exercised on a plain CPU with
the fake retriever and the stub generator used by ``python/tests/test_agent.py``.
``python/rag-embed.py`` wires the real Chroma retriever and the on-device
language model bridge into it.

All generation runs through the ``Generator`` protocol. Every generation is
either internal (query rewriting, tool selection, memory summarization) or the
single streamed final answer, and the agent never touches the network.
"""

import asyncio
import ast
import json
import math
import operator
import os
import re
import time

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

# Purposes reported for each generation so the caller can decide what to stream.
PURPOSE_REWRITE = 'rewrite'
PURPOSE_TOOL_DECISION = 'tool-decision'
PURPOSE_SUMMARIZE = 'summarize'
PURPOSE_ANSWER = 'answer'

# Event types emitted for the UI step trace.
EVENT_REWRITE = 'rewrite'
EVENT_RETRIEVAL = 'retrieval'
EVENT_TOOL_CALL = 'tool-call'
EVENT_TOOL_RESULT = 'tool-result'
EVENT_ANSWER_START = 'answer-start'
EVENT_TELEMETRY = 'telemetry'
EVENT_NOTICE = 'notice'
EVENT_DONE = 'done'
EVENT_CANCELLED = 'cancelled'
EVENT_ERROR = 'error'

MAX_DOCUMENT_LENGTH = 1000 * 5  # ~Up to 1,000 words per document limit

# Characters per token, used only for the clearly-labelled approximate context
# size reported in the telemetry panel. The on-device tokenizers live inside the
# native chat binaries and are not reachable from here.
APPROX_CHARS_PER_TOKEN = 4


class AgentCancelled(Exception):
    """Raised when the user aborts the turn."""


class ToolError(Exception):
    """Raised when a tool cannot answer with the given arguments."""


@dataclass
class AgentConfig:
    max_iterations: int = 4
    tool_timeout_s: float = 5.0
    turn_timeout_s: float = 180.0
    retrieval_k: int = 3
    min_relevance_score: float = 0.05
    max_recent_turns: int = 4
    max_summary_chars: int = 800
    max_tool_result_chars: int = 1200
    max_rewrite_tokens: int = 96
    max_decision_tokens: int = 128
    max_summary_tokens: int = 160

    @classmethod
    def from_env(cls, environ: Optional[Dict[str, str]] = None) -> 'AgentConfig':
        env = os.environ if environ is None else environ

        def number(name: str, fallback):
            raw = env.get(name)
            if raw is None or str(raw).strip() == '':
                return fallback
            try:
                return type(fallback)(raw)
            except (TypeError, ValueError):
                return fallback

        return cls(
            max_iterations=number('RAG_AGENT_MAX_ITERATIONS', cls.max_iterations),
            tool_timeout_s=number('RAG_AGENT_TOOL_TIMEOUT', cls.tool_timeout_s),
            turn_timeout_s=number('RAG_AGENT_TURN_TIMEOUT', cls.turn_timeout_s),
            max_recent_turns=number('RAG_AGENT_MEMORY_TURNS', cls.max_recent_turns),
        )


@dataclass
class RetrievedDocument:
    content: str
    source: str
    score: float = 0.0


@dataclass
class Turn:
    user: str
    assistant: str


@dataclass
class ToolCall:
    name: str
    args: Dict[str, Any]


def approx_tokens(text: str) -> int:
    """Approximate token count. Reported as an approximation in the UI."""
    return math.ceil(len(text or '') / APPROX_CHARS_PER_TOKEN)


#### Tools ####################################################################
# Every tool is local-only: the offline guarantee of this design is the reason
# no tool may reach the network.

_ALLOWED_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

MAX_CALCULATOR_EXPONENT = 64


def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression without executing arbitrary code."""
    if not expression or not str(expression).strip():
        raise ToolError('No expression provided')

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ToolError('Only numeric literals are supported')
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINARY_OPS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > MAX_CALCULATOR_EXPONENT:
                raise ToolError(f"Exponent above {MAX_CALCULATOR_EXPONENT} is not supported")
            return _ALLOWED_BINARY_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
            return _ALLOWED_UNARY_OPS[type(node.op)](evaluate(node.operand))
        raise ToolError('Only + - * / // % ** on numbers are supported')

    try:
        parsed = ast.parse(str(expression).strip(), mode='eval')
    except SyntaxError:
        raise ToolError(f"Could not parse expression: {expression}")

    try:
        value = evaluate(parsed)
    except ZeroDivisionError:
        raise ToolError('Division by zero')

    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{expression} = {value}"


def current_datetime(now: Optional[datetime] = None) -> str:
    """Local date and time of the AI PC."""
    moment = now if now is not None else datetime.now()
    offset = moment.astimezone().utcoffset() if moment.tzinfo is None else moment.utcoffset()
    utc = (moment if moment.tzinfo is not None else moment.astimezone()).astimezone(timezone.utc)
    return (
        f"Local date and time: {moment.strftime('%Y-%m-%d %H:%M:%S')} "
        f"(UTC offset {offset}); UTC: {utc.strftime('%Y-%m-%d %H:%M:%S')}"
    )


class Retriever:
    """Interface implemented by the Chroma retriever in ``rag-embed.py``."""

    def search(self, query: str, k: int = 3, source: Optional[str] = None) -> List[RetrievedDocument]:
        raise NotImplementedError

    def list_sources(self) -> List[str]:
        raise NotImplementedError

    @property
    def name(self) -> str:
        raise NotImplementedError


@dataclass
class Tool:
    name: str
    description: str
    args: Sequence[str]
    run: Callable[..., str]

    def spec(self) -> str:
        args = ', '.join(f'"{arg}": "<{arg}>"' for arg in self.args) or ''
        return f"- {self.name}({args}) — {self.description}"


def build_tools(retriever: Optional[Retriever], config: AgentConfig) -> Dict[str, Tool]:
    def file_search(query: str) -> str:
        if retriever is None:
            raise ToolError('No vector store is loaded')
        sources = retriever.list_sources()
        terms = [term for term in re.split(r'\W+', (query or '').lower()) if len(term) > 2]
        matches = [s for s in sources if any(term in s.lower() for term in terms)]
        if not matches:
            # Fall back to similarity search so semantically close documents are
            # still discoverable when no title matches literally.
            matches = []
            for doc in retriever.search(query, k=config.retrieval_k * 2):
                if doc.source not in matches:
                    matches.append(doc.source)
        if not matches:
            return f"No ingested documents matched '{query}'"
        return f"Ingested documents matching '{query}': " + ', '.join(matches[:10])

    def search_document(document: str, query: str = '') -> str:
        if retriever is None:
            raise ToolError('No vector store is loaded')
        if not document:
            raise ToolError('No document provided')
        docs = retriever.search(query or document, k=config.retrieval_k, source=document)
        if not docs:
            return f"No content found in '{document}' for '{query or document}'"
        excerpts = [doc.content[:config.max_tool_result_chars] for doc in docs]
        return f"Excerpts from '{document}': " + ' … '.join(excerpts)

    tools = [
        Tool(
            name='file_search',
            description='List locally ingested documents whose contents match a phrase',
            args=['query'],
            run=file_search,
        ),
        Tool(
            name='search_document',
            description='Search inside one specific ingested document',
            args=['document', 'query'],
            run=search_document,
        ),
        Tool(
            name='calculator',
            description='Evaluate an arithmetic expression',
            args=['expression'],
            run=lambda expression: calculate(expression),
        ),
        Tool(
            name='datetime',
            description="Get this AI PC's current local date and time",
            args=[],
            run=lambda: current_datetime(),
        ),
    ]
    return {tool.name: tool for tool in tools}


#### Memory ###################################################################


class ConversationMemory:
    """Bounded memory: the most recent turns verbatim, older turns summarized."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.turns: List[Turn] = []
        self.summary: str = ''

    def add_turn(self, user: str, assistant: str) -> None:
        self.turns.append(Turn(user=user, assistant=assistant))

    def reset(self) -> None:
        self.turns = []
        self.summary = ''

    @property
    def overflow(self) -> List[Turn]:
        extra = len(self.turns) - self.config.max_recent_turns
        return self.turns[:extra] if extra > 0 else []

    def transcript(self) -> str:
        lines = []
        if self.summary:
            lines.append(f"Summary of earlier conversation: {self.summary}")
        for turn in self.turns[-self.config.max_recent_turns:]:
            lines.append(f"User: {turn.user}")
            lines.append(f"Assistant: {turn.assistant}")
        return '\n'.join(lines)

    async def compact(self, generate) -> None:
        """Fold turns beyond the recent window into the running summary."""
        overflow = self.overflow
        if not overflow:
            return
        transcript = '\n'.join(
            f"User: {turn.user}\nAssistant: {turn.assistant}" for turn in overflow
        )
        prompt = (
            'Summarize the conversation below in at most three sentences. Keep entity '
            'names, because later questions refer back to them with pronouns.\n'
            f"Existing summary: {self.summary or 'none'}\n"
            f"Conversation:\n{transcript}\nSummary:"
        )
        summary = await generate(prompt, PURPOSE_SUMMARIZE, self.config.max_summary_tokens)
        self.summary = (summary or self.summary or '').strip()[:self.config.max_summary_chars]
        self.turns = self.turns[len(overflow):]


#### Prompts ##################################################################


def rewrite_prompt(transcript: str, question: str) -> str:
    return (
        'Rewrite the follow-up message as a standalone search query that keeps every '
        'entity it refers to. Resolve pronouns using the conversation. Reply with the '
        'query only, no explanation.\n'
        f"Conversation:\n{transcript}\n"
        f"Follow-up message: {question}\n"
        'Standalone query:'
    )


def decision_prompt(tools: Dict[str, Tool], transcript: str, question: str,
                    context: str, scratchpad: str, iterations_left: int) -> str:
    specs = '\n'.join(tool.spec() for tool in tools.values())
    return (
        'You answer questions about locally ingested documents on an offline AI PC. '
        'You may call one of these local tools, or answer directly if the context is '
        'sufficient.\n'
        f"Tools:\n{specs}\n"
        'Reply with exactly one of:\n'
        'TOOL: <tool name>\nARGS: <json object of arguments>\n'
        'or\nANSWER\n'
        f"Tool calls left: {iterations_left}\n"
        f"Conversation:\n{transcript}\n"
        f"Retrieved context:\n{context}\n"
        f"Tool results so far:\n{scratchpad or 'none'}\n"
        f"Question: {question}\n"
        'Decision:'
    )


def answer_prompt(transcript: str, question: str, context: str, scratchpad: str) -> str:
    sections = [
        'Given the following information retrieved from local documents by similarity '
        'to the question (most relevant first):',
        context or 'No relevant documents were retrieved.',
    ]
    if scratchpad:
        sections.append(f"Results from local tools:\n{scratchpad}")
    if transcript:
        sections.append(f"Conversation so far:\n{transcript}")
    sections.append(f"Answer the following question:\n{question}")
    return '\n'.join(sections)


def parse_decision(reply: str, tools: Dict[str, Tool]) -> Optional[ToolCall]:
    """Parse a tool-decision reply. ``None`` means answer with what we have."""
    text = (reply or '').strip()
    if not text:
        return None

    match = re.search(r'TOOL:\s*([A-Za-z_][A-Za-z0-9_]*)', text)
    if match is None or match.group(1) not in tools:
        return None
    name = match.group(1)

    args: Dict[str, Any] = {}
    args_match = re.search(r'ARGS:\s*(\{.*\})', text, re.DOTALL)
    if args_match is not None:
        try:
            parsed = json.loads(args_match.group(1))
            if isinstance(parsed, dict):
                args = {str(key): value for key, value in parsed.items()}
        except json.JSONDecodeError:
            args = {}

    expected = set(tools[name].args)
    return ToolCall(name=name, args={k: v for k, v in args.items() if k in expected})


#### Generators ###############################################################


class Generator:
    """Text generation used by the agent.

    ``on_token`` is called with each incremental chunk when ``stream`` is set, so
    the renderer can show tokens as they are produced.
    """

    async def generate(self, prompt: str, purpose: str, max_tokens: int,
                       stream: bool = False,
                       on_token: Optional[Callable[[str], None]] = None) -> str:
        raise NotImplementedError

    @property
    def label(self) -> str:
        raise NotImplementedError


class StubGenerator(Generator):
    """Deterministic offline generator used by ``DEMO_STUB_LLM``.

    It produces the rewritten queries, tool decisions and answers the agent loop
    needs without any model weights, which is what makes the agent testable on a
    CPU-only machine with no NPU and no vendor SDK.
    """

    _MATH_PATTERN = re.compile(r'^[\s\d+\-*/%().^]+$')
    _PRONOUN_PATTERN = re.compile(r'\b(it|its|it\'s|that|this|they|their|them|those|the same)\b',
                                  re.IGNORECASE)
    _LEAD_PATTERN = re.compile(r'^(and|but|so|ok|okay|well)\b[\s,]*', re.IGNORECASE)

    def __init__(self, tools: Optional[Dict[str, Tool]] = None):
        self.tools = tools or {}
        self.calls: List[Tuple[str, str]] = []

    @property
    def label(self) -> str:
        return 'stub (DEMO_STUB_LLM)'

    async def generate(self, prompt: str, purpose: str, max_tokens: int,
                       stream: bool = False,
                       on_token: Optional[Callable[[str], None]] = None) -> str:
        self.calls.append((purpose, prompt))
        if purpose == PURPOSE_REWRITE:
            text = self._rewrite(prompt)
        elif purpose == PURPOSE_TOOL_DECISION:
            text = self._decide(prompt)
        elif purpose == PURPOSE_SUMMARIZE:
            text = self._summarize(prompt)
        else:
            text = self._answer(prompt)

        if stream and on_token is not None:
            for chunk in re.findall(r'\S+\s*', text):
                on_token(chunk)
                await asyncio.sleep(0)
        return text

    @staticmethod
    def _tail(prompt: str, marker: str) -> str:
        _, _, rest = prompt.rpartition(marker)
        return rest.strip().splitlines()[0].strip() if rest.strip() else ''

    def _rewrite(self, prompt: str) -> str:
        question = self._tail(prompt, 'Follow-up message:')
        subject = ''
        for line in prompt.splitlines():
            if line.startswith('User: '):
                subject = line[len('User: '):].strip().rstrip('?')
        if not question:
            return subject
        if subject and self._PRONOUN_PATTERN.search(question):
            # Appending the referent keeps the query readable; substituting the
            # earlier question into the pronoun's place produces broken text.
            return f"{self._LEAD_PATTERN.sub('', question).strip()} (in the context of: {subject})"
        return question

    def _decide(self, prompt: str) -> str:
        question = self._tail(prompt, 'Question:')
        if not prompt.rpartition('Tool results so far:')[2].strip().startswith('none'):
            # A tool already ran this turn; answer with what we have.
            return 'ANSWER'
        expression = question.rstrip('?').strip()
        if 'calculator' in self.tools and self._MATH_PATTERN.match(expression) and any(
                ch.isdigit() for ch in expression):
            return 'TOOL: calculator\nARGS: ' + json.dumps({'expression': expression})
        lowered = question.lower()
        if 'datetime' in self.tools and ('what time' in lowered or "today's date" in lowered
                                         or 'what date' in lowered):
            return 'TOOL: datetime\nARGS: {}'
        if 'file_search' in self.tools and ('which documents' in lowered
                                           or 'what documents' in lowered
                                           or 'what do you have' in lowered):
            return 'TOOL: file_search\nARGS: ' + json.dumps({'query': question})
        return 'ANSWER'

    def _summarize(self, prompt: str) -> str:
        users = [line[len('User: '):] for line in prompt.splitlines() if line.startswith('User: ')]
        if not users:
            return ''
        existing = self._tail(prompt, 'Existing summary:')
        topics = '; '.join(users)
        if existing and existing != 'none':
            return f"{existing}; {topics}"
        return f"Earlier the user asked about: {topics}"

    def _answer(self, prompt: str) -> str:
        question = self._tail(prompt, 'Answer the following question:')
        has_context = 'No relevant documents were retrieved.' not in prompt
        prefix = 'Based on the retrieved documents' if has_context else 'Without any retrieved documents'
        return f"[stub answer] {prefix}, responding to: {question}"


#### Agent ####################################################################


@dataclass
class TurnResult:
    answer: str
    standalone_query: str
    sources: List[str] = field(default_factory=list)
    tool_calls: List[ToolCall] = field(default_factory=list)
    iterations: int = 0
    cancelled: bool = False
    telemetry: Dict[str, Any] = field(default_factory=dict)


class Agent:
    """Bounded multi-turn agentic RAG loop."""

    def __init__(self, generator: Generator, retriever: Optional[Retriever] = None,
                 config: Optional[AgentConfig] = None,
                 emit: Optional[Callable[[str, Dict[str, Any]], None]] = None,
                 on_token: Optional[Callable[[str], None]] = None,
                 is_cancelled: Optional[Callable[[], bool]] = None):
        self.generator = generator
        self.retriever = retriever
        self.config = config or AgentConfig()
        self.tools = build_tools(retriever, self.config)
        self.memory = ConversationMemory(self.config)
        self._emit = emit or (lambda event_type, payload: None)
        self._on_token = on_token
        self._is_cancelled = is_cancelled or (lambda: False)

    def emit(self, event_type: str, payload: Optional[Dict[str, Any]] = None) -> None:
        self._emit(event_type, payload or {})

    def _check_cancelled(self) -> None:
        if self._is_cancelled():
            raise AgentCancelled()

    async def _generate(self, prompt: str, purpose: str, max_tokens: int,
                        stream: bool = False) -> str:
        self._check_cancelled()
        return await self.generator.generate(
            prompt, purpose, max_tokens,
            stream=stream,
            on_token=self._on_token if stream else None,
        )

    async def rewrite_query(self, question: str) -> str:
        transcript = self.memory.transcript()
        if not transcript:
            return question
        reply = await self._generate(
            rewrite_prompt(transcript, question), PURPOSE_REWRITE, self.config.max_rewrite_tokens)
        standalone = (reply or '').strip().splitlines()[0].strip() if (reply or '').strip() else ''
        standalone = standalone.strip('"').strip()
        # A rewrite that lost the question entirely is worse than the original.
        return standalone if standalone else question

    def retrieve(self, query: str) -> Tuple[List[RetrievedDocument], float]:
        if self.retriever is None:
            return [], 0.0
        started = time.perf_counter()
        docs = self.retriever.search(query, k=self.config.retrieval_k)
        latency_ms = (time.perf_counter() - started) * 1000
        relevant = [doc for doc in docs if doc.score > self.config.min_relevance_score]
        return relevant, latency_ms

    async def run_tool(self, call: ToolCall) -> str:
        tool = self.tools.get(call.name)
        if tool is None:
            raise ToolError(f"Unknown tool {call.name}")
        try:
            return await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(None, lambda: tool.run(**call.args)),
                timeout=self.config.tool_timeout_s,
            )
        except asyncio.TimeoutError:
            raise ToolError(f"{call.name} timed out after {self.config.tool_timeout_s}s")
        except TypeError as error:
            raise ToolError(f"{call.name} called with invalid arguments: {error}")

    async def ask(self, question: str) -> TurnResult:
        try:
            return await asyncio.wait_for(self._ask(question), timeout=self.config.turn_timeout_s)
        except asyncio.TimeoutError:
            self.emit(EVENT_ERROR, {'message': f"Turn timed out after {self.config.turn_timeout_s}s"})
            return TurnResult(answer='', standalone_query=question, cancelled=True)
        except AgentCancelled:
            self.emit(EVENT_CANCELLED, {})
            return TurnResult(answer='', standalone_query=question, cancelled=True)

    async def _ask(self, question: str) -> TurnResult:
        turn_started = time.perf_counter()

        standalone_query = await self.rewrite_query(question)
        self.emit(EVENT_REWRITE, {
            'question': question,
            'query': standalone_query,
            'rewritten': standalone_query != question,
        })

        docs, retrieval_ms = self.retrieve(standalone_query)
        sources: List[str] = []
        for doc in docs:
            if doc.source not in sources:
                sources.append(doc.source)
        self.emit(EVENT_RETRIEVAL, {
            'query': standalone_query,
            'documents': len(docs),
            'sources': sources,
            'latency_ms': round(retrieval_ms, 2),
            'vectorstore': self.retriever.name if self.retriever is not None else None,
        })

        context = '\n'.join(doc.content[:MAX_DOCUMENT_LENGTH] for doc in docs)
        scratchpad = ''
        tool_calls: List[ToolCall] = []
        iterations = 0

        while iterations < self.config.max_iterations:
            self._check_cancelled()
            decision = await self._generate(
                decision_prompt(self.tools, self.memory.transcript(), question, context,
                                scratchpad, self.config.max_iterations - iterations),
                PURPOSE_TOOL_DECISION, self.config.max_decision_tokens)
            call = parse_decision(decision, self.tools)
            if call is None:
                break

            iterations += 1
            tool_calls.append(call)
            self.emit(EVENT_TOOL_CALL, {'name': call.name, 'args': call.args, 'iteration': iterations})
            try:
                result = await self.run_tool(call)
                result = (result or '')[:self.config.max_tool_result_chars]
                self.emit(EVENT_TOOL_RESULT, {'name': call.name, 'result': result, 'error': None})
            except ToolError as error:
                result = f"error: {error}"
                self.emit(EVENT_TOOL_RESULT, {'name': call.name, 'result': None, 'error': str(error)})
            scratchpad += f"{call.name}({json.dumps(call.args)}) -> {result}\n"
        else:
            self.emit(EVENT_NOTICE, {
                'message': f"Reached the {self.config.max_iterations} tool call limit; answering now",
            })

        prompt = answer_prompt(self.memory.transcript(), question, context, scratchpad)
        self.emit(EVENT_ANSWER_START, {
            'approx_context_tokens': approx_tokens(prompt),
            'context_chars': len(prompt),
        })
        answer = await self._generate(prompt, PURPOSE_ANSWER, 0, stream=True)

        self.memory.add_turn(question, answer or '')
        await self.memory.compact(
            lambda p, purpose, max_tokens: self._generate(p, purpose, max_tokens))

        telemetry = {
            'retrieval_latency_ms': round(retrieval_ms, 2),
            'approx_context_tokens': approx_tokens(prompt),
            'context_chars': len(prompt),
            'documents_retrieved': len(docs),
            'tool_calls': len(tool_calls),
            'agent_turn_ms': round((time.perf_counter() - turn_started) * 1000, 2),
            'generator': self.generator.label,
        }
        self.emit(EVENT_TELEMETRY, telemetry)
        self.emit(EVENT_DONE, {'sources': sources, 'query': standalone_query})

        return TurnResult(
            answer=answer or '',
            standalone_query=standalone_query,
            sources=sources,
            tool_calls=tool_calls,
            iterations=iterations,
            telemetry=telemetry,
        )
