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

"""CPU-only tests for the agent loop.

Run from the project root with:

    python -m unittest discover -s python/tests

They use a fake retriever and the ``DEMO_STUB_LLM`` stub generator, so no NPU,
vendor SDK, embeddings model or vector store is required.
"""

import asyncio
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from agent import (Agent, AgentCancelled, AgentConfig, RetrievedDocument, Retriever,
                   StubGenerator, ToolCall, ToolError, calculate, current_datetime,
                   parse_decision)
from llm_bridge import BridgeGenerator, GenerationError


class FakeRetriever(Retriever):
    def __init__(self, documents):
        self.documents = documents
        self.queries = []

    @property
    def name(self):
        return 'fake'

    def search(self, query, k=3, source=None):
        self.queries.append((query, source))
        matches = [doc for doc in self.documents if source is None or doc.source == source]
        return matches[:k]

    def list_sources(self):
        return sorted({doc.source for doc in self.documents})


def documents():
    return [
        RetrievedDocument(content='The 2024 NBA Cup is an in-season tournament.',
                          source='2024 NBA Cup', score=0.8),
        RetrievedDocument(content='Group play uses point differential tiebreakers.',
                          source='2024 NBA Cup group play', score=0.4),
    ]


def build_agent(retriever=None, events=None, tokens=None, config=None, cancelled=None):
    generator = StubGenerator()
    agent = Agent(
        generator,
        retriever=retriever,
        config=config or AgentConfig(),
        emit=(lambda event_type, payload: events.append((event_type, payload))) if events is not None else None,
        on_token=(lambda text: tokens.append(text)) if tokens is not None else None,
        is_cancelled=cancelled,
    )
    generator.tools = agent.tools
    return agent


def run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class CalculatorToolTest(unittest.TestCase):
    def test_evaluates_arithmetic(self):
        self.assertEqual(calculate('2 + 3 * 4'), '2 + 3 * 4 = 14')
        self.assertEqual(calculate('10 / 4'), '10 / 4 = 2.5')

    def test_rejects_code_execution(self):
        for expression in ['__import__("os").getcwd()', 'open("/etc/passwd").read()', 'a + 1']:
            with self.assertRaises(ToolError):
                calculate(expression)

    def test_rejects_unbounded_exponent(self):
        with self.assertRaises(ToolError):
            calculate('9 ** 9999')

    def test_reports_division_by_zero(self):
        with self.assertRaises(ToolError):
            calculate('1 / 0')


class DateTimeToolTest(unittest.TestCase):
    def test_reports_local_and_utc(self):
        result = current_datetime()
        self.assertIn('Local date and time:', result)
        self.assertIn('UTC:', result)


class DecisionParsingTest(unittest.TestCase):
    def setUp(self):
        self.tools = build_agent().tools

    def test_parses_tool_and_arguments(self):
        call = parse_decision('TOOL: calculator\nARGS: {"expression": "2+2"}', self.tools)
        self.assertEqual(call.name, 'calculator')
        self.assertEqual(call.args, {'expression': '2+2'})

    def test_answer_and_unknown_tools_fall_through_to_answering(self):
        self.assertIsNone(parse_decision('ANSWER', self.tools))
        self.assertIsNone(parse_decision('TOOL: web_search\nARGS: {}', self.tools))
        self.assertIsNone(parse_decision('', self.tools))

    def test_drops_arguments_the_tool_does_not_accept(self):
        call = parse_decision('TOOL: datetime\nARGS: {"timezone": "UTC"}', self.tools)
        self.assertEqual(call.args, {})


class HistoryAwareRetrievalTest(unittest.TestCase):
    def test_first_question_is_retrieved_verbatim(self):
        retriever = FakeRetriever(documents())
        agent = build_agent(retriever)
        result = run(agent.ask('What is the 2024 NBA Cup?'))
        self.assertEqual(result.standalone_query, 'What is the 2024 NBA Cup?')
        self.assertEqual(retriever.queries[0][0], 'What is the 2024 NBA Cup?')

    def test_follow_up_pronoun_is_resolved_before_retrieval(self):
        retriever = FakeRetriever(documents())
        events = []
        agent = build_agent(retriever, events=events)
        run(agent.ask('What is the 2024 NBA Cup?'))
        result = run(agent.ask('What about its format?'))

        self.assertNotEqual(result.standalone_query, 'What about its format?')
        self.assertIn('2024 NBA Cup', result.standalone_query)
        self.assertIn('2024 NBA Cup', retriever.queries[-1][0])

        rewrites = [payload for event, payload in events if event == 'rewrite']
        self.assertTrue(rewrites[-1]['rewritten'])

    def test_rewritten_query_keeps_the_follow_up_readable(self):
        retriever = FakeRetriever(documents())
        agent = build_agent(retriever)
        run(agent.ask('How are tiebreakers settled?'))
        result = run(agent.ask('And who won it?'))
        self.assertTrue(result.standalone_query.startswith('who won it?'), result.standalone_query)
        self.assertIn('How are tiebreakers settled', result.standalone_query)

    def test_memory_is_bounded_and_older_turns_are_summarized(self):
        agent = build_agent(FakeRetriever(documents()), config=AgentConfig(max_recent_turns=2))
        for i in range(4):
            run(agent.ask(f"Question {i}?"))
        self.assertLessEqual(len(agent.memory.turns), 2)
        self.assertIn('Question 0', agent.memory.summary)
        self.assertIn('Summary of earlier conversation:', agent.memory.transcript())


class ToolLoopTest(unittest.TestCase):
    def test_calls_the_calculator_and_reports_the_step_trace(self):
        events = []
        agent = build_agent(FakeRetriever(documents()), events=events)
        result = run(agent.ask('2 + 2 * 10'))

        self.assertEqual([call.name for call in result.tool_calls], ['calculator'])
        calls = [payload for event, payload in events if event == 'tool-call']
        results = [payload for event, payload in events if event == 'tool-result']
        self.assertEqual(calls[0]['args'], {'expression': '2 + 2 * 10'})
        self.assertIn('= 22', results[0]['result'])
        self.assertIsNone(results[0]['error'])

    def test_file_search_lists_ingested_documents(self):
        agent = build_agent(FakeRetriever(documents()))
        result = run(agent.ask('Which documents do you have about the NBA Cup?'))
        self.assertEqual([call.name for call in result.tool_calls], ['file_search'])

    def test_search_document_is_restricted_to_one_source(self):
        retriever = FakeRetriever(documents())
        agent = build_agent(retriever)
        result = run(agent.run_tool(ToolCall(
            name='search_document',
            args={'document': '2024 NBA Cup group play', 'query': 'tiebreakers'})))
        self.assertIn('point differential', result)
        self.assertEqual(retriever.queries[-1][1], '2024 NBA Cup group play')

    def test_tool_errors_are_surfaced_without_failing_the_turn(self):
        events = []
        agent = build_agent(FakeRetriever(documents()), events=events)
        result = run(agent.ask('1 / 0'))
        errors = [payload for event, payload in events if event == 'tool-result']
        self.assertEqual(errors[0]['error'], 'Division by zero')
        self.assertTrue(result.answer)

    def test_loop_is_bounded_by_max_iterations(self):
        events = []
        agent = build_agent(FakeRetriever(documents()), events=events,
                            config=AgentConfig(max_iterations=1))

        class AlwaysCallsATool(StubGenerator):
            def _decide(self, prompt):
                return 'TOOL: datetime\nARGS: {}'

        agent.generator = AlwaysCallsATool(agent.tools)
        result = run(agent.ask('What time is it?'))
        self.assertEqual(result.iterations, 1)
        notices = [payload for event, payload in events if event == 'notice']
        self.assertIn('tool call limit', notices[0]['message'])

    def test_tool_timeout_is_reported(self):
        agent = build_agent(FakeRetriever(documents()), config=AgentConfig(tool_timeout_s=0.05))
        import time as time_module
        agent.tools['datetime'].run = lambda: time_module.sleep(1)
        with self.assertRaises(ToolError):
            run(agent.run_tool(ToolCall(name='datetime', args={})))


class StreamingAndCancelTest(unittest.TestCase):
    def test_final_answer_is_streamed_in_chunks(self):
        tokens = []
        agent = build_agent(FakeRetriever(documents()), tokens=tokens)
        result = run(agent.ask('What is the 2024 NBA Cup?'))
        self.assertGreater(len(tokens), 1)
        self.assertEqual(''.join(tokens), result.answer)

    def test_cancellation_stops_the_turn(self):
        events = []
        agent = build_agent(FakeRetriever(documents()), events=events, cancelled=lambda: True)
        result = run(agent.ask('What is the 2024 NBA Cup?'))
        self.assertTrue(result.cancelled)
        self.assertFalse(result.answer)
        self.assertIn('cancelled', [event for event, _ in events])

    def test_turn_timeout_is_bounded(self):
        agent = build_agent(FakeRetriever(documents()), config=AgentConfig(turn_timeout_s=0.01))

        class SlowGenerator(StubGenerator):
            async def generate(self, prompt, purpose, max_tokens, stream=False, on_token=None):
                await asyncio.sleep(1)
                return ''

        agent.generator = SlowGenerator(agent.tools)
        result = run(agent.ask('What is the 2024 NBA Cup?'))
        self.assertTrue(result.cancelled)


class TelemetryTest(unittest.TestCase):
    def test_reports_only_measured_values(self):
        events = []
        agent = build_agent(FakeRetriever(documents()), events=events)
        result = run(agent.ask('What is the 2024 NBA Cup?'))

        telemetry = result.telemetry
        self.assertGreaterEqual(telemetry['retrieval_latency_ms'], 0)
        self.assertGreater(telemetry['approx_context_tokens'], 0)
        self.assertEqual(telemetry['documents_retrieved'], 2)
        self.assertEqual(telemetry['generator'], 'stub (DEMO_STUB_LLM)')
        # Time-to-first-token and tokens/sec come from the Electron main process,
        # which owns the native chat binary, so they are not invented here.
        self.assertNotIn('time_to_first_token_ms', telemetry)
        self.assertNotIn('tokens_per_second', telemetry)

    def test_retrieval_event_carries_sources_and_latency(self):
        events = []
        agent = build_agent(FakeRetriever(documents()), events=events)
        run(agent.ask('What is the 2024 NBA Cup?'))
        retrieval = [payload for event, payload in events if event == 'retrieval'][0]
        self.assertEqual(retrieval['documents'], 2)
        self.assertIn('2024 NBA Cup', retrieval['sources'])
        self.assertGreaterEqual(retrieval['latency_ms'], 0)


class BridgeGeneratorTest(unittest.TestCase):
    def test_streams_tokens_from_the_main_process(self):
        sent = []
        bridge = BridgeGenerator(sent.append)

        async def scenario():
            task = asyncio.ensure_future(
                bridge.generate('prompt', 'answer', 0, stream=True))
            await asyncio.sleep(0)
            request_id = sent[0]['generate']['request_id']
            bridge.handle_reply({'request_id': request_id, 'token': 'Hello '})
            bridge.handle_reply({'request_id': request_id, 'token': 'world'})
            bridge.handle_reply({'request_id': request_id, 'done': True})
            return await task

        self.assertEqual(run(scenario()), 'Hello world')
        self.assertTrue(sent[0]['generate']['stream'])
        self.assertEqual(sent[0]['generate']['purpose'], 'answer')

    def test_cancel_aborts_the_pending_generation(self):
        sent = []
        bridge = BridgeGenerator(sent.append)

        async def scenario():
            task = asyncio.ensure_future(bridge.generate('prompt', 'answer', 0, stream=True))
            await asyncio.sleep(0)
            bridge.cancel_all()
            await task

        with self.assertRaises(AgentCancelled):
            run(scenario())

    def test_generation_errors_are_raised(self):
        sent = []
        bridge = BridgeGenerator(sent.append, timeout_s=0.05)

        async def scenario():
            task = asyncio.ensure_future(bridge.generate('prompt', 'rewrite', 32))
            await asyncio.sleep(0)
            bridge.handle_reply({'request_id': sent[0]['generate']['request_id'],
                                 'error': 'chat process exited'})
            await task

        with self.assertRaises(GenerationError):
            run(scenario())

    def test_timeout_is_bounded(self):
        bridge = BridgeGenerator(lambda message: None, timeout_s=0.01)
        with self.assertRaises(GenerationError):
            run(bridge.generate('prompt', 'rewrite', 32))


if __name__ == '__main__':
    unittest.main()
