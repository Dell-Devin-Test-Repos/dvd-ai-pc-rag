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

"""Generation bridge between the Python agent loop and the native chat binary.

The language model runs in ``cpp/openvino_genai_chat`` or ``cpp/qnn_genai_chat``,
which Electron owns. The agent therefore asks Electron to generate by printing a
``generate`` message on stdout, and Electron feeds the reply back on stdin:

    python -> electron  {"generate": {"request_id": 1, "prompt": "...",
                                      "stream": true, "purpose": "answer",
                                      "max_tokens": 0}}
    electron -> python  {"generation": {"request_id": 1, "token": "Hello"}}
    electron -> python  {"generation": {"request_id": 1, "done": true}}

For streamed requests Electron forwards the tokens to the renderer as they
arrive, so this side only needs to accumulate them for the conversation memory.
"""

import asyncio

from typing import Any, Callable, Dict, Optional

from agent import AgentCancelled, Generator


class GenerationError(RuntimeError):
    """Raised when the native chat process reports a failure."""


class BridgeGenerator(Generator):
    def __init__(self, send: Callable[[Dict[str, Any]], None],
                 label: str = 'on-device LLM',
                 timeout_s: float = 180.0):
        self._send = send
        self._label = label
        self.timeout_s = timeout_s
        self._next_request_id = 0
        self._pending: Dict[int, 'asyncio.Queue[Dict[str, Any]]'] = {}

    @property
    def label(self) -> str:
        return self._label

    def handle_reply(self, payload: Dict[str, Any]) -> None:
        """Route a ``generation`` message from Electron to its waiting request."""
        queue = self._pending.get(payload.get('request_id'))
        if queue is not None:
            queue.put_nowait(payload)

    def cancel_all(self) -> None:
        for queue in self._pending.values():
            queue.put_nowait({'cancelled': True})

    async def generate(self, prompt: str, purpose: str, max_tokens: int,
                       stream: bool = False,
                       on_token: Optional[Callable[[str], None]] = None) -> str:
        self._next_request_id += 1
        request_id = self._next_request_id
        queue: 'asyncio.Queue[Dict[str, Any]]' = asyncio.Queue()
        self._pending[request_id] = queue

        self._send({'generate': {
            'request_id': request_id,
            'prompt': prompt,
            'stream': bool(stream),
            'purpose': purpose,
            'max_tokens': max_tokens,
        }})

        chunks = []
        try:
            while True:
                message = await asyncio.wait_for(queue.get(), timeout=self.timeout_s)
                if message.get('cancelled'):
                    raise AgentCancelled()
                if message.get('error'):
                    raise GenerationError(str(message['error']))
                token = message.get('token')
                if token:
                    chunks.append(token)
                if message.get('done'):
                    return message.get('text') or ''.join(chunks)
        except asyncio.TimeoutError:
            raise GenerationError(
                f"No response from the language model after {self.timeout_s}s")
        finally:
            self._pending.pop(request_id, None)
