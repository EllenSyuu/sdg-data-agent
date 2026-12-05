"""A chat client that replays a script, so agent runs can be tested offline.

It goes through Agent Framework's real function-invocation layer: the agent
receives a tool call, executes our tool, and sends the result back.
"""

from __future__ import annotations

from agent_framework import BaseChatClient, ChatResponse, Content, FunctionInvocationLayer, Message


class ScriptedClient(FunctionInvocationLayer, BaseChatClient):
    def __init__(self, steps):
        """``steps``: list of ("call", tool_name, args) or ("say", text_or_callable).

        A callable receives the tool output seen so far and returns the final text.
        """
        super().__init__()
        self.steps = list(steps)
        self.requests: list[list[Message]] = []

    async def _respond(self, messages):
        self.requests.append(list(messages))
        kind, *rest = self.steps.pop(0)
        if kind == "call":
            name, args = rest
            content = Content.from_function_call(call_id=f"c{len(self.requests)}", name=name, arguments=args)
        else:
            (text,) = rest
            if callable(text):
                seen = "\n".join(
                    str(c.result) for m in messages for c in (m.contents or [])
                    if getattr(c, "type", None) == "function_result"
                )
                text = text(seen)
            content = Content.from_text(text)
        return ChatResponse(messages=[Message("assistant", [content])])

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        if stream:
            raise NotImplementedError("scripted client does not stream")
        return self._respond(messages)
