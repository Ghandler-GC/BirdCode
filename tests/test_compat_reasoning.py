import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage

from birdcode.config import ProviderConfig
from birdcode.langgraph_runtime.models import create_langchain_chat_model
from birdcode.langgraph_runtime.streaming import _StreamTranslator, _append_ai_message, _assistant_message
from birdcode.conversation import ConversationManager
from birdcode.tools.base import ThinkingDelta


def model():
    return create_langchain_chat_model(ProviderConfig(name='test', protocol='openai-compat',
        base_url='https://provider.example/v1', model='vendor-chat', api_key='test'))


def test_stream_reasoning_survives_tool_roundtrip_and_restore():
    chat = model()
    chunks = []
    for text in ('think ', 'carefully'):
        chunk = chat._convert_chunk_to_generation_chunk(
            {'choices': [{'delta': {'reasoning_content': text}}]}, AIMessageChunk, None)
        chunks.append(chunk.message)
    merged = chunks[0] + chunks[1]
    conv = ConversationManager()
    _append_ai_message(conv, merged)
    assert conv.history[0].thinking_blocks[0].thinking == 'think carefully'
    restored = _assistant_message(conv.history[0])
    payload = chat._get_request_payload([HumanMessage(content='hi'), restored])
    assert payload['messages'][1]['reasoning_content'] == 'think carefully'
    assert payload['messages'][1]['content'] in ('', None)
    translator = _StreamTranslator()
    events = translator._content_events(chunks[0])
    assert any(isinstance(e, ThinkingDelta) and e.text == 'think ' for e in events)


def test_nonstream_reasoning_is_preserved():
    chat = model()
    result = chat._create_chat_result({'choices': [{'message': {'role': 'assistant',
        'content': 'answer', 'reasoning_content': 'check facts'}, 'finish_reason': 'stop'}]})
    payload = chat._get_request_payload([result.generations[0].message])
    assert payload['messages'][0]['reasoning_content'] == 'check facts'


def test_compat_thinking_and_max_effort_are_sent_in_request_body():
    chat = create_langchain_chat_model(ProviderConfig(name='deepseek', protocol='openai-compat',
        base_url='https://provider.example/v1', model='deepseek', api_key='test',
        thinking=True, reasoning_effort='max'))
    payload = chat._get_request_payload([HumanMessage(content='hi')])
    assert payload['extra_body'] == {'thinking': {'type': 'enabled'}, 'reasoning_effort': 'max'}

