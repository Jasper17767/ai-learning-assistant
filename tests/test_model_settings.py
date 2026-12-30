import io
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app import main, model
from test_guided_learning import project, post_turn, tutor


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "settings.sqlite3")
    for name in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "LEARNING_MYSQL_URL"):
        monkeypatch.delenv(name, raising=False)
    with TestClient(main.app) as client:
        headers = []
        for name in ("first-student", "second-student"):
            response = client.post("/api/auth/register", json={"username": name, "password": "test-password"})
            headers.append({"Authorization": "Bearer " + response.json()["data"]["token"]})
        yield client, *headers


def save_config(client, headers, provider, key="", selected_model=None):
    return client.put("/api/model-settings", headers=headers, json={
        "provider": provider, "model": selected_model or model.PROVIDERS[provider]["models"][0], "api_key": key,
    })


def test_model_settings_require_login_and_never_return_keys(accounts):
    client, first, second = accounts
    assert client.get("/api/model-settings").status_code == 401
    assert client.put("/api/model-settings", json={"provider": "qwen", "model": "qwen-plus"}).status_code == 401
    response = save_config(client, first, "qwen", "private-qwen-key")
    assert response.status_code == 200
    assert "private-qwen-key" not in response.text
    assert response.json()["data"]["provider"] == "qwen"
    first_settings = client.get("/api/model-settings", headers=first)
    assert "private-qwen-key" not in first_settings.text
    second_settings = client.get("/api/model-settings", headers=second).json()["data"]
    assert not any(provider["configured"] for provider in second_settings["providers"])
    assert save_config(client, second, "qwen").status_code == 422


def test_replace_key_and_switch_provider_preserve_each_key(accounts):
    client, first, _ = accounts
    assert save_config(client, first, "qwen", "old-qwen-key").status_code == 200
    assert save_config(client, first, "deepseek", "deepseek-key").status_code == 200
    assert save_config(client, first, "qwen", "new-qwen-key").status_code == 200
    assert save_config(client, first, "deepseek", selected_model="deepseek-reasoner").status_code == 200
    with main.db() as connection:
        uid = connection.execute("SELECT id FROM users WHERE name=?", ("first-student",)).fetchone()["id"]
        saved = main.items(connection, uid, "model_settings", 0)
    assert len(saved) == 1
    assert saved[0]["keys"] == {"qwen": "new-qwen-key", "deepseek": "deepseek-key"}
    assert saved[0]["model"] == "deepseek-reasoner"


def test_missing_invalid_key_and_provider_are_rejected(accounts):
    client, first, _ = accounts
    assert save_config(client, first, "qwen").status_code == 422
    assert save_config(client, first, "qwen", "key with spaces").status_code == 422
    assert save_config(client, first, "unknown", "key", "custom").status_code == 422
    assert save_config(client, first, "qwen", "valid-key", "invalid model").status_code == 422


def test_server_key_is_fallback_and_user_key_takes_precedence(accounts, monkeypatch):
    client, first, _ = accounts
    monkeypatch.setenv("DASHSCOPE_API_KEY", "server-qwen-key")
    assert save_config(client, first, "qwen").status_code == 200
    settings = client.get("/api/model-settings", headers=first).json()["data"]
    assert next(provider for provider in settings["providers"] if provider["id"] == "qwen")["source"] == "server"
    assert save_config(client, first, "qwen", "personal-qwen-key").status_code == 200
    config = model.resolve_config({"provider": "qwen", "keys": {"qwen": "personal-qwen-key"}})
    assert config["api_key"] == "personal-qwen-key"


def response_body(content="老师回复", usage=True):
    body = {"choices": [{"message": {"content": content}}]}
    if usage:
        body["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    return io.BytesIO(json.dumps(body).encode())


@pytest.mark.parametrize('status,code', [(401, 'model_authentication_failed'),
    (402, 'model_insufficient_balance'), (403, 'model_permission_denied')])
@pytest.mark.parametrize('mode', ['plain', 'stream', 'tools'])
def test_account_failures_are_actionable_and_sanitized(monkeypatch, status, code, mode):
    from urllib.error import HTTPError
    def fail(request, **options):
        raise HTTPError(request.full_url, status, 'private-upstream-body', {}, io.BytesIO(b'secret-key'))
    monkeypatch.setattr(model, 'urlopen', fail)
    with model.model_context({'keys': {'deepseek': 'secret-key'}}):
        with pytest.raises(model.ModelServiceError) as caught:
            if mode == 'tools':
                model.tool_completion([], [])
            else:
                list(model.completion('按格式返回', {}, streaming=mode == 'stream'))
        failure = caught.value.as_failure()
        assert failure['code'] == code and failure['http_status'] == status
        assert failure['retryable'] is False
        assert model.reply_metrics()['model_calls'] == 1
        assert 'secret-key' not in json.dumps(failure) and 'private-upstream-body' not in str(caught.value)


@pytest.mark.parametrize('status', [429, 503])
def test_transient_http_errors_keep_retry_semantics(monkeypatch, status):
    from urllib.error import HTTPError
    def fail(request, **options):
        raise HTTPError(request.full_url, status, 'temporary', {}, None)
    monkeypatch.setattr(model, 'urlopen', fail)
    with model.model_context({'keys': {'deepseek': 'secret-key'}}):
        with pytest.raises(HTTPError) as caught:
            list(model.completion('按格式返回', {}))
        assert caught.value.code == status


def test_truncated_json_is_rejected_even_when_prefix_is_valid(monkeypatch):
    def respond(*args, **kwargs):
        return io.BytesIO(json.dumps({'choices': [{'finish_reason': 'length',
            'message': {'content': '{"valid": true}'}}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}}).encode())
    monkeypatch.setattr(model, 'urlopen', respond)
    with model.model_context({'keys': {'deepseek': 'test-key'}}):
        with pytest.raises(model.ModelOutputTruncated, match='max_tokens=42'):
            list(model.completion('按格式返回', {}, max_tokens=42, json_output=True))
        assert model.reply_metrics()['total_tokens'] == 15


def test_stream_length_finish_is_not_success(monkeypatch):
    chunks = [dict(choices=[dict(delta={'content': 'partial'}, finish_reason=None)]),
              dict(choices=[dict(delta={}, finish_reason='length')])]
    stream = b''.join(b'data: ' + json.dumps(row).encode() + b'\n\n' for row in chunks) + b'data: [DONE]\n\n'
    monkeypatch.setattr(model, 'urlopen', lambda *args, **kwargs: io.BytesIO(stream))
    with model.model_context({'keys': {'deepseek': 'test-key'}}):
        with pytest.raises(model.ModelOutputTruncated):
            list(model.completion('按格式返回', {}, streaming=True))


def test_provider_payloads_and_multiple_call_usage(monkeypatch):
    requests = []
    def respond(request, **options):
        requests.append(request)
        return response_body()
    monkeypatch.setattr(model, "urlopen", respond)
    with model.model_context({"provider": "qwen", "model": "qwen-plus", "keys": {"qwen": "qwen-key"}}):
        for _ in range(2):
            assert "".join(model.completion("讲解", {}, json_output=True)) == "老师回复"
        metrics = model.reply_metrics()
    assert metrics["total_tokens"] == 30 and metrics["model_calls"] == 2
    assert metrics["prompt_tokens"] == 20 and metrics["completion_tokens"] == 10
    assert metrics["duration_ms"] >= 0
    assert requests[0].full_url == model.PROVIDERS["qwen"]["url"]
    payload = json.loads(requests[0].data)
    assert payload["enable_thinking"] is False and "thinking" not in payload
    assert payload["response_format"] == {"type": "json_object"}
    assert requests[0].get_header("Authorization") == "Bearer qwen-key"
    with model.model_context({"provider": "deepseek", "model": "deepseek-reasoner", "keys": {"deepseek": "deepseek-key"}}):
        list(model.completion("讲解", {}))
    assert "enable_thinking" not in json.loads(requests[-1].data)
    assert "thinking" not in json.loads(requests[-1].data)
    assert model.reply_metrics() is None


def test_tool_calls_use_account_model_and_report_actual_usage(monkeypatch):
    requests = []
    def respond(request, **options):
        requests.append(request)
        return io.BytesIO(json.dumps({"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant",
            "content": "", "tool_calls": [{"id": "call1", "type": "function",
                "function": {"name": "search_web", "arguments": '{"query":"pytorch tutorial"}'}}]}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}}).encode())
    monkeypatch.setattr(model, "urlopen", respond)
    with model.model_context({"provider": "deepseek", "model": "deepseek-flash", "keys": {"deepseek": "private-test-key"}}):
        result = model.tool_completion([{"role": "user", "content": "寻找教学资料"}], [{"type": "function", "function": {"name": "search_web"}}])
        assert result["tool_calls"][0]["function"]["name"] == "search_web"
        metrics = model.reply_metrics()
        assert metrics["total_tokens"] == 28 and metrics["model_calls"] == 1
        assert "private-test-key" not in json.dumps(metrics)
    payload = json.loads(requests[0].data)
    assert payload["model"] == "deepseek-flash" and payload["parallel_tool_calls"] is False
    assert payload["thinking"] == {"type": "disabled"}


def test_stream_usage_chunk_without_choices_is_counted(monkeypatch):
    chunks = [
        {"choices": [{"delta": {"reasoning_content": "内部推理"}}]},
        {"choices": [{"delta": {"content": "你好"}}]},
        {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 7, "total_tokens": 11}},
    ]
    stream = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks) + b"data: [DONE]\n\n"
    monkeypatch.setattr(model, "urlopen", lambda *args, **kwargs: io.BytesIO(stream))
    with model.model_context({"keys": {"deepseek": "test-key"}}):
        assert "".join(model.completion("test", {}, streaming=True)) == "你好"
        assert model.reply_metrics()["total_tokens"] == 11


def test_missing_usage_is_unknown_and_offline_is_zero(monkeypatch):
    monkeypatch.setattr(model, "urlopen", lambda *args, **kwargs: response_body(usage=False))
    with model.model_context({"keys": {"deepseek": "test-key"}}):
        assert model.reply_metrics()["total_tokens"] == 0
        list(model.completion("test", {}))
        assert model.reply_metrics()["total_tokens"] is None
        assert model.reply_metrics()["usage_complete"] is False


def test_concurrent_accounts_use_own_provider_key_and_persist_metrics(accounts, monkeypatch):
    client, first, second = accounts
    save_config(client, first, "qwen", "first-private-key")
    save_config(client, second, "deepseek", "second-private-key")
    sessions = []
    for headers in (first, second):
        cid = client.post("/api/courses", headers=headers, json={"content": "课程"}).json()["data"]["id"]
        sid = client.post("/api/sessions", headers=headers, json={"course_id": cid, "content": "对话"}).json()["data"]["id"]
        sessions.append(sid)
    def respond(request, **kwargs):
        return response_body(request.get_header("Authorization"))
    def dialogue(result, request):
        return "".join(main.completion("test", {})) + "".join(main.completion("test", {}))
    monkeypatch.setattr(model, "urlopen", respond)
    monkeypatch.setattr(main, "dialogue", dialogue)
    def send_turn(pair):
        sid, headers = pair
        response = client.post(f"/api/sessions/{sid}/messages", headers=headers, json={"content": "你好", "mode": "open"})
        assert response.status_code == 200
        return response.json()["data"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(send_turn, zip(sessions, (first, second))))
    for result, provider, key, sid, headers in zip(results, ("qwen", "deepseek"), ("first-private-key", "second-private-key"), sessions, (first, second)):
        assert result["content"] == ("Bearer " + key) * 2
        assert result["metrics"]["provider"] == provider
        assert result["metrics"]["total_tokens"] == 30
        saved = client.get(f"/api/sessions/{sid}/messages", headers=headers).json()["data"][-1]
        assert saved["metrics"] == result["metrics"]
    streamed = client.post(f"/api/sessions/{sessions[0]}/messages/stream", headers=first, json={"content": "再问一次", "mode": "open"})
    assert streamed.status_code == 200
    assert '"total_tokens": 30' in streamed.text


def test_guided_turn_aggregates_calls_and_idempotent_retry_keeps_metrics(project, monkeypatch):
    client, headers, _, call, _, sid, state, _ = project
    save_config(client, headers, "qwen", "guided-key")
    teacher = tutor()
    def respond(request, **kwargs):
        payload = json.loads(request.data)
        instruction = payload["messages"][0]["content"]
        context = json.loads(payload["messages"][1]["content"])
        return response_body("".join(teacher(instruction, context)))
    monkeypatch.setattr(model, "urlopen", respond)
    result = post_turn(call, sid, state, "输入图像，输出类别，需要独立数据来评价分类模型。", "metric-turn-0001")
    turn = result["turns"][-1]
    assert turn["status"] == "done"
    assert turn["metrics"]["model_calls"] >= 2
    assert turn["metrics"]["total_tokens"] == 15 * turn["metrics"]["model_calls"]
    assert turn["metrics"]["provider"] == "qwen"
    retry = post_turn(call, sid, state, "输入图像，输出类别，需要独立数据来评价分类模型。", "metric-turn-0001")
    assert retry["turns"][-1]["metrics"] == turn["metrics"]
