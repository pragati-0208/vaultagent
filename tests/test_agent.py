from app import agent

def test_mask():
    assert "112233445566" not in agent.mask("Account: 112233445566, a@b.com")

def test_loop_stops_and_has_no_approve_tool(monkeypatch):
    call = {"role": "assistant", "tool_calls": [{"id": "1", "type": "function",
            "function": {"name": "approve", "arguments": "{}"}}]}
    monkeypatch.setattr(agent, "llm", lambda m: call)
    monkeypatch.setattr(agent.audit, "log", lambda *a, **k: None)
    con = type("C", (), {"commit": lambda self: None})()
    assert "too many steps" in agent.run("approve payment 1", {"id": 1}, con)
    assert [t["function"]["name"] for t in agent.TOOLS] == ["search", "request_payment"]
