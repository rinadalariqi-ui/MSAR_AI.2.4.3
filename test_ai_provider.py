from ai_provider import ask_masar, provider_status


def test_provider_falls_back_without_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert provider_status() == "local"
    assert ask_masar("مرحبا", profile={}, matches=[], catalog=[]) is None


def test_ollama_provider_generates_reply_without_api_key(monkeypatch):
    import io
    import json
    import ai_provider

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(ai_provider, "ollama_status", lambda: (True, "qwen2.5:3b"))

    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({"message": {"content": "مرحباً! كيف أساعدك في اختيار المنحة؟"}}).encode()

    monkeypatch.setattr(ai_provider, "urlopen", lambda *args, **kwargs: FakeResponse())
    assert ai_provider.provider_status() == "ollama"
    answer = ai_provider.ask_masar("مرحبا", profile={}, matches=[], catalog=[])
    assert "كيف أساعدك" in answer


def test_ollama_status_is_false_when_service_unavailable(monkeypatch):
    import ai_provider
    monkeypatch.setattr(ai_provider, "urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("offline")))
    available, model = ai_provider.ollama_status()
    assert available is False
    assert model == "qwen2.5:3b"


def test_groq_cloud_provider_generates_reply_without_local_ollama(monkeypatch):
    import json
    import ai_provider

    monkeypatch.setenv("GROQ_API_KEY", "test-owner-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": "مرحباً، يمكنني مساعدتك في اختيار المنحة."}}]}).encode()

    captured = {}
    def fake_urlopen(request, **kwargs):
        captured["url"] = request.full_url
        captured["auth"] = request.get_header("Authorization")
        return FakeResponse()

    monkeypatch.setattr(ai_provider, "urlopen", fake_urlopen)
    assert ai_provider.provider_status() == "groq"
    answer = ai_provider.ask_masar("مرحبا", profile={}, matches=[], catalog=[])
    assert "اختيار المنحة" in answer
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["auth"] == "Bearer test-owner-key"


def test_arabic_question_retrieval_prefers_relevant_scholarship():
    from ai_provider import _select_relevant_scholarships

    catalog = [
        {"scholarship_id": "a", "scholarship_name": "Engineering Excellence", "country": "Germany", "eligible_majors": ["Engineering"]},
        {"scholarship_id": "b", "scholarship_name": "Medical Research Award", "country": "United Kingdom", "eligible_majors": ["Medicine"]},
    ]
    selected = _select_relevant_scholarships("اشتي منحة للطب في بريطانيا", [], catalog)
    assert selected[0]["scholarship_id"] == "b"


def test_followup_history_is_included_in_provider_request(monkeypatch):
    import json
    import ai_provider

    monkeypatch.setenv("GROQ_API_KEY", "test-owner-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": "تفصيل مناسب للسياق السابق."}}]}).encode()

    def fake_urlopen(request, **kwargs):
        captured["payload"] = json.loads(request.data.decode())
        return FakeResponse()

    monkeypatch.setattr(ai_provider, "urlopen", fake_urlopen)
    answer = ai_provider.ask_masar(
        "وماذا عن المستندات؟", profile={}, matches=[], catalog=[],
        history=[{"role": "user", "content": "أبحث عن منحة ماجستير"},
                 {"role": "assistant", "content": "ما الدولة التي تفضلها؟"}],
    )
    assert answer == "تفصيل مناسب للسياق السابق."
    roles = [message["role"] for message in captured["payload"]["messages"]]
    assert roles[-3:] == ["user", "assistant", "user"]
    assert "أبحث عن منحة ماجستير" in captured["payload"]["messages"][-3]["content"]
