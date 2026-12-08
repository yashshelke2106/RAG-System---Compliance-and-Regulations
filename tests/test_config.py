from src.rag.config import _load_dotenv, _parse_value


def test_inline_comments_and_quotes():
    assert _parse_value("auto                    # auto | anthropic") == "auto"
    assert _parse_value("   # empty -> in-process fallbacks") == ""
    assert _parse_value("900") == "900"
    assert _parse_value('"secret#with#hashes"') == "secret#with#hashes"
    assert _parse_value("sk-abc#def") == "sk-abc#def"          # '#' inside a token is kept


def test_env_example_parses_cleanly(tmp_path, monkeypatch):
    from src.rag.config import ROOT
    for line in (ROOT / ".env.example").read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            monkeypatch.delenv(line.split("=")[0].strip(), raising=False)
    _load_dotenv(ROOT / ".env.example")
    import os
    assert os.environ["LLM_BACKEND"] == "auto" and os.environ["REDIS_URL"] == ""
    assert os.environ["CHUNK_SIZE"] if "CHUNK_SIZE" in os.environ else True
    assert "#" not in os.environ["STORE_BACKEND"]
