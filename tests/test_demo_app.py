"""Render the Streamlit page offline: synthetic dataset, no model call (Ask is not pressed)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "apps" / "demo.py"
CONFIG = """\
name: demo_synthetic
dataset: {name: synthetic}
cache_dir: null
top_k: 2
retrievers:
  - {type: bm25, name: bm25}
  - {type: dense, name: hashing, embedder: hashing, params: {dim: 64}}
generators:
  - {name: local, provider: vllm, model: m, base_url: "http://127.0.0.1:9/v1"}
"""


def test_page_renders_pickers_and_examples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "demo_synthetic.yaml").write_text(CONFIG, encoding="utf-8")
    monkeypatch.setenv("RAG_LAB_DEMO_CONFIGS", str(tmp_path))
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "rag-lab demo"
    assert [s.label for s in at.sidebar.selectbox] == ["Config", "Retriever", "Generator"]
    assert at.sidebar.selectbox[1].options == ["bm25", "hashing"]
    examples = at.selectbox[0].options
    assert examples[0] == "(type your own)"
    assert "Why do index funds have low fees?" in examples

    at.sidebar.radio[0].set_value("agent").run()
    assert not at.exception
    assert [s.label for s in at.sidebar.slider] == ["Sub-queries", "Retrieve-read rounds"]
