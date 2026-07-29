"""Regression tests for the improvements in this refactor."""
import asyncio
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from langchain_core.documents import Document

from smart_llm_loader.document_loader import SmartLLMLoader
from smart_llm_loader.llm import ImageProcessor, LLMProcessing
from smart_llm_loader.schema import Chunk, OCRResponse
from smart_llm_loader.utils import is_pdf, save_output_file


@pytest.fixture(autouse=True)
def mock_llm_validation(mocker):
    mocker.patch('smart_llm_loader.llm.validate_environment', return_value={"keys_in_environment": True})
    mocker.patch('smart_llm_loader.llm.supports_vision', return_value=True)
    mocker.patch('smart_llm_loader.llm.check_valid_key', return_value=True)


@pytest.fixture
def sample_pdf_path(tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%EOF")
    return pdf_path


def test_chunk_content_accepts_none():
    """Regression: error-fallback returns content=None; schema must accept it."""
    chunk = Chunk(content=None, theme=None)
    assert chunk.content is None

    parsed = OCRResponse.model_validate({"markdown_chunks": [{"content": None, "theme": None}]})
    assert parsed.markdown_chunks[0].content is None


def test_serialize_response_drops_none_content_even_with_theme():
    """Regression: previous `and` filter left None-content docs when theme was set."""
    results = [
        {
            "markdown_chunks": [
                {"content": None, "theme": "Themed but empty"},
                {"content": "Kept", "theme": None},
            ]
        }
    ]
    docs = LLMProcessing.serialize_response(results, file_path="doc.pdf")
    assert len(docs) == 1
    assert docs[0].page_content == "Kept"


def test_serialize_response_source_is_str():
    """Regression: source metadata must be a str (JSON serializable)."""
    docs = LLMProcessing.serialize_response(
        [{"markdown_chunks": [{"content": "x", "theme": None}]}],
        file_path=Path("/tmp/doc.pdf"),
    )
    assert isinstance(docs[0].metadata["source"], str)


def test_invalid_chunk_strategy_raises_at_init(sample_pdf_path):
    with pytest.raises(ValueError, match="Invalid chunk_strategy"):
        SmartLLMLoader(file_path=sample_pdf_path, chunk_strategy="nonsense")


def test_is_pdf_accepts_standard_octet_stream():
    resp = Mock(spec=requests.Response)
    resp.headers = {"Content-Type": "application/octet-stream"}
    assert is_pdf("http://example.com/file", resp)


def test_is_pdf_handles_content_type_parameters():
    """A charset parameter should not defeat the check."""
    resp = Mock(spec=requests.Response)
    resp.headers = {"Content-Type": "application/pdf; charset=binary"}
    assert is_pdf("http://example.com/file", resp)


def test_is_pdf_rejects_html():
    resp = Mock(spec=requests.Response)
    resp.headers = {"Content-Type": "text/html"}
    assert not is_pdf("http://example.com/file", resp)


def test_url_get_uses_timeout(mocker, sample_pdf_path):
    """Regression: requests.get must be called with a timeout to prevent hangs."""
    mock_response = Mock()
    mock_response.content = b"%PDF-1.4\n%EOF"
    mock_response.headers = {"Content-Type": "application/pdf"}
    mock_response.raise_for_status = Mock()

    get_mock = mocker.patch('requests.get', return_value=mock_response)

    SmartLLMLoader(url="http://example.com/test.pdf")

    _, kwargs = get_mock.call_args
    assert "timeout" in kwargs
    assert kwargs["timeout"] > 0


def test_save_output_file_creates_nested_dirs(tmp_path):
    """Regression: mkdir(exist_ok=True) alone fails on nested paths."""
    nested = tmp_path / "a" / "b" / "c"
    docs = [Document(page_content="hi", metadata={"source": "s.pdf", "page": 0})]

    save_output_file(docs, nested)

    assert nested.is_dir()
    assert any(nested.iterdir())


def test_save_output_file_accepts_str(tmp_path):
    """Regression: callers may pass a str for output_dir."""
    docs = [Document(page_content="hi", metadata={"source": "s.pdf", "page": 0})]
    save_output_file(docs, str(tmp_path / "out"))
    assert (tmp_path / "out").is_dir()


def test_pdf_to_images_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ImageProcessor.pdf_to_images(tmp_path / "does-not-exist.pdf")


def test_process_document_with_llm_in_running_loop_raises(sample_pdf_path):
    """Regression: asyncio.run inside a running loop crashes with a cryptic error."""
    loader = SmartLLMLoader(file_path=sample_pdf_path)

    async def run():
        loader.llm_processor.process_document_with_llm(sample_pdf_path)

    with pytest.raises(RuntimeError, match="running event loop"):
        asyncio.run(run())


def test_validate_api_key_can_be_skipped(mocker):
    """New opt-out flag should skip the network round-trip."""
    check_mock = mocker.patch('smart_llm_loader.llm.check_valid_key')
    LLMProcessing(model="gemini/gemini-2.0-flash", validate_api_key=False)
    check_mock.assert_not_called()


def test_url_without_filename_gets_pdf_suffix(mocker, tmp_path):
    """Regression: URLs ending in '/' must not produce a filename without .pdf."""
    mock_response = Mock()
    mock_response.content = b"%PDF-1.4\n%EOF"
    mock_response.headers = {"Content-Type": "application/pdf"}
    mock_response.raise_for_status = Mock()
    mocker.patch('requests.get', return_value=mock_response)

    output_dir = tmp_path / "downloads"
    SmartLLMLoader(url="http://example.com/", save_output=True, output_dir=output_dir)

    files = list(output_dir.iterdir())
    assert files, "expected a copied output file"
    assert all(str(f).endswith(".pdf") for f in files)
