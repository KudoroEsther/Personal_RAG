from pathlib import Path


def test_repository_structure():
    root = Path(__file__).resolve().parents[1]
    assert (root / "src" / "rag_personal").exists()
    assert (root / "documents").exists()
    assert (root / "chroma_db").exists()
