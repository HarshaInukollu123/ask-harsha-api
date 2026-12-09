from app.knowledge import load_chunks


def test_chunks_load_with_context():
    chunks = load_chunks()
    assert len(chunks) >= 30
    for c in chunks:
        assert c.heading and c.text and c.title
        assert c.embed_text.startswith(f"{c.title} - {c.heading}")


def test_chunk_ids_are_unique():
    ids = [c.id for c in load_chunks()]
    assert len(ids) == len(set(ids))


def test_known_facts_are_findable():
    text = " ".join(c.text for c in load_chunks())
    assert "Plainsboro" in text
    assert "University of Central Missouri" in text


def test_long_sections_are_split():
    assert all(len(c.text) <= 1200 for c in load_chunks(max_chars=1200))


def test_private_details_are_not_in_knowledge():
    text = " ".join(c.text for c in load_chunks()).lower()
    assert "8167699560" not in text
    assert "phone" not in text
