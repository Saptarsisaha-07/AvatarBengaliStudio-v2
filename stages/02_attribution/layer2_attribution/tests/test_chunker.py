from layer2_attribution.chunker import chunk_text, split_into_paragraphs, split_long_paragraph


def test_splits_into_paragraphs():
    text = "প্রথম অনুচ্ছেদ।\n\nদ্বিতীয় অনুচ্ছেদ।\n\nতৃতীয় অনুচ্ছেদ।"
    paras = split_into_paragraphs(text)
    assert paras == ["প্রথম অনুচ্ছেদ।", "দ্বিতীয় অনুচ্ছেদ।", "তৃতীয় অনুচ্ছেদ।"]


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_short_text_is_one_chunk():
    text = "একটি ছোট গল্প।\n\nএইটুকুই।"
    chunks = chunk_text(text, max_chars=900)
    assert len(chunks) == 1
    assert "ছোট গল্প" in chunks[0]
    assert "এইটুকুই" in chunks[0]


def test_groups_multiple_short_paragraphs_into_one_chunk():
    paras = ["অনুচ্ছেদ এক।"] * 5
    text = "\n\n".join(paras)
    chunks = chunk_text(text, max_chars=900)
    assert len(chunks) == 1


def test_splits_into_multiple_chunks_when_exceeding_max_chars():
    long_para = "এটি একটি বাক্য। " * 20  # long enough to force multiple chunks
    text = "\n\n".join([long_para] * 5)
    chunks = chunk_text(text, max_chars=200)
    assert len(chunks) > 1
    # No chunk should exceed max_chars by a large margin
    for c in chunks:
        assert len(c) <= 250  # small slack for the fallback sentence-splitter


def test_does_not_split_mid_paragraph_when_it_fits():
    para_a = "এটি প্রথম প্যারাগ্রাফ।"
    para_b = "এটি দ্বিতীয় প্যারাগ্রাফ।"
    text = f"{para_a}\n\n{para_b}"
    chunks = chunk_text(text, max_chars=900)
    assert len(chunks) == 1
    assert para_a in chunks[0]
    assert para_b in chunks[0]


def test_split_long_paragraph_respects_sentence_boundaries():
    para = "প্রথম বাক্য। দ্বিতীয় বাক্য। তৃতীয় বাক্য।"
    parts = split_long_paragraph(para, max_chars=15)
    # Every part should end at a sentence boundary (with the ended punctuation)
    for part in parts:
        assert part.strip().endswith("।") or part == parts[-1]
    # Rejoining should reproduce all three sentences without losing content
    rejoined = " ".join(parts)
    assert "প্রথম বাক্য" in rejoined
    assert "দ্বিতীয় বাক্য" in rejoined
    assert "তৃতীয় বাক্য" in rejoined
