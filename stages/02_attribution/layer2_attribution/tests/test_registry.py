from layer2_attribution.registry import CharacterRegistry


def test_empty_registry_prompt_fragment():
    reg = CharacterRegistry()
    assert "none yet" in reg.prompt_fragment()
    assert reg.known_names() == []


def test_register_adds_new_character():
    reg = CharacterRegistry()
    reg.register("রাম")
    assert reg.known_names() == ["রাম"]
    assert reg.is_known("রাম")


def test_register_ignores_narrator():
    reg = CharacterRegistry()
    reg.register("narrator")
    assert reg.known_names() == []
    assert reg.is_known("narrator")  # narrator is always "known"


def test_register_preserves_first_appearance_order():
    reg = CharacterRegistry()
    reg.register("সীতা")
    reg.register("রাম")
    reg.register("সীতা")  # duplicate -- should not move or duplicate
    assert reg.known_names() == ["সীতা", "রাম"]


def test_register_many():
    reg = CharacterRegistry()
    reg.register_many(["রাম", "সীতা", "রাম", "narrator"])
    assert reg.known_names() == ["রাম", "সীতা"]


def test_prompt_fragment_lists_known_characters():
    reg = CharacterRegistry()
    reg.register_many(["রাম", "সীতা"])
    fragment = reg.prompt_fragment()
    assert "রাম" in fragment
    assert "সীতা" in fragment


def test_unknown_character_is_not_known():
    reg = CharacterRegistry()
    reg.register("রাম")
    assert not reg.is_known("অন্য কেউ")


def test_prompt_fragment_caps_huge_character_lists_while_preserving_all_known_names():
    reg = CharacterRegistry()
    for i in range(25):
        reg.register(f"চরিত্র{i}")
    # Make character 0 frequent
    for _ in range(5):
        reg.register("চরিত্র0")

    frag = reg.prompt_fragment(max_names=6)
    assert len(reg.known_names()) == 25
    assert "চরিত্র0" in frag      # frequent speaker retained
    assert "চরিত্র24" in frag     # recent speaker retained
    assert frag.count("চরিত্র") == 6
