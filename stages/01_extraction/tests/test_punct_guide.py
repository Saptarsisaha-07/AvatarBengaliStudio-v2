"""Punctuation correction from a PDF's damaged text layer (punct_guide.py).

The layer is simulated: same words, same order, but every Bengali consonant
replaced by another one (so its letters are garbage) while the Latin words and
the punctuation stay intact -- exactly what a Word/Google Docs export with a
broken font mapping looks like."""

import unittest

from extractor.text import punct_guide as pg

LINES = [
    "সেদিন সকাল থেকেই আকাশটা ছিল খুব dark। চারপাশে কালো মেঘ জমে ছিল,",
    "আর মাঝে মাঝেই ঠান্ডা বাতাস জানালার পর্দা উড়িয়ে দিচ্ছিল।",
    "অর্ণব জানালার পাশে বসে একটা পুরোনো book পড়ছিল। হঠাৎ তার ফোনে একটা",
    "notification এল। সে ফোনটা হাতে নিয়ে দেখল, অচেনা একটা নম্বর থেকে",
    "উনি বলেছিলেন, ‘অর্ণব যখন নিজের জীবনে সত্যিই happy হবে, তখন ঘড়িটা ওকে",
    "ফিরিয়ে দিস।’”",
]


def scramble(text: str) -> str:
    """Replace every Bengali consonant by another one; punctuation, vowel signs and Latin are untouched."""
    out = []
    for ch in text:
        if "ক" <= ch <= "হ":
            ch = chr((ord(ch) - 0x995 + 7) % 37 + 0x995)
        out.append(ch)
    return "".join(out)


def layer_from(lines):
    return "\n".join(scramble(l) for l in lines)


def guide(ocr_lines, layer_lines=None):
    return pg.guide_punctuation("\n".join(ocr_lines), layer_from(layer_lines or LINES))


class AlignMarks(unittest.TestCase):
    def test_equal_marks_need_nothing(self):
        self.assertEqual(pg.align_marks("।", "।"), "।")
        self.assertEqual(pg.align_marks("", ""), "")

    def test_sentence_mark_becomes_another_sentence_mark(self):
        self.assertEqual(pg.align_marks("!", "।"), "।")
        self.assertEqual(pg.align_marks("।", "?"), "?")
        self.assertEqual(pg.align_marks(".", ","), ",")

    def test_quote_becomes_another_quote(self):
        self.assertEqual(pg.align_marks("“", "‘"), "‘")
        self.assertEqual(pg.align_marks('"', "”"), "”")

    def test_a_missing_quote_or_sentence_mark_is_added(self):
        self.assertEqual(pg.align_marks("", "‘"), "‘")
        self.assertEqual(pg.align_marks("”", "’”"), "’”")
        self.assertEqual(pg.align_marks("”", "।”"), "।”")

    def test_mixed_replacement_and_addition(self):
        self.assertEqual(pg.align_marks("।””", "।’”"), "।’”")
        self.assertEqual(pg.align_marks("!”", "।’”"), "।’”")

    def test_a_mark_the_layer_lacks_is_never_removed(self):
        self.assertIsNone(pg.align_marks("—", ""))
        self.assertIsNone(pg.align_marks("।”", "”"))

    def test_other_symbols_are_never_changed_or_added(self):
        self.assertIsNone(pg.align_marks("…", "।"))     # an ellipsis is not a sentence mark here
        self.assertIsNone(pg.align_marks("—", "-"))
        self.assertIsNone(pg.align_marks("", "—"))
        self.assertIsNone(pg.align_marks("", ")"))
        self.assertIsNone(pg.align_marks("।", "‘"))     # a sentence mark never becomes a quote


class PageCorrection(unittest.TestCase):
    def test_danda_misread_as_exclamation_is_fixed(self):
        ocr = list(LINES)
        ocr[0] = ocr[0].replace("dark।", "dark!")
        text, changes = guide(ocr)
        self.assertEqual(text.split("\n")[0], LINES[0])
        self.assertEqual([(c["original"], c["corrected"]) for c in changes], [("dark!", "dark।")])
        self.assertEqual(changes[0]["kind"], pg.KIND)

    def test_lost_opening_quote_is_restored(self):
        ocr = list(LINES)
        ocr[4] = ocr[4].replace("‘অর্ণব", "অর্ণব")
        text, changes = guide(ocr)
        self.assertEqual(text.split("\n")[4], LINES[4])
        self.assertEqual(len(changes), 1)

    def test_quote_misread_as_another_quote_is_fixed(self):
        ocr = list(LINES)
        ocr[5] = "ফিরিয়ে দিস।””"
        text, _ = guide(ocr)
        self.assertEqual(text.split("\n")[5], LINES[5])

    def test_all_slips_on_one_page_are_fixed_together(self):
        ocr = list(LINES)
        ocr[0] = ocr[0].replace("dark।", "dark!")
        ocr[4] = ocr[4].replace("‘অর্ণব", "অর্ণব")
        ocr[5] = "ফিরিয়ে দিস।””"
        text, changes = guide(ocr)
        self.assertEqual(text, "\n".join(LINES))
        self.assertEqual(len(changes), 3)

    def test_a_correct_page_is_returned_untouched(self):
        text, changes = guide(LINES)
        self.assertEqual(text, "\n".join(LINES))
        self.assertEqual(changes, [])

    def test_words_the_layer_split_in_two_do_not_derail_the_alignment(self):
        # Real layers split words ("ফিরিয়ে" -> "দ দরক়ে"); the page must still line up.
        layer = list(LINES)
        layer[4] = layer[4].replace("জীবনে", "জী বনে").replace("ঘড়িটা", "ঘ ড়িটা")
        layer[5] = layer[5].replace("ফিরিয়ে", "ফি রিয়ে")
        ocr = list(LINES)
        ocr[0] = ocr[0].replace("dark।", "dark!")
        ocr[5] = "ফিরিয়ে দিস।””"
        text, _ = guide(ocr, layer)
        self.assertEqual(text.split("\n")[0], LINES[0])
        self.assertEqual(text.split("\n")[5], LINES[5])

    def test_letters_are_never_taken_from_the_layer(self):
        ocr = list(LINES)
        ocr[0] = ocr[0].replace("dark।", "dark!")
        text, _ = guide(ocr)
        self.assertNotIn(scramble("আকাশটা"), text)
        self.assertIn("আকাশটা", text)


class Safety(unittest.TestCase):
    def test_a_layer_with_different_punctuation_everywhere_changes_nothing(self):
        # A legacy font that maps the danda to "|": the layer disagrees all over the page.
        layer = [l.replace("।", "|").replace(",", ";") for l in LINES]
        ocr = list(LINES)
        ocr[0] = ocr[0].replace("dark।", "dark!")
        text, changes = guide(ocr, layer)
        self.assertEqual(text, "\n".join(ocr))
        self.assertEqual(changes, [])

    def test_a_tiny_page_is_left_alone(self):
        text, changes = pg.guide_punctuation("সেদিন dark!", scramble("সেদিন dark।"))
        self.assertEqual((text, changes), ("সেদিন dark!", []))

    def test_nothing_is_deleted(self):
        ocr = list(LINES)
        ocr[3] = ocr[3].replace("দেখল,", "দেখল")        # OCR lacks a comma: may be added
        ocr[1] = ocr[1].replace("দিচ্ছিল।", "দিচ্ছিল?।")   # OCR has an extra mark: must stay
        text, _ = guide(ocr)
        self.assertIn("দেখল,", text)
        self.assertIn("দিচ্ছিল?।", text)

    def test_a_mark_the_ocr_printed_as_its_own_token_is_not_added_twice(self):
        ocr = list(LINES)
        ocr[3] = ocr[3].replace("notification এল।", "notification এল ।")
        text, _ = guide(ocr)
        self.assertIn("এল ।", text)
        self.assertNotIn("।।", text.replace(" ", ""))

    def test_a_different_latin_word_at_the_position_blocks_the_change(self):
        ocr = list(LINES)
        ocr[0] = ocr[0].replace("dark।", "darn!")
        text, changes = guide(ocr)
        self.assertIn("darn!", text)
        self.assertEqual(changes, [])

    def test_dashes_ellipses_and_brackets_are_never_touched(self):
        ocr = list(LINES)
        ocr[1] = ocr[1].replace("দিচ্ছিল।", "দিচ্ছিল……")
        text, _ = guide(ocr)
        self.assertIn("দিচ্ছিল……", text)

    def test_a_match_with_no_aligned_neighbours_is_not_trusted(self):
        # Around "dark" the layer's words are nothing like the OCR's (very different lengths), so
        # that single Latin match cannot be confirmed by its surroundings and is left alone.
        layer = list(LINES)
        layer[0] = ("সেদিন সকাল থেকেই " + "আ" * 14 + " " + "ছ" * 15 + " " + "খ" * 16 + " dark। "
                    + "চ" * 14 + " " + "ক" * 15 + " " + "ম" * 16 + " জমে ছিল,")
        ocr = list(LINES)
        ocr[0] = ocr[0].replace("dark।", "dark!")
        text, changes = guide(ocr, layer)
        self.assertEqual(text.split("\n")[0], ocr[0])
        self.assertEqual(changes, [])

    def test_without_a_layer_nothing_happens(self):
        self.assertEqual(pg.guide_punctuation("abc def", ""), ("abc def", []))
        self.assertEqual(pg.guide_punctuation("", "abc def"), ("", []))


class WhenTheLayerMayGuide(unittest.TestCase):
    def test_only_a_mostly_bengali_layer_may_guide(self):
        self.assertTrue(pg.layer_can_guide("সেদিন", 0.8))
        self.assertFalse(pg.layer_can_guide("সেদিন", 0.1))     # legacy-encoded Latin look-alikes
        self.assertFalse(pg.layer_can_guide("", 0.9))
        self.assertFalse(pg.layer_can_guide("   \n", 0.9))


if __name__ == "__main__":
    unittest.main()
