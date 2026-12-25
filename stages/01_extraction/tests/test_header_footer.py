"""Running header/footer detection and the one-time spoken intro. Titles and
author names here are INVENTED (the module must work for any book); the
shapes -- page number on either side of the title, an author credit on one
page and an anthology title on the next, OCR variants, stray letters where a
page number was misread -- are the ones seen in real scanned books."""

import unittest

from extractor.text import header_footer as hf

BODY_A = "সকালবেলা নদীর ধারে গিয়ে দেখি জল বেড়ে উঠেছে অনেকখানি।\nমাঝি বললে, আজ আর নৌকা ছাড়া যাবে না বাবু, ঝড় আসছে।"
BODY_B = "বিকেলের দিকে আকাশ কালো হয়ে এল চারদিক থেকে ধীরে ধীরে।\nসবাই ঘরে ফিরে দরজা বন্ধ করে বসে রইল চুপচাপ।"
BODY_C = "রাত গভীর হলে বৃষ্টি নামল ঝমঝম করে সারা গ্রাম জুড়ে।\nভোরের আলো ফুটতেই সব শান্ত হয়ে গেল আবার আগের মতো।"


def page(header, body, footer):
    parts = ([header] if header else []) + [body] + ([footer] if footer else [])
    return "\n".join(parts)


class StoryWithTitleAndAuthor(unittest.TestCase):
    def pages(self):
        # Odd pages carry the author credit, even pages the anthology title --
        # the alternating footer convention of the old books this was built for.
        return [
            page("২ নীল নদী", BODY_A, "অমিত সেনের"),
            page("নীল নদী ৩", BODY_B, "৩ বাংলা গল্প সংকলন"),
            page("৪ নীল নদী", BODY_C, "অমিত সেনের ৪"),
            page("নীল নদী ৫", BODY_A, "বাংলা গল্প সংকলন ৫"),
        ]

    def test_intro_is_title_then_author(self):
        _, intro, info = hf.process_document(self.pages())
        self.assertEqual(intro, "নীল নদী। লেখক অমিত সেন।")
        self.assertEqual(info["title"], "নীল নদী")
        self.assertEqual(info["author"], "অমিত সেন")

    def test_furniture_is_stripped_and_story_text_survives(self):
        cleaned, _, _ = hf.process_document(self.pages())
        joined = "\n".join(cleaned)
        for furniture in ("নীল নদী", "অমিত সেনের", "বাংলা গল্প সংকলন"):
            self.assertNotIn(furniture, joined)
        for body in (BODY_A, BODY_B, BODY_C):
            self.assertIn(body, joined)

    def test_stray_letters_next_to_the_name_are_trimmed(self):
        pages = [
            page("২ নীল নদী", BODY_A, "গু অমিত সেনের ও"),
            page("নীল নদী ৩", BODY_B, "অমিত সেনের"),
        ]
        _, intro, _ = hf.process_document(pages)
        self.assertEqual(intro, "নীল নদী। লেখক অমিত সেন।")


class KnownLimit(unittest.TestCase):
    def test_one_off_anthology_footer_on_a_short_excerpt_is_left_alone(self):
        # Documented design choice: only a byline may be trusted from ONE page;
        # any other footer needs to recur (>= 2 pages) before it is stripped,
        # because stripping on thinner evidence risks deleting real story text.
        pages = [page(None, BODY_A, "অমিত সেনের"), page(None, BODY_B, "৩ বাংলা গল্প সংকলন ৩")]
        cleaned, intro, _ = hf.process_document(pages)
        self.assertEqual(intro, "লেখক অমিত সেন।")
        self.assertNotIn("অমিত সেনের", cleaned[0])
        self.assertIn("বাংলা গল্প সংকলন", cleaned[1])


class BulletFlankedFooter(unittest.TestCase):
    def test_footer_between_two_bullet_marks_is_stripped_even_when_it_occurs_once(self):
        pages = [
            page(None, BODY_A, "● অমিত সেনের ●"),
            page(None, BODY_B, "© বাংলা গল্প সংকলন …"),
        ]
        cleaned, intro, _ = hf.process_document(pages)
        self.assertEqual(intro, "লেখক অমিত সেন।")
        joined = "\n".join(cleaned)
        self.assertNotIn("সংকলন", joined)
        self.assertIn(BODY_B, joined)

    def test_one_flanking_mark_is_not_enough(self):
        pages = [page(None, BODY_A, "অমিত সেনের"), page(None, BODY_B, "সে চলে গেল …")]
        cleaned, _, _ = hf.process_document(pages)
        self.assertIn("সে চলে গেল …", cleaned[1])

    def test_scene_break_line_is_not_a_footer(self):
        pages = [page(None, BODY_A, "অমিত সেনের"), page(None, BODY_B, "* * *")]
        cleaned, _, _ = hf.process_document(pages)
        self.assertIn("* * *", cleaned[1])

    def test_single_page_never_triggers(self):
        cleaned, intro, _ = hf.process_document([page(None, BODY_A, "© বাংলা গল্প সংকলন …")])
        self.assertEqual(intro, "")
        self.assertIn("সংকলন", cleaned[0])


class OptionalParts(unittest.TestCase):
    def test_title_only(self):
        pages = [page("২ নীল নদী", BODY_A, None), page("নীল নদী ৩", BODY_B, None)]
        cleaned, intro, _ = hf.process_document(pages)
        self.assertEqual(intro, "নীল নদী।")
        self.assertNotIn("নীল নদী", "\n".join(cleaned))

    def test_author_only(self):
        pages = [page(None, BODY_A, "অমিত সেনের"), page(None, BODY_B, "অমিত সেনের ৩")]
        _, intro, _ = hf.process_document(pages)
        self.assertEqual(intro, "লেখক অমিত সেন।")

    def test_neither_means_no_intro_and_no_change(self):
        pages = [BODY_A, BODY_B, BODY_C]
        cleaned, intro, _ = hf.process_document(pages)
        self.assertEqual(intro, "")
        self.assertEqual(cleaned, pages)

    def test_single_page_never_triggers(self):
        one = [page("২ নীল নদী", BODY_A, "অমিত সেনের")]
        cleaned, intro, _ = hf.process_document(one)
        self.assertEqual(intro, "")
        self.assertEqual(cleaned, one)

    def test_empty_document(self):
        self.assertEqual(hf.process_document([]), ([], "", hf.process_document([])[2]))


class TitleReading(unittest.TestCase):
    def test_conflicting_readings_are_settled_by_ocr_confidence(self):
        pages = [page("৪ রণরজিণী", BODY_A, None), page("রণরঙ্গিণী ৫", BODY_B, None)]
        # Without confidences the longer reading wins the tie ...
        self.assertEqual(hf.process_document(pages)[1], "রণরঙ্গিণী।")
        # ... but Tesseract's confidence outranks length.
        confs = [(91.0, 80.0), (62.0, 80.0)]
        self.assertEqual(hf.process_document(pages, edge_confs=confs)[1], "রণরজিণী।")

    def test_multiword_title_is_not_truncated(self):
        pages = [page("৪ সাতটি তারার তিমির", BODY_A, None), page("সাতটি তারার তিমির ৫", BODY_B, None)]
        self.assertEqual(hf.process_document(pages)[1], "সাতটি তারার তিমির।")

    def test_misread_page_number_letter_is_dropped(self):
        # A page number read as a stray LETTER differs on every page ...
        pages = [page("রণরঙ্গিণী ৎ", BODY_A, None), page("ও রণরঙ্গিণী", BODY_B, None), page("রণরঙ্গিণী ৫", BODY_C, None)]
        self.assertEqual(hf.process_document(pages)[1], "রণরঙ্গিণী।")

    def test_a_short_last_word_that_every_page_agrees_on_is_kept(self):
        # ... but a genuine short title word is the same on every page.
        pages = [page("৪ তুমি কে", BODY_A, None), page("তুমি কে ৫", BODY_B, None), page("৬ তুমি কে", BODY_C, None)]
        self.assertEqual(hf.process_document(pages)[1], "তুমি কে।")

    def test_clean_title_text_edges_only(self):
        self.assertEqual(hf.clean_title_text("রণরঙ্গিণী ¢"), "রণরঙ্গিণী")
        self.assertEqual(hf.clean_title_text("৫রণরঙ্গিণী"), "রণরঙ্গিণী")
        self.assertEqual(hf.clean_title_text("সাত-ভাই চম্পা"), "সাত-ভাই চম্পা")
        self.assertEqual(hf.clean_title_text("12 ¢"), "")


class Bylines(unittest.TestCase):
    def name(self, line):
        return hf.is_byline_like(hf.strip_edges(line), line)

    def test_standard_possessive(self):
        self.assertEqual(self.name("বিভূতিভূষণ মুখোপাধ্যায়ের"), "বিভূতিভূষণ মুখোপাধ্যায়")
        self.assertEqual(self.name("৬ অমিত কুমারের ৬"), "অমিত কুমার")
        self.assertEqual(self.name("সুজন কবিরের"), "সুজন কবির")

    def test_name_ending_in_a_long_vowel_takes_bare_ra(self):
        self.assertEqual(self.name("মা আনন্দময়ীর"), "মা আনন্দময়ী")        # short first word stays
        self.assertEqual(self.name("অমিতা দেবীর"), "অমিতা দেবী")
        self.assertEqual(self.name("সুমন বসুর"), "সুমন বসু")

    def test_surnames_ending_in_ar_or_ir_are_not_chopped(self):
        self.assertIsNone(self.name("রাজেন্দ্র কুমার"))
        self.assertIsNone(self.name("সুজন কবির"))

    def test_anthology_title_and_sentences_are_not_bylines(self):
        self.assertIsNone(self.name("স্বনির্বাচিত গল্প"))
        self.assertIsNone(self.name("এটা তোমার ঘরের।"))

    def test_a_line_of_dialogue_ending_in_ER_is_not_a_byline(self):
        # strip_edges removes the quotes and "?" -- the raw line must still veto it.
        for line in ("“এটা কি তোমার ঘরের?”", "'সে কি চোরের!'"):
            self.assertIsNone(self.name(line), line)

    def test_dialogue_on_the_last_line_of_pages_does_not_become_an_author(self):
        last = "“এটা কি তোমার ঘরের?”"
        pages = [page(None, BODY_A, last), page(None, BODY_B, last)]
        cleaned, intro, info = hf.process_document(pages)
        self.assertEqual(intro, "")
        self.assertIsNone(info["author"])

    def test_most_common_reading_of_the_name_wins(self):
        pages = [
            page(None, BODY_A, "অমিত সেনের"),
            page(None, BODY_B, "অমিত সেনের"),
            page(None, BODY_C, "অমিত সেনেরর"),
        ]
        self.assertEqual(hf.process_document(pages)[1], "লেখক অমিত সেন।")

    def test_name_tie_is_settled_by_confidence(self):
        pages = [page(None, BODY_A, "মুখোপাধ্যায়ের"), page(None, BODY_B, "মূখোপাধ্যায়ের")]
        good_first = [(80.0, 90.0), (80.0, 55.0)]
        good_second = [(80.0, 55.0), (80.0, 90.0)]
        self.assertEqual(hf.process_document(pages, edge_confs=good_first)[1], "লেখক মুখোপাধ্যায়।")
        self.assertEqual(hf.process_document(pages, edge_confs=good_second)[1], "লেখক মূখোপাধ্যায়।")


class NameVoting(unittest.TestCase):
    def test_majority_spelling_wins_word_by_word(self):
        readings = ["অমিত সেনের", "অমিত সেনের", "অমিত সেনের ●", "অমিত সেনের"]
        self.assertEqual(hf.vote_name(readings, seed="অমিত সেন"), "অমিত সেন")
        slipped = ["অমূত সেনের", "অমিত সেনের", "অমিত সেনের", "অমিত সেনের"]
        self.assertEqual(hf.vote_name(slipped, seed="অমূত সেন"), "অমিত সেন")

    def test_non_name_readings_are_ignored(self):
        self.assertEqual(hf.vote_name(["", "বাংলা গল্প সংকলন", "অমিত সেনের"], seed=None), "অমিত সেন")
        self.assertIsNone(hf.vote_name(["", "বাংলা গল্প সংকলন"]))

    def test_ties_keep_the_first_reading(self):
        self.assertEqual(hf.vote_name(["অমূত সেনের"], seed="অমিত সেন"), "অমিত সেন")

    def test_refine_author_uses_the_voted_name(self):
        reader = lambda crop: ["অমিত সেনের"] * 5
        self.assertEqual(hf.refine_author("অমূত সেন", ["crop"], reader), "অমিত সেন")

    def test_refine_author_never_jumps_to_a_very_different_line(self):
        reader = lambda crop: ["রবি ঠাকুরের"] * 5
        self.assertEqual(hf.refine_author("অমিত সেন", ["crop"], reader), "অমিত সেন")

    def test_refine_author_with_nothing_readable_keeps_the_name(self):
        self.assertEqual(hf.refine_author("অমিত সেন", ["crop"], lambda crop: []), "অমিত সেন")


class Intro(unittest.TestCase):
    def test_build_intro(self):
        self.assertEqual(hf.build_intro("ক", "খ"), "ক। লেখক খ।")
        self.assertEqual(hf.build_intro("ক", None), "ক।")
        self.assertEqual(hf.build_intro(None, "খ"), "লেখক খ।")
        self.assertEqual(hf.build_intro(None, None), "")


class StandalonePageNumbersAndModernFooters(unittest.TestCase):
    def test_standalone_bottom_and_top_page_numbers_are_stripped(self):
        pages = [
            page("- ১ -", BODY_A, "পৃষ্ঠা ১"),
            page("- ২ -", BODY_B, "পৃষ্ঠা ২"),
            page("- ৩ -", BODY_C, "পৃষ্ঠা ৩"),
        ]
        cleaned, intro, info = hf.process_document(pages)
        self.assertEqual(intro, "")
        joined = "\n".join(cleaned)
        for marker in ("- ১ -", "- ২ -", "- ৩ -", "পৃষ্ঠা ১", "পৃষ্ঠা ২", "পৃষ্ঠা ৩"):
            self.assertNotIn(marker, joined)
        for body in (BODY_A, BODY_B, BODY_C):
            self.assertIn(body, joined)
        self.assertEqual(info["stripped_pages"], {0, 1, 2})

    def test_page_number_plus_adjacent_footer_both_stripped(self):
        pages = [
            page(None, BODY_A, "অমিত সেনের\n১২"),
            page(None, BODY_B, "অমিত সেনের\n১৩"),
        ]
        cleaned, intro, _ = hf.process_document(pages)
        self.assertEqual(intro, "লেখক অমিত সেন।")
        joined = "\n".join(cleaned)
        self.assertNotIn("অমিত সেনের", joined)
        self.assertNotIn("১২", joined)
        self.assertNotIn("১৩", joined)

    def test_alternating_headers_and_copyright_footer_are_stripped(self):
        pages = [
            page("২ নীল নদী", BODY_A, "© ২০২৬ সর্বস্বত্ব সংরক্ষিত"),
            page("বাংলা গল্প সংকলন ৩", BODY_B, None),
            page("৪ নীল নদী", BODY_C, None),
            page("বাংলা গল্প সংকলন ৫", BODY_A, None),
        ]
        cleaned, intro, _ = hf.process_document(pages)
        self.assertEqual(intro, "নীল নদী।")
        joined = "\n".join(cleaned)
        self.assertNotIn("নীল নদী", joined)
        self.assertNotIn("বাংলা গল্প সংকলন", joined)
        self.assertNotIn("সর্বস্বত্ব সংরক্ষিত", joined)


if __name__ == "__main__":
    unittest.main()
