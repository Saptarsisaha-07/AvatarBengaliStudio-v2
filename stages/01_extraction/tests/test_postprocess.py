"""Text-level repairs in postprocess.py -- each one is a character confusion
seen in real output of old Bengali books, plus the "must NOT change" cases
that keep the repair safe."""

import unittest

from extractor.text import postprocess as pp


class AaKarMisreads(unittest.TestCase):
    def test_digit_one_after_consonant_is_aakar(self):
        self.assertEqual(pp.fix_aakar_misreads("ন1"), "না")
        self.assertEqual(pp.fix_aakar_misreads("একট1 মানুষ"), "একটা মানুষ")
        self.assertEqual(pp.fix_aakar_misreads("রামজয় বললে--ন1! বোস"), "রামজয় বললে--না! বোস")

    def test_zero_one_token_is_na(self):
        self.assertEqual(pp.fix_aakar_misreads("হবে ০1"), "হবে না")
        self.assertEqual(pp.fix_aakar_misreads("০1"), "না")

    def test_real_numbers_are_untouched(self):
        for s in ("১০", "১৯৭১ সালে", "2024", "ক10", "১০1", "পাতা ১০১"):
            self.assertEqual(pp.fix_aakar_misreads(s), s, s)

    def test_bracket_glued_to_consonant_is_aakar(self):
        self.assertEqual(pp.clean_text("খিড়কিট] নড়বড়ে"), "খিড়কিটা নড়বড়ে")
        self.assertEqual(pp.clean_text("তোর} যা"), "তোরা যা")


class Dashes(unittest.TestCase):
    def test_underscore_and_hyphen_runs_become_em_dash(self):
        self.assertEqual(pp.normalize_dashes("বললে_-'যাও"), "বললে—'যাও")
        self.assertEqual(pp.normalize_dashes("তারপর__বললে"), "তারপর—বললে")
        self.assertEqual(pp.normalize_dashes("এক--দুই"), "এক—দুই")
        self.assertEqual(pp.normalize_dashes("এক _ দুই"), "এক — দুই")

    def test_single_hyphen_in_a_word_survives(self):
        for s in ("জল-ফেরানো", "অ-হ-হ-হ-হ", "ইনিয়ে-বিনিয়ে"):
            self.assertEqual(pp.normalize_dashes(s), s)


class EllipsisJunk(unittest.TestCase):
    def test_star_and_plus_runs_become_ellipsis(self):
        # a hyphen touching the dots is part of the same misread run
        self.assertEqual(pp.normalize_junk_ellipsis("মর-*****এই মরছে"), "মর……এই মরছে")
        self.assertEqual(pp.normalize_junk_ellipsis("আক়্*..*..অ-হ"), "আক়্……অ-হ")
        self.assertEqual(pp.normalize_junk_ellipsis("ছাই+.*.অ-হ"), "ছাই……অ-হ")

    def test_a_closing_quote_after_the_run_is_kept(self):
        self.assertEqual(pp.normalize_junk_ellipsis("শব্দ '*\"**\""), "শব্দ ……\"")

    def test_scene_break_line_is_left_alone(self):
        self.assertEqual(pp.normalize_junk_ellipsis("* * *"), "* * *")
        self.assertEqual(pp.clean_text("শেষ।\n\n* * *\n\nশুরু।"), "শেষ।\n\n* * *\n\nশুরু।")

    def test_real_ellipsis_and_plain_punctuation_untouched(self):
        for s in ("আসবে……'", "বললে…", "সে—না", "‘হ্যাঁ’ বলল", "ঠিক আছে. তারপর", "কী; হ্যাঁ"):
            self.assertEqual(pp.normalize_junk_ellipsis(s), s)

    def test_plain_ascii_dots_become_the_ellipsis_character(self):
        # three printed dots are a short ellipsis, five or more the long one
        self.assertEqual(pp.normalize_junk_ellipsis("বললে..."), "বললে…")
        self.assertEqual(pp.normalize_junk_ellipsis("যা......”"), "যা……”")

    def test_misread_dot_runs_with_stray_dash_or_quote_inside(self):
        # ":.:-:“." is one row of dots read badly; the whole run is the ellipsis
        self.assertEqual(pp.normalize_junk_ellipsis("ছাই:.:-:“.অ-হ"), "ছাই……অ-হ")


class AdjacentEllipses(unittest.TestCase):
    def test_two_marks_become_one_long_ellipsis(self):
        self.assertEqual(pp.merge_adjacent_ellipses("সে বললে… …'আমি"), "সে বললে……'আমি")
        self.assertEqual(pp.merge_adjacent_ellipses("এক … … … দুই"), "এক …… দুই")

    def test_single_and_already_long_ellipses_are_untouched(self):
        for s in ("যা… চল", "না……", "যা…… চল… আয়"):
            self.assertEqual(pp.merge_adjacent_ellipses(s), s, s)

    def test_through_clean_text(self):
        self.assertEqual(pp.clean_text("তা আনছিলি তো… …যা"), "তা আনছিলি তো……যা")


class Brackets(unittest.TestCase):
    def test_balanced_pairs_are_untouched(self):
        for s in ("(বন্ধনী) আছে", "[টীকা] আছে", "{x}"):
            self.assertEqual(pp.fix_orphaned_closing_parens(s), s)

    def test_orphan_closer_becomes_comma_or_danda(self):
        self.assertEqual(pp.fix_orphaned_closing_parens("উঠি) আর কি"), "উঠি, আর কি")
        self.assertEqual(pp.fix_orphaned_closing_parens("শেষ হ'ল)"), "শেষ হ'ল।")


class InvalidSequences(unittest.TestCase):
    """Marks with nothing legitimate to attach to are dropped; letters are kept."""

    def test_virama_after_khanda_ta_is_dropped(self):
        self.assertEqual(pp.fix_invalid_bengali_sequences("উৎ্রে"), "উৎরে")

    def test_e_read_twice_before_o(self):
        self.assertEqual(pp.fix_invalid_bengali_sequences("ছাড়েো, উঠি"), "ছাড়ো, উঠি")
        self.assertEqual(pp.fix_invalid_bengali_sequences("কেৌ"), "কৌ")

    def test_repeated_vowel_sign_collapsed(self):
        self.assertEqual(pp.fix_invalid_bengali_sequences("কাা"), "কা")
        self.assertEqual(pp.fix_invalid_bengali_sequences("মুুঠো"), "মুঠো")

    def test_virama_before_a_vowel_sign_is_dropped(self):
        self.assertEqual(pp.fix_invalid_bengali_sequences("দ্িক"), "দিক")

    def test_virama_with_no_consonant_before_it_is_dropped(self):
        self.assertEqual(pp.fix_invalid_bengali_sequences("সাণ্ডেলমশাই বললে—্যা, যাও"),
                         "সাণ্ডেলমশাই বললে—যা, যাও")
        self.assertEqual(pp.fix_invalid_bengali_sequences("্যা"), "যা")
        self.assertEqual(pp.fix_invalid_bengali_sequences("আর ্ যা"), "আর  যা")

    def test_real_spellings_are_untouched(self):
        for s in (
            "ক্ষ্ম", "স্বামী", "ধর্ম", "বিদ্যা", "ব্যস্ত", "উৎসব", "হ্যাঁ", "ছাড়ো", "বৌ", "ওকে",
            "ক্ষেমঙ্করী", "দুর্গার", "র‍্যাব",          # a ZWJ conjunct
            # old books print a hasanta at the end of a word: it must survive
            "আন্, যা", "এসেছিস্ ?", "সব্ এক মুহূর্তে", "খুঁড়ে", "গাছকোমর বাঁধা",
        ):
            self.assertEqual(pp.fix_invalid_bengali_sequences(s), s, s)

    def test_clean_text_applies_it(self):
        self.assertEqual(pp.clean_text("গেছে উৎ্রে। তখন বললে—্যা"), "গেছে উৎরে। তখন বললে—যা")


class SmallRepairs(unittest.TestCase):
    def test_double_virama_collapsed(self):
        self.assertEqual(pp.collapse_double_virama("ভট্্চাষ"), "ভট্চাষ")

    def test_pipe_is_danda(self):
        self.assertEqual(pp.fix_pipe_as_danda("যাও |"), "যাও ।")

    def test_lone_digit_one_is_exclamation_but_numbers_are_not(self):
        self.assertEqual(pp.fix_lone_digit_one_as_exclamation("ও 1 কী"), "ও ! কী")
        self.assertEqual(pp.fix_lone_digit_one_as_exclamation("১০ এবং 10 এবং 1917"), "১০ এবং 10 এবং 1917")

    def test_clean_text_end_to_end(self):
        raw = "রামজয় বললে-_ন1! বোস, একট1 মানুষ।।\n\n\n\nতোর] যা  \n"
        self.assertEqual(pp.clean_text(raw), "রামজয় বললে—না! বোস, একটা মানুষ।\n\nতোরা যা")


class SentenceContinuations(unittest.TestCase):
    def test_mid_sentence_page_break_is_stitched_into_single_line(self):
        p1 = "‘দুপুর গড়িয়ে গেছে, তা তামাকটা খেয়ে আসি।—মায়ের পায়ে"
        p2 = "রাঙা জবা, ও শিব, তোর কপালে আখার ছাই।’"
        self.assertEqual(
            pp.join_pages([p1, p2]),
            "‘দুপুর গড়িয়ে গেছে, তা তামাকটা খেয়ে আসি।—মায়ের পায়ে রাঙা জবা, ও শিব, তোর কপালে আখার ছাই।’",
        )

    def test_completed_sentence_across_pages_keeps_paragraph_break(self):
        p1 = "বাইরে তখন প্রচণ্ড বৃষ্টি পড়ছিল।"
        p2 = "পরদিন সকালে আকাশ পরিষ্কার হলো।"
        self.assertEqual(pp.join_pages([p1, p2]), f"{p1}\n\n{p2}")

    def test_heading_or_dialogue_on_next_page_is_not_merged(self):
        p1 = "তখন সে বললে"
        p2 = "অধ্যায় ২: হৃদয়ের সীমান্ত"
        self.assertEqual(pp.join_pages([p1, p2]), f"{p1}\n\n{p2}")
        self.assertEqual(pp.join_pages(["সে দাঁড়াল", "— ‘তুমি কে?’"]), "সে দাঁড়াল\n\n— ‘তুমি কে?’")

    def test_unwrap_long_wrapped_prose_keeps_headings_and_poetry_separate(self):
        raw = (
            "ভূমিকা\n"
            "‘দুপুর গড়িয়ে গেছে, তা তামাকটা খেয়ে একটা ডুব দিয়ে আসবে তবে তো খেতে যাবে?……যা\n"
            "শীগগির নিয়ে আয়……অ-হ্-হ্-হ্!—মায়ের পায়ে"
        )
        expected = (
            "ভূমিকা\n"
            "‘দুপুর গড়িয়ে গেছে, তা তামাকটা খেয়ে একটা ডুব দিয়ে আসবে তবে তো খেতে যাবে?……যা "
            "শীগগির নিয়ে আয়……অ-হ্-হ্-হ্!—মায়ের পায়ে"
        )
        self.assertEqual(pp.unwrap_broken_lines(raw), expected)


if __name__ == "__main__":
    unittest.main()
