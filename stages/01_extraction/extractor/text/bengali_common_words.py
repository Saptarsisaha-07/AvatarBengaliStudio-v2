"""
bengali_common_words.py
------------------------
A hand-curated list of ~230 very common Bengali words (pronouns, verb
forms, postpositions, connectives, common nouns/adjectives, numbers).

Why this exists: some PDFs are built with legacy Bengali fonts whose
internal character encoding maps keystrokes onto Bengali Unicode CODE
POINTS -- but the WRONG ones (glyph-for-glyph scrambled). This means the
extracted "text" is 90%+ characters from the Bengali Unicode block
(U+0980-U+09FF), so a simple Unicode-block-ratio check (see validator.py)
is fooled into thinking the text is fine, when it's actually gibberish.

The fix: real Bengali prose, of any topic, will contain a healthy
sprinkling of these extremely common function words and everyday nouns.
Scrambled text won't, because scrambling is essentially per-character and
destroys real words almost entirely. Measuring what fraction of
"words" (whitespace/punctuation-separated Bengali tokens) exactly match
this list gives a second, independent signal that direct_extract text is
trustworthy.

This is a lightweight, offline, dependency-free heuristic. It is NOT a
full dictionary/spellchecker. If you want stronger validation later, swap
this out for a proper Bengali wordlist, e.g. the open-source LibreOffice
Bengali Hunspell dictionary (bn_BD.dic / bn_IN.dic), and check membership
against that instead -- see README.md "Improving detection accuracy".
"""

COMMON_BENGALI_WORDS = frozenset([
    # Pronouns
    "আমি", "তুমি", "আপনি", "সে", "তিনি", "তারা", "তাঁরা", "আমরা", "তোমরা",
    "আপনারা", "এই", "ওই", "সেই", "এটি", "এটা", "ওটা", "সেটা", "তার", "তাঁর",
    "তাদের", "তাঁদের", "আমার", "তোমার", "আপনার", "আমাদের", "তোমাদের",
    "নিজের", "নিজে", "কে", "কি", "কী", "কারা", "কোন", "কোনো", "কোথায়",
    "কখন", "কেন", "কীভাবে", "যা", "যিনি", "যে", "যারা", "যাদের",

    # Common verb forms
    "করে", "করা", "করি", "করো", "করেন", "করলাম", "করলেন", "করল", "করেছে",
    "করেছিল", "করছিল", "করবে", "হয়", "হয়েছে", "হয়েছিল", "হচ্ছে", "হবে",
    "হল", "হলো", "ছিল", "ছিলেন", "ছিলাম", "আছে", "আছেন", "নেই", "যায়",
    "যাবে", "যাচ্ছে", "গেল", "গেছে", "এসো", "এল", "এলো", "আসে", "আসেন",
    "আসছে", "আসবে", "বলল", "বলল।", "বললেন", "বলে", "বলছিল", "বলেছিল",
    "দিলেন", "দিল", "দেয়", "দিয়ে", "দেখে", "দেখা", "দেখল", "দেখল।",
    "শুনছিল", "শুনল", "জানো", "জানে", "জানেন", "থাকো", "থাকে", "থাকা",
    "থাকল", "পারল", "পারে", "পারেন", "পারবে", "নিল", "নিয়ে", "রইল",
    "উঠল", "উঠে", "বসল", "বসে", "চলল", "চলে",

    # Connectives / particles
    "এবং", "কিন্তু", "তবে", "তাই", "যদি", "তবু", "তবুও", "অথবা", "বা", "ও",
    "না", "নয়", "নি", "যেন", "যেমন", "তেমন", "কেননা", "কারণ", "অথচ",
    "কিংবা", "শুধু", "শুধুমাত্র", "মাত্র", "প্রায়", "প্রায়ই",

    # Postpositions / time-space words
    "থেকে", "সঙ্গে", "সাথে", "পাশে", "কাছে", "মধ্যে", "ভিতরে", "বাইরে",
    "উপরে", "নিচে", "সামনে", "পিছনে", "জন্য", "দিকে", "ধরে", "পর্যন্ত",
    "সময়", "আগে", "পরে", "এখন", "তখন", "কখনো", "সবসময়",

    # Common nouns
    "মানুষ", "মানুষের", "জীবন", "জীবনে", "পথ", "বাড়ি", "গ্রাম", "গ্রামের",
    "শহর", "দিন", "রাত", "বছর", "মাস", "সপ্তাহ", "সকাল", "বিকেল",
    "সন্ধ্যা", "রাত্রি", "আকাশ", "বৃষ্টি", "বাতাস", "নদী", "গাছ", "মাটি",
    "ঘর", "হাত", "চোখ", "মন", "মনে", "হৃদয়", "কথা", "গল্প", "কাজ",
    "খাবার", "চা", "জল", "পানি", "পরিবার", "বন্ধু", "বন্ধুদের", "মা",
    "বাবা", "সন্তান", "মেয়ে", "ছেলে", "শিক্ষা", "বই", "স্কুল", "শব্দ",
    "গন্ধ", "আলো", "অন্ধকার", "মেঘ", "সূর্য",

    # Common adjectives / quantifiers
    "বড়", "ছোট", "ভালো", "খারাপ", "নতুন", "পুরোনো", "পুরানো", "সুন্দর",
    "কঠিন", "সহজ", "অনেক", "অল্প", "সব", "সবাই", "কিছু", "প্রতিটি",
    "প্রথম", "শেষ", "আসল", "সত্যি", "গরম", "ঠান্ডা", "উষ্ণ",

    # Numbers
    "এক", "একটি", "একটা", "দুই", "দুটি", "তিন", "চার", "পাঁচ", "ছয়",
    "সাত", "আট", "নয়", "দশ", "শত", "হাজার",
])
