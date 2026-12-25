"""
Bengali text processing and normalization utility.
Handles Unicode normalization, OCR artifact cleanup, punctuation handling, and text chunking.
"""

import re
import unicodedata
from typing import List, Dict, Any


# Bengali digit mapping
BENGALI_DIGITS = {
    '0': '০', '1': '১', '2': '২', '3': '৩', '4': '৪',
    '5': '৫', '6': '৬', '7': '৭', '8': '৮', '9': '৯'
}

DIGIT_TO_BENGALI_WORD = {
    '০': 'শূন্য', '১': 'এক', '২': 'দুই', '৩': 'তিন', '৪': 'চার',
    '৫': 'পাঁচ', '৬': 'ছয়', '৭': 'সাত', '৮': 'আট', '৯': 'নয়'
}


class TextProcessor:
    """Utility class for Bengali text cleaning and preprocessing."""

    @staticmethod
    def normalize(text: str, remove_extra_spaces: bool = True) -> str:
        """
        Normalize Bengali Unicode text.
        Applies NFKC normalization and cleans up formatting issues.
        """
        if not text:
            return ""

        # Step 1: Unicode NFKC normalization
        normalized = unicodedata.normalize("NFKC", text)

        # Step 2: Clean up OCR line breaks and hyphenations
        # e.g., "বিশ্ব-\nবিদ্যালয়" -> "বিশ্ববিদ্যালয়"
        normalized = re.sub(r'(\S+)-\s*\n\s*(\S+)', r'\1\2', normalized)

        # Step 3: Standardize newlines
        normalized = normalized.replace('\r\n', '\n').replace('\r', '\n')

        # Step 4: Fix Bengali punctuation spacing (Dari '।' and double Dari '॥')
        normalized = re.sub(r'\s+([।॥?!,;:])', r'\1', normalized)
        normalized = re.sub(r'([।॥?!])([^\s।॥?!])', r'\1 \2', normalized)

        # Step 5: Replace multiple spaces/tabs with a single space
        if remove_extra_spaces:
            normalized = re.sub(r'[ \t]+', ' ', normalized)
            # Remove repeated blank lines
            normalized = re.sub(r'\n{3,}', '\n\n', normalized)

        # Step 6: Strip non-printable / control chars except valid whitespace
        cleaned = "".join(ch for ch in normalized if ch.isprintable() or ch in '\n\t ')

        return cleaned.strip()

    @staticmethod
    def get_stats(text: str) -> Dict[str, Any]:
        """Calculate word count, character count (with & without spaces), and sentence count."""
        cleaned = TextProcessor.normalize(text)
        if not cleaned:
            return {
                "char_count": 0,
                "char_count_no_space": 0,
                "word_count": 0,
                "sentence_count": 0,
                "is_bengali": False
            }

        words = [w for w in re.split(r'\s+', cleaned) if w]
        sentences = TextProcessor.split_sentences(cleaned)
        
        # Check Bengali character ratio
        bengali_chars = sum(1 for ch in cleaned if '\u0980' <= ch <= '\u09FF')
        total_alpha = sum(1 for ch in cleaned if ch.isalnum())
        is_bengali = (bengali_chars / max(1, total_alpha)) > 0.3 if total_alpha > 0 else False

        return {
            "char_count": len(cleaned),
            "char_count_no_space": len(cleaned.replace(" ", "").replace("\n", "")),
            "word_count": len(words),
            "sentence_count": len(sentences),
            "is_bengali": is_bengali,
            "bengali_char_ratio": round(bengali_chars / max(1, len(cleaned)), 2)
        }

    @staticmethod
    def split_sentences(text: str) -> List[str]:
        """Split text into sentences using Bengali (dari) and standard punctuation."""
        if not text:
            return []
        
        # Split by Bengali dari, double dari, question mark, exclamation mark, newline
        raw_sentences = re.split(r'([।॥?!\n]+)', text)
        sentences = []
        
        for i in range(0, len(raw_sentences) - 1, 2):
            sent = raw_sentences[i].strip()
            punct = raw_sentences[i+1].strip()
            if sent:
                sentences.append(f"{sent}{punct}")
            elif punct and not punct.isspace() and sentences:
                sentences[-1] += punct

        # Handle any trailing text
        if len(raw_sentences) % 2 == 1 and raw_sentences[-1].strip():
            sentences.append(raw_sentences[-1].strip())

        return [s for s in sentences if s]

    @staticmethod
    def chunk_text(text: str, max_chars: int = 400) -> List[str]:
        """
        Split large text passages into chunks suitable for TTS model inference limits,
        respecting sentence boundaries.
        """
        sentences = TextProcessor.split_sentences(text)
        if not sentences:
            return []

        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 <= max_chars:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                
                # If a single sentence exceeds max_chars, split by commas or words
                if len(sentence) > max_chars:
                    sub_words = sentence.split(" ")
                    sub_chunk = ""
                    for word in sub_words:
                        if len(sub_chunk) + len(word) + 1 <= max_chars:
                            sub_chunk = (sub_chunk + " " + word).strip()
                        else:
                            if sub_chunk:
                                chunks.append(sub_chunk)
                            sub_chunk = word
                    current_chunk = sub_chunk
                else:
                    current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk)

        return chunks
