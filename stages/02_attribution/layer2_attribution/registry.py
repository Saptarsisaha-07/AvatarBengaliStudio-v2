"""
The running character registry, carried across chunks. This is what makes
Layer 4's voice consistency possible: every chunk's prompt is told which
canonical names are already known so it reuses them across the whole book.

For very long stories (e.g. 200+ A4 pages with dozens of minor characters),
`known_names()` retains every character in first-appearance order while
`prompt_fragment()` caps the injected list to the most frequent and recent
characters so per-chunk prompt size stays bounded.
"""

from . import config


class CharacterRegistry:
    def __init__(self):
        self._names = []       # preserves first-appearance order
        self._seen = set()     # O(1) membership checks
        self._counts = {}      # speaking frequency across chunks

    def known_names(self) -> list:
        """All canonical character names seen so far, excluding 'narrator'."""
        return list(self._names)

    def register(self, speaker: str) -> None:
        """Add a speaker to the registry if new and not the narrator."""
        if not speaker:
            return
        speaker = speaker.strip()
        if not speaker or speaker == "narrator":
            return
        if speaker not in self._seen:
            self._seen.add(speaker)
            self._names.append(speaker)
            self._counts[speaker] = 1
        else:
            self._counts[speaker] += 1

    def register_many(self, speakers: list) -> None:
        for speaker in speakers:
            self.register(speaker)

    def is_known(self, speaker: str) -> bool:
        return speaker == "narrator" or speaker in self._seen

    def prompt_fragment(self, max_names: int | None = None) -> str:
        """Text injected into the next chunk's prompt."""
        if not self._names:
            return "Known characters so far: (none yet -- this is the first excerpt)"

        limit = config.REGISTRY_PROMPT_MAX_NAMES if max_names is None else max_names
        if limit <= 0 or len(self._names) <= limit:
            selected = self._names
        else:
            # Keep half most recent speakers + half most frequent speakers,
            # preserving original first-appearance order.
            recent_quota = max(1, limit // 2)
            freq_quota = limit - recent_quota
            recent = set(self._names[-recent_quota:])
            top_freq = set(
                sorted(
                    (n for n in self._names if n not in recent),
                    key=lambda n: self._counts.get(n, 0),
                    reverse=True,
                )[:freq_quota]
            )
            keep = recent | top_freq
            selected = [n for n in self._names if n in keep]

        return "Known characters so far: " + ", ".join(selected)
