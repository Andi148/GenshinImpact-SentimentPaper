"""Aspect keyword dictionary and mapping helpers for Genshin Impact 7.3 ABSA."""

from __future__ import annotations

import re
from typing import Iterable

# Four domain-specific aspect categories for Genshin Impact Version 7.3 Special Program.
# Easily extensible by adding lowercase keywords or multi-word phrases to each list.
ASPECT_KEYWORDS: dict[str, list[str]] = {
    "Story_Lore": [
        "story",
        "lore",
        "archon",
        "quest",
        "quests",
        "celestia",
        "snezhnaya",
        "sibling",
        "siblings",
        "traveler",
        "traveller",
        "ending",
        "pv",
        "trailer",
        "scene",
        "scenes",
        "cutscene",
        "cutscenes",
        "plot",
        "chapter",
        "abyss",
        "fatui",
        "harbinger",
        "harbingers",
        "khaenriah",
        "nod krai",
        "dialogue",
        "writing",
    ],
    "Characters": [
        "tsaritsa",
        "anastasia",
        "danika",
        "noelle",
        "varka",
        "character",
        "characters",
        "design",
        "designs",
        "kit",
        "kits",
        "banner",
        "banners",
        "pull",
        "pulls",
        "pulling",
        "voice",
        "voices",
        "voice actor",
        "voice actors",
        "animation",
        "animations",
        "model",
        "outfit",
        "skin",
        "skins",
        "constellation",
        "constellations",
        "c0",
        "c2",
        "c6",
        "rerun",
        "reruns",
        "splash",
        "burst",
        "talent",
        "talents",
        "waifu",
        "husbando",
    ],
    "Events_Gameplay": [
        "event",
        "events",
        "gameplay",
        "minigame",
        "minigames",
        "mini game",
        "tcg",
        "miliastra",
        "wonderland",
        "ugc",
        "boss",
        "bosses",
        "combat",
        "mode",
        "modes",
        "domain",
        "domains",
        "spiral abyss",
        "theater",
        "theatre",
        "coop",
        "co op",
        "exploration",
        "puzzle",
        "puzzles",
        "mechanics",
        "mechanic",
        "challenge",
        "challenges",
        "endgame",
        "end game",
    ],
    "System_Rewards": [
        "code",
        "codes",
        "redeem",
        "primogem",
        "primogems",
        "reward",
        "rewards",
        "artifact",
        "artifacts",
        "weapon",
        "weapons",
        "memorial",
        "update",
        "updates",
        "patch",
        "patches",
        "quality of life",
        "optimization",
        "optimize",
        "storage",
        "bug",
        "bugs",
        "fix",
        "fixes",
        "resin",
        "wish",
        "wishes",
        "fate",
        "fates",
        "pity",
        "compensation",
        "anniversary",
        "mail",
    ],
}

ASPECT_ORDER: list[str] = [
    "Story_Lore",
    "Characters",
    "Events_Gameplay",
    "System_Rewards",
]


def _compile_aspect_patterns(
    aspect_keywords: dict[str, Iterable[str]],
) -> dict[str, re.Pattern[str]]:
    """Compile whole-word regex patterns for each aspect category."""
    compiled: dict[str, re.Pattern[str]] = {}
    for aspect, keywords in aspect_keywords.items():
        sorted_kw = sorted({kw.strip().lower() for kw in keywords if kw.strip()}, key=len, reverse=True)
        pattern_str = r"\b(?:" + "|".join(re.escape(kw) for kw in sorted_kw) + r")\b"
        compiled[aspect] = re.compile(pattern_str, re.IGNORECASE)
    return compiled


ASPECT_PATTERNS: dict[str, re.Pattern[str]] = _compile_aspect_patterns(ASPECT_KEYWORDS)


def extract_comment_aspects(
    normalized_text: str,
    raw_text: str = "",
    patterns: dict[str, re.Pattern[str]] = ASPECT_PATTERNS,
) -> list[tuple[str, list[str]]]:
    """Identify all matching (aspect_category, matched_keywords) pairs for a comment."""
    search_surface = f"{normalized_text or ''} {raw_text or ''}".lower()
    matches: list[tuple[str, list[str]]] = []

    for aspect, pattern in patterns.items():
        found = pattern.findall(search_surface)
        if found:
            unique_kw = list(dict.fromkeys(kw.lower() for kw in found))
            matches.append((aspect, unique_kw))

    return matches
