"""Japanese JAV subtitle rule-based planner, dual-speaker merger, and moan filter.

Combines deterministic Japanese sentence/clause splitting, simultaneous dual-speaker
dialogue merging, proportional timing allocation, and `runs_dense` standalone
vocalisation/moan spam filtering (ported from `jav-sub`).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg

VocalisationClass = Literal["question", "moan_core", "moan_o", "un", "e", "other"]

# ---------------------------------------------------------------------------
# Speaker prefix extraction (CrispASR MOSS / diarizer labels)
# ---------------------------------------------------------------------------

_SPEAKER_PREFIX_RE = re.compile(
    r"^\s*(?:\(\s*(?:speaker)\s*(\d+)\s*\)|\[\s*S(\d+)\s*\])\s*",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Translation style prompt presets
# ---------------------------------------------------------------------------

_JAV_STYLE_PROMPTS: dict[str, str] = {
    "natural": (
        "本字幕为日语成人视频（JAV）口语对话。请忠实、自然地翻译为符合语境的日常口语，"
        "不得删除、和谐、委婉化或跳过任何露骨词汇与对白；保留双人对话行首的“— ”标记；"
        "遇到省略主语的短句请结合上下文自然补足语气，不要添加多余解释。"
    ),
    "erotic": (
        "本字幕为日语成人视频（JAV）口语对话。请使用更直接、色气、符合成人语境的中文口语翻译，"
        "不得删除、和谐或委婉化任何内容；保留双人对话行首的“— ”标记；"
        "保持短促自然的口吻与情绪起伏，不要添加多余解释。"
    ),
}


def extract_speaker_and_text(raw_text: str) -> tuple[str, str]:
    """Extract a leading CrispASR speaker tag like `(Speaker 1) ` or `[S01] `."""
    src = str(raw_text or "").strip()
    m = _SPEAKER_PREFIX_RE.match(src)
    if not m:
        return ("", src)
    num = m.group(1) or m.group(2)
    remainder = src[m.end() :].strip()
    return (f"Speaker {int(num)}", remainder)


def build_jav_translation_prompt(style: str, existing_prompt: str = "") -> str:
    """Combine a JAV translation style prompt with any user custom prompt."""
    key = (style or "natural").strip().lower()
    base = _JAV_STYLE_PROMPTS.get(key, "")
    extra = (existing_prompt or "").strip()
    if base and extra:
        return f"{base}\n\n{extra}"
    return base or extra


# ---------------------------------------------------------------------------
# Vocalisation / moan spam filter (`runs_dense`)
# ---------------------------------------------------------------------------

MAX_VOCALISATION_TOKEN_LEN: int = 24
MAX_RUN_GAP_S: float = 8.0
MIN_MIXED_RUN_CUES: int = 3
MIN_SINGLE_CUE_REPEAT_TOKENS: int = 3
MIN_PAIR_CUE_REPEAT_TOKENS: int = 4
MIN_PURE_BACKCHANNEL_RUN_CUES: int = 4
QUESTION_ANSWER_GUARD_GAP_S: float = 3.5

DENSE_WINDOW_HALF_S: float = 30.0
DENSE_WINDOW_MIN_DROPPED_CUES: int = 3
DENSE_WINDOW_MIN_EXPLICIT_MOANS: int = 4
DENSE_WINDOW_MIN_EXPLICIT_RATIO: float = 0.25

QUESTION_MARK_RE: re.Pattern[str] = re.compile(r"[？?]")
PUNCT_STRIP_RE: re.Pattern[str] = re.compile(
    r"[\s。、！？?!.,…・♡♥♪♫♬♩☆「」『』（）()\[\]【】\-—―~]+"
)
TOKEN_SPLIT_RE: re.Pattern[str] = re.compile(
    r"[\s、。，,・…!！♡♥♪♫♬♩☆\-—―]+"
)
LAUGH_TOKEN_RE: re.Pattern[str] = re.compile(
    r"^(?:[ふフ]{2,}[っッ]*|[はハ]{2,}[っッ]*|[あア][はハ]{2,}[っッ]*"
    r"|[えエ][へヘ]{2,}[っッ]*|[うウ][ふフ]{2,}[っッ]*)$"
)
MOAN_CORE_TOKEN_RE: re.Pattern[str] = re.compile(
    r"^(?:"
    r"[あぁアァ]+[ー〜～]*[っッ]*"
    r"|[うぅウゥ]+[ー〜～]*[っッ]*"
    r"|[んン]+[あぁうぅおぉアァウゥオォー〜～]*[っッ]*"
    r"|[はハ][あぁアァー〜～]+[っッ]*"
    r"|[はハ][っッ]+"
    r"|[ふフ][あぁうぅえぇアァウゥエェー〜～]+[っッ]*"
    r"|[ふフ][っッ]+"
    r"|[ひヒ][いぃゃぁイィャァー〜～]+[っッ]*"
    r"|[ひヒ][っッ]+"
    r"|[あぁアァ]+[んン]+[ー〜～]*[っッ]*"
    r"|[おぉオォ]+[ほホ][おぉオォー〜～]*[っッ]*"
    r")$"
)
MOAN_CORE_REDUPLICATED_RE: re.Pattern[str] = re.compile(
    r"^(?:"
    r"(?:[あぁアァ]+[ー〜～]*[っッ])+[あぁアァ]+[ー〜～]*[っッ]*"
    r"|(?:[うぅウゥ]+[ー〜～]*[っッ])+[うぅウゥ]+[ー〜～]*[っッ]*"
    r"|(?:[はハ][あぁアァー〜～]+){2,4}[っッ]*"
    r"|(?:[ふフ][あぁうぅアァウゥー〜～]+){2,4}[っッ]*"
    r")$"
)
MOAN_O_TOKEN_RE: re.Pattern[str] = re.compile(r"^[おぉオォ]+[ー〜～]*[っッ]*$")
BACKCHANNEL_UN_RE: re.Pattern[str] = re.compile(
    r"^(?:[うぅウゥ]+[んン]+|[おぉオォ]+[んン]+)[ー〜～]*[っッ]*$"
)
BACKCHANNEL_E_RE: re.Pattern[str] = re.compile(r"^[えぇエェ]+[ー〜～]*[っッ]*$")

_RUN_ELIGIBLE_CLASSES: frozenset[VocalisationClass] = frozenset(
    {"moan_core", "moan_o", "un", "e"}
)
_EXPLICIT_MOAN_CLASSES: frozenset[VocalisationClass] = frozenset(
    {"moan_core", "moan_o"}
)


def _classify_single_token(token: str) -> VocalisationClass:
    if not token or len(token) > MAX_VOCALISATION_TOKEN_LEN:
        return "other"
    if LAUGH_TOKEN_RE.match(token):
        return "other"
    if BACKCHANNEL_UN_RE.match(token):
        return "un"
    if BACKCHANNEL_E_RE.match(token):
        return "e"
    if MOAN_CORE_TOKEN_RE.match(token) or MOAN_CORE_REDUPLICATED_RE.match(token):
        return "moan_core"
    if MOAN_O_TOKEN_RE.match(token):
        return "moan_o"
    return "other"


def classify_vocalisation_text(text: str) -> tuple[VocalisationClass, int]:
    """Classify a single cue's text and return ``(class_label, token_count)``."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ("other", 0)
    if QUESTION_MARK_RE.search(cleaned):
        return ("question", 0)

    parts = [PUNCT_STRIP_RE.sub("", part) for part in TOKEN_SPLIT_RE.split(cleaned)]
    parts = [part for part in parts if part]
    if not parts:
        return ("other", 0)

    kinds: list[VocalisationClass] = []
    for part in parts:
        kind = _classify_single_token(part)
        if kind == "other":
            return ("other", len(parts))
        kinds.append(kind)

    if "moan_core" in kinds:
        return ("moan_core", len(parts))
    if "moan_o" in kinds:
        return ("moan_o", len(parts))
    if all(k == "un" for k in kinds):
        return ("un", len(parts))
    if all(k == "e" for k in kinds):
        return ("e", len(parts))
    return ("other", len(parts))


def _mark_same_speaker_subruns(
    cues: list[dict[str, Any]],
    run: list[int],
    min_len: int,
    dropped: set[int],
) -> None:
    sub: list[int] = [run[0]]
    for idx in run[1:]:
        prev_spk = str(cues[sub[-1]].get("speaker") or "").strip()
        curr_spk = str(cues[idx].get("speaker") or "").strip()
        known_same = bool(curr_spk) and curr_spk.lower() != "unk" and curr_spk == prev_spk
        if known_same:
            sub.append(idx)
        else:
            if len(sub) >= min_len:
                dropped.update(sub)
            sub = [idx]
    if len(sub) >= min_len:
        dropped.update(sub)


def filter_vocalisation_cues(cues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop repetitive moan/breath runs and high-density isolated moans."""
    n = len(cues)
    if n == 0:
        return []

    labels: list[VocalisationClass] = []
    token_counts: list[int] = []
    starts: list[float] = []
    ends: list[float] = []

    for cue in cues:
        starts.append(float(cue.get("start", 0.0)))
        ends.append(float(cue.get("end", 0.0)))
        if cue.get("continues_from_previous") or cue.get("continues_into_next"):
            labels.append("other")
            token_counts.append(0)
        else:
            lb, cnt = classify_vocalisation_text(str(cue.get("text") or ""))
            labels.append(lb)
            token_counts.append(cnt)

    order = sorted(range(n), key=lambda idx: (starts[idx], ends[idx]))

    runs: list[list[int]] = []
    current: list[int] = []
    last_q_end: float | None = None
    for i in order:
        lb = labels[i]
        if lb not in _RUN_ELIGIBLE_CLASSES:
            if current:
                runs.append(current)
                current = []
            last_q_end = (
                ends[i]
                if QUESTION_MARK_RE.search(str(cues[i].get("text") or ""))
                else None
            )
            continue

        if (
            lb == "un"
            and last_q_end is not None
            and (starts[i] - last_q_end) <= QUESTION_ANSWER_GUARD_GAP_S
        ):
            if current:
                runs.append(current)
                current = []
            last_q_end = None
            continue

        if not current:
            current = [i]
        elif (starts[i] - ends[current[-1]]) <= MAX_RUN_GAP_S:
            current.append(i)
        else:
            runs.append(current)
            current = [i]
    if current:
        runs.append(current)

    dropped_by_run: set[int] = set()
    for run in runs:
        run_labels = [labels[idx] for idx in run]
        has_explicit_moan = any(lb in _EXPLICIT_MOAN_CLASSES for lb in run_labels)
        total_tokens = sum(token_counts[idx] for idx in run)

        if has_explicit_moan and (
            len(run) >= MIN_MIXED_RUN_CUES
            or (len(run) == 1 and total_tokens >= MIN_SINGLE_CUE_REPEAT_TOKENS)
            or (len(run) == 2 and total_tokens >= MIN_PAIR_CUE_REPEAT_TOKENS)
        ):
            dropped_by_run.update(run)
        elif all(lb == "un" for lb in run_labels) and len(run) >= MIN_PURE_BACKCHANNEL_RUN_CUES:
            _mark_same_speaker_subruns(cues, run, MIN_PURE_BACKCHANNEL_RUN_CUES, dropped_by_run)
        elif all(lb == "e" for lb in run_labels) and len(run) >= MIN_PURE_BACKCHANNEL_RUN_CUES:
            _mark_same_speaker_subruns(cues, run, MIN_PURE_BACKCHANNEL_RUN_CUES, dropped_by_run)

    dropped = set(dropped_by_run)
    lo = 0
    hi = 0
    win_explicit = 0
    win_run_dropped = 0

    for i in order:
        t_i = starts[i]
        while hi < n and starts[order[hi]] <= t_i + DENSE_WINDOW_HALF_S:
            idx_hi = order[hi]
            if labels[idx_hi] in _EXPLICIT_MOAN_CLASSES:
                win_explicit += 1
            if idx_hi in dropped_by_run:
                win_run_dropped += 1
            hi += 1
        while lo < hi and starts[order[lo]] < t_i - DENSE_WINDOW_HALF_S:
            idx_lo = order[lo]
            if labels[idx_lo] in _EXPLICIT_MOAN_CLASSES:
                win_explicit -= 1
            if idx_lo in dropped_by_run:
                win_run_dropped -= 1
            lo += 1

        if i in dropped or labels[i] != "moan_core":
            continue
        win_total = hi - lo
        if win_run_dropped >= DENSE_WINDOW_MIN_DROPPED_CUES or (
            win_explicit >= DENSE_WINDOW_MIN_EXPLICIT_MOANS
            and (win_explicit / float(max(win_total, 1))) >= DENSE_WINDOW_MIN_EXPLICIT_RATIO
        ):
            dropped.add(i)

    if not dropped:
        return list(cues)
    return [cue for idx, cue in enumerate(cues) if idx not in dropped]


# ---------------------------------------------------------------------------
# Rule-based Japanese sentence/clause cue planner and timeline normalizer
# ---------------------------------------------------------------------------

_BRACKET_PAIRS: dict[str, str] = {
    "「": "」",
    "『": "』",
    "（": "）",
    "(": ")",
    "【": "】",
    "“": "”",
}
_CLOSERS = frozenset(_BRACKET_PAIRS.values())
_SENTENCE_END_CHARS = frozenset("。！？!?")
_TRAILING_PARTICLES = frozenset("。！？!?…〜～ー」』）)”")

_CLAUSE_CONNECTIVE_RE = re.compile(
    r"(?:けれども|けれど|だけど|けど|から|ので|のに|たら|なら|ても|でも|し、|て、|で、|が、|、|[ 　]+)"
)
_DECORATION_ONLY_RE = re.compile(r"^[\s\W_♪♫♬♩〜～ー…・。、！？!?,.\-—―()（）「」『』]+$")
_STRAY_MOSS_MARKER_RE = re.compile(
    r"\[+\s*\d+(?::\d{1,2}){0,2}(?:\.\d+)?s?\s*\]+"
    r"(?:\s*\[+(?!\s*\d+(?::\d{1,2}){0,2}(?:\.\d+)?s?\s*\])[^\[\]\r\n]{1,48}?\]+)?"
    r"|\[\s*\d+(?::\d{1,2}){0,2}(?:\.\d*)?\s*$"
)

MIN_CUE_GAP_S = 0.083  # 2 frames at 24 fps


def is_decoration_only(text: str) -> bool:
    cleaned = str(text or "").strip()
    if not cleaned:
        return True
    if _DECORATION_ONLY_RE.match(cleaned):
        return True
    return not any(unicodedata.category(ch)[0] in ("L", "N") for ch in cleaned)


def _char_timing_weight(ch: str) -> float:
    if ch in "。！？!?":
        return 2.6
    if ch in "、，":
        return 1.6
    if ch == "…":
        return 1.5
    if ch.isspace():
        return 0.4
    if ch.isascii():
        return 0.6
    return 1.0


def _bracket_depths(text: str) -> list[int]:
    n = len(text)
    delta = [0] * (n + 1)
    stack: list[tuple[str, int]] = []
    for idx, ch in enumerate(text):
        if ch in _BRACKET_PAIRS:
            stack.append((_BRACKET_PAIRS[ch], idx))
        elif ch in _CLOSERS:
            for pos in range(len(stack) - 1, -1, -1):
                if stack[pos][0] == ch:
                    _, open_idx = stack[pos]
                    del stack[pos:]
                    delta[open_idx + 1] += 1
                    delta[idx + 1] -= 1
                    break
    depths = [0] * (n + 1)
    cur = 0
    for i in range(n + 1):
        cur += delta[i]
        depths[i] = cur
    return depths


def split_japanese_sentences(text: str) -> list[str]:
    """Split a turn into complete sentences at top-level `。！？` boundaries."""
    src = str(text or "").strip()
    if not src:
        return []
    depths = _bracket_depths(src)
    cuts: list[int] = [0]
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in _SENTENCE_END_CHARS and depths[i + 1] == 0:
            j = i + 1
            while j < n and src[j] in _TRAILING_PARTICLES:
                j += 1
            if 0 < j < n:
                cuts.append(j)
            i = j
            continue
        i += 1
    cuts.append(n)
    out = [src[cuts[k] : cuts[k + 1]].strip() for k in range(len(cuts) - 1)]
    return [part for part in out if part and not is_decoration_only(part)]


def _clause_cut_candidates(text: str) -> list[int]:
    depths = _bracket_depths(text)
    candidates: set[int] = set()
    for match in _CLAUSE_CONNECTIVE_RE.finditer(text):
        end = match.end()
        if 4 <= end <= len(text) - 4 and depths[end] == 0:
            candidates.add(end)
    return sorted(candidates)


def _force_split_extreme_piece(
    text: str,
    *,
    hard_max_chars: int,
    target_chars: int,
) -> list[str]:
    remaining = text.strip()
    if len(remaining) <= hard_max_chars:
        return [remaining] if remaining else []
    out: list[str] = []
    step = max(24, min(hard_max_chars, target_chars))
    while len(remaining) > hard_max_chars:
        hi = min(len(remaining) - 8, hard_max_chars)
        lo = max(8, min(hi, step // 2))
        cut: int | None = None
        best_dist = 10**9
        for idx in range(lo, hi + 1):
            ch = remaining[idx - 1]
            nxt = remaining[idx]
            is_soft = ch.isspace() or ch in "、。！？!?…・,.;:"
            is_script_change = (
                "\u3041" <= ch <= "\u309f"
                and not ("\u3041" <= nxt <= "\u309f")
                and nxt not in _TRAILING_PARTICLES
            )
            if is_soft or is_script_change:
                penalty = 0 if is_soft else 6
                dist = abs(idx - step) + penalty
                if dist < best_dist:
                    best_dist = dist
                    cut = idx
        if cut is None:
            cut = min(step, hi)
        head = remaining[:cut].strip()
        if head:
            out.append(head)
        remaining = remaining[cut:].strip()
    if remaining:
        out.append(remaining)
    return out


def split_long_japanese_sentence(
    text: str,
    duration_s: float,
    *,
    max_chars: int = 32,
    max_duration_s: float = 7.0,
) -> list[str]:
    """Split an overlong single sentence at safe Japanese clause boundaries."""
    src = text.strip()
    hard_max = max(120, int(max_chars) * 4)
    if len(src) <= max_chars and duration_s <= max_duration_s:
        return [src]

    char_chunks = max(1, (len(src) + max_chars - 1) // max_chars)
    dur_chunks = max(
        1, int(duration_s // max_duration_s) + (1 if duration_s > max_duration_s else 0)
    )
    target_parts = max(char_chunks, dur_chunks)
    if target_parts <= 1:
        return _force_split_extreme_piece(
            src, hard_max_chars=hard_max, target_chars=max_chars * 2
        )

    cands = _clause_cut_candidates(src)
    if not cands:
        return _force_split_extreme_piece(
            src, hard_max_chars=hard_max, target_chars=max_chars * 2
        )

    ideal_step = len(src) / float(target_parts)
    chosen: list[int] = []
    last_cut = 0
    for k in range(1, target_parts):
        goal = ideal_step * k
        valid = [c for c in cands if c >= last_cut + 5 and len(src) - c >= 5]
        if not valid:
            break
        best = min(valid, key=lambda c: abs(c - goal))
        if best - last_cut > max_chars * 1.6:
            earlier = [c for c in valid if c - last_cut <= max_chars * 1.25]
            if earlier:
                best = earlier[-1]
        chosen.append(best)
        last_cut = best

    if not chosen:
        return _force_split_extreme_piece(
            src, hard_max_chars=hard_max, target_chars=max_chars * 2
        )

    points = [0, *chosen, len(src)]
    raw_parts = [
        src[points[i] : points[i + 1]].strip()
        for i in range(len(points) - 1)
        if src[points[i] : points[i + 1]].strip()
    ]
    bounded: list[str] = []
    for part in raw_parts:
        bounded.extend(
            _force_split_extreme_piece(
                part, hard_max_chars=hard_max, target_chars=max_chars * 2
            )
        )
    return bounded


def _allocate_proportional_spans(
    parts: list[str],
    start_s: float,
    end_s: float,
) -> list[tuple[float, float]]:
    if not parts:
        return []
    if len(parts) == 1:
        return [(start_s, end_s)]
    total_dur = max(0.05 * len(parts), end_s - start_s)
    weights = [max(1.0, sum(_char_timing_weight(ch) for ch in p)) for p in parts]
    weight_sum = sum(weights)
    spans: list[tuple[float, float]] = []
    cursor = start_s
    for idx, w in enumerate(weights):
        if idx == len(parts) - 1:
            nxt = max(cursor + 0.05, end_s)
        else:
            nxt = cursor + total_dur * (w / weight_sum)
        spans.append((round(cursor, 4), round(nxt, 4)))
        cursor = nxt
    return spans


def _merge_simultaneous_speakers(raw_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not raw_segments:
        return []
    merged: list[dict[str, Any]] = []
    i = 0
    n = len(raw_segments)
    while i < n:
        curr = dict(raw_segments[i])
        if i + 1 < n:
            nxt = raw_segments[i + 1]
            c_spk = str(curr.get("speaker") or "")
            n_spk = str(nxt.get("speaker") or "")
            same_onset = abs(float(nxt["start"]) - float(curr["start"])) <= 0.15
            overlaps = float(curr["end"]) > float(nxt["start"]) + 0.25
            if same_onset and overlaps and c_spk and n_spk and c_spk != n_spk:
                c_txt = str(curr["text"]).strip()
                n_txt = str(nxt["text"]).strip()
                if len(c_txt) <= 26 and len(n_txt) <= 26:
                    merged.append(
                        {
                            "start": min(float(curr["start"]), float(nxt["start"])),
                            "end": max(float(curr["end"]), float(nxt["end"])),
                            "speaker": f"{c_spk}+{n_spk}",
                            "text": f"— {c_txt}\n— {n_txt}",
                            "dual_speaker": True,
                        }
                    )
                    i += 2
                    continue
        merged.append(curr)
        i += 1
    return merged


def plan_source_cues(
    asr_segments: list[dict[str, Any]],
    *,
    max_source_chars: int = 32,
    max_display_s: float = 7.0,
    min_duration_s: float = 0.6,
    linger_s: float = 0.35,
    filter_vocalisations: bool = False,
) -> list[dict[str, Any]]:
    """Convert raw speaker-attributed segments into clean, non-overlapping cues."""
    filtered = []
    for seg in asr_segments:
        cleaned_text = _STRAY_MOSS_MARKER_RE.sub("", str(seg.get("text") or "")).strip()
        if is_decoration_only(cleaned_text):
            continue
        filtered.append(
            {
                "start": max(0.0, float(seg.get("start", 0.0))),
                "end": max(float(seg.get("start", 0.0)), float(seg.get("end", 0.0))),
                "speaker": str(seg.get("speaker") or "").strip(),
                "text": cleaned_text,
            }
        )
    if not filtered:
        return []

    filtered.sort(key=lambda item: (item["start"], item["end"]))
    co_merged = _merge_simultaneous_speakers(filtered)

    planned: list[dict[str, Any]] = []
    for seg in co_merged:
        if seg.get("dual_speaker"):
            planned.append(
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "speaker": seg["speaker"],
                    "text": seg["text"],
                    "dual_speaker": True,
                    "continues_from_previous": False,
                    "continues_into_next": False,
                }
            )
            continue

        sentences = split_japanese_sentences(seg["text"])
        if not sentences:
            continue
        sent_spans = _allocate_proportional_spans(sentences, seg["start"], seg["end"])

        for sent, (s_start, s_end) in zip(sentences, sent_spans):
            clauses = split_long_japanese_sentence(
                sent,
                max(0.0, s_end - s_start),
                max_chars=max_source_chars,
                max_duration_s=max_display_s,
            )
            clause_spans = _allocate_proportional_spans(clauses, s_start, s_end)
            for c_idx, (clause, (c_start, c_end)) in enumerate(zip(clauses, clause_spans)):
                if is_decoration_only(clause):
                    continue
                planned.append(
                    {
                        "start": c_start,
                        "end": c_end,
                        "speaker": seg["speaker"],
                        "text": clause,
                        "dual_speaker": False,
                        "continues_from_previous": c_idx > 0,
                        "continues_into_next": c_idx < len(clauses) - 1,
                    }
                )

    if filter_vocalisations and planned:
        planned = filter_vocalisation_cues(planned)

    if not planned:
        return []

    if len(planned) > 1:
        indexed = list(enumerate(planned))
        indexed.sort(
            key=lambda pair: (float(pair[1]["start"]), float(pair[1]["end"]), pair[0])
        )
        planned = [cue for _, cue in indexed]
        orig_order = [orig_i for orig_i, _ in indexed]
        for idx, cue in enumerate(planned):
            if cue.get("continues_from_previous") and (
                idx == 0 or orig_order[idx - 1] != orig_order[idx] - 1
            ):
                cue["continues_from_previous"] = False
            if cue.get("continues_into_next") and (
                idx + 1 >= len(planned) or orig_order[idx + 1] != orig_order[idx] + 1
            ):
                cue["continues_into_next"] = False

    n_cues = len(planned)
    for idx, cue in enumerate(planned):
        start = float(cue["start"])
        end = max(start + 0.12, float(cue["end"]))
        desired_end = max(end + max(0.0, linger_s), start + max(0.15, min_duration_s))

        if idx + 1 < n_cues:
            next_start = float(planned[idx + 1]["start"])
            if next_start <= start + 0.12:
                next_end = max(next_start + 0.24, float(planned[idx + 1]["end"]))
                mid = round((start + next_end) * 0.5, 4)
                end = max(start + 0.12, mid - MIN_CUE_GAP_S * 0.5)
                planned[idx + 1]["start"] = round(end + MIN_CUE_GAP_S, 4)
            else:
                ceiling = max(start + 0.12, next_start - MIN_CUE_GAP_S)
                end = min(desired_end, ceiling)
                if next_start < end + MIN_CUE_GAP_S:
                    planned[idx + 1]["start"] = round(end + MIN_CUE_GAP_S, 4)
        else:
            end = desired_end

        cue["id"] = idx
        cue["start"] = round(start, 3)
        cue["end"] = round(max(start + 0.12, end), 3)

    return planned


def plan_jav_asr_data(
    asr_data: ASRData,
    *,
    filter_vocalisations: bool = True,
    max_source_chars: int = 32,
    max_display_s: float = 7.0,
    min_duration_s: float = 0.6,
    linger_s: float = 0.35,
    keep_speaker_labels: bool = False,
) -> ASRData:
    """Apply the JAV rule-based planner & moan filter to an ``ASRData`` object."""
    raw_segments: list[dict[str, Any]] = []
    for seg in asr_data.segments:
        speaker, cleaned = extract_speaker_and_text(seg.text)
        if not cleaned:
            continue
        raw_segments.append(
            {
                "start": max(0.0, seg.start_time / 1000.0),
                "end": max(seg.start_time / 1000.0, seg.end_time / 1000.0),
                "speaker": speaker,
                "text": cleaned,
            }
        )
    cues = plan_source_cues(
        raw_segments,
        max_source_chars=max_source_chars,
        max_display_s=max_display_s,
        min_duration_s=min_duration_s,
        linger_s=linger_s,
        filter_vocalisations=filter_vocalisations,
    )
    out_segments: list[ASRDataSeg] = []
    for cue in cues:
        text = str(cue["text"]).strip()
        if not text:
            continue
        if keep_speaker_labels and not cue.get("dual_speaker") and cue.get("speaker"):
            text = f"({cue['speaker']}) {text}"
        out_segments.append(
            ASRDataSeg(
                text,
                int(round(float(cue["start"]) * 1000)),
                int(round(float(cue["end"]) * 1000)),
            )
        )
    return ASRData(out_segments)
