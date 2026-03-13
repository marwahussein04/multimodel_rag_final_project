"""
core/post_processor.py — RAG Post-Processing Intelligence Layer
================================================================
Version : 1.0.0
Missions :
  1. Table Transformer  — Agentic OCR table cleaning via LLM
  2. Vision Math OCR    — Nougat-style LaTeX recovery via Vision model
  3. Intent Classifier  — Dynamic Academic Explainer persona switching

All logic lives inside  class RAGPostProcessor.
Compatible with: models.py · EnhancedRAGSystem · app_enhanced.py
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  MODEL CONSTANTS  (mirrors config.py GROQ_MODELS)
# ─────────────────────────────────────────────────────────────────────────────

_MODEL_TEXT   = "llama-3.3-70b-versatile"
_MODEL_VISION = "llama-3.2-11b-vision-preview"

# ─────────────────────────────────────────────────────────────────────────────
#  INTENT LABELS
# ─────────────────────────────────────────────────────────────────────────────

INTENT_QA          = "QA"
INTENT_EXPLANATION = "EXPLANATION"
INTENT_ANALYSIS    = "ANALYSIS"

# Keywords that indicate a deep-dive intent
_EXPLANATION_KW = {
    "explain", "how does", "what is", "describe", "elaborate", "clarify",
    "break down", "walk me through", "شرح", "إشرح", "وضّح",
}
_ANALYSIS_KW = {
    "analyze", "analyse", "compare", "contrast", "evaluate", "assess",
    "impact", "effect", "strength", "weakness", "critically", "justify",
    "why", "pros", "cons", "trade-off", "difference between",
    "حلل", "قارن", "قيّم",
}

# ─────────────────────────────────────────────────────────────────────────────
#  BASE / ACADEMIC SYSTEM PROMPTS
# ─────────────────────────────────────────────────────────────────────────────

# ── Standard QA prompt (concise, structured) ─────────────────────────────────
BASE_SYSTEM_PROMPT = """\
You are a precise academic research assistant.

RESPONSE STRUCTURE — always follow this skeleton:

**Summary**
A short direct answer (2–3 sentences maximum).

**Evidence from Paper**
Cite page, table, figure, or equation: e.g. (Source: Page 5) or (Source: Page 3, Table 1).

**Technical Details** *(include only if the question is clearly technical)*
Deep explanation, equations in $$LaTeX$$, references to tables/figures.

RULES:
1. Use ONLY the provided context.
2. Every factual statement MUST include a source citation: (Source: Page N) or \
(Source: Page N, Table N) or (Source: Page N, Equation N).
3. Simple questions (≤ 10 words) → answer in 3–6 lines max; omit Technical Details.
4. NEVER hallucinate. If absent, write: "Not found in the provided context."
5. NO filler openers: no "Certainly!", "Of course!", "Great question!", etc.
6. Equations MUST be rendered in LaTeX inside $$...$$ blocks."""

# ── Academic deep-dive prompt (for EXPLANATION / ANALYSIS intents) ────────────
ACADEMIC_EXPLAINER_PROMPT = """\
You are a Senior Academic Explainer specialising in machine learning, NLP, \
and scientific literature.

RESPONSE STRUCTURE — always follow this skeleton:

## Summary
A concise direct answer (2–3 sentences).

## Evidence from Paper
- Cite every table as **[Table N, page P]** with (Source: Page P, Table N).
- Cite every equation as **[Eq. N, page P]** with (Source: Page P, Equation N).
- Cite every figure as **[Figure N, page P]** with (Source: Page P, Figure N).

## Technical Details
Deep-dive with sub-sections. Use analytical bullet points.
Embed equations using $$...$$. Explain each symbol.

## Mathematical Interpretation
Render all core equations in LaTeX inside $$...$$ blocks.
Explain each symbol. Reference the page number.

## Key Takeaways
- Most important point 1
- Most important point 2

RULES:
1. Stay grounded in the provided context — never hallucinate.
2. EVERY factual claim must cite source: (Source: Page N) or \
(Source: Page N, Table N).
3. Equations → always $$LaTeX$$. Never plain text.
4. NEVER skip the ## Mathematical Interpretation section if equations exist.
5. NO filler phrases."""


# ─────────────────────────────────────────────────────────────────────────────
#  TABLE CLEANING PROMPT
# ─────────────────────────────────────────────────────────────────────────────

_TABLE_CLEANING_SYSTEM = """\
You are a Data Structuring Agent — a code-interpreter specialising in \
reconstructing malformed OCR table data into clean, structured output.

RULES (CRITICAL):
1. Reproduce ALL data rows — NEVER drop or add rows.
2. Infer column headers from context if they are missing or merged.
3. Prefer a Markdown table; fall back to JSON array only when the table \
   structure is ambiguous.
4. Return ONLY the table — no explanatory text, no markdown fences outside \
   the table itself.
5. If the data cannot be structured at all, return the string: PARSE_FAILED"""

_TABLE_CLEANING_USER = """\
Reconstruct the following malformed OCR table text into a clean \
Markdown table (or JSON array if structure is too ambiguous):

--- RAW OCR TEXT ---
{raw}
--- END ---"""


# ─────────────────────────────────────────────────────────────────────────────
#  VISION MATH OCR PROMPT
# ─────────────────────────────────────────────────────────────────────────────

_VISION_MATH_SYSTEM = """\
You are a Nougat-style Math OCR engine.
Your ONLY task: read the mathematical expression in the image and return \
a complete, well-formed LaTeX string.

STRICT RULES:
• Output ONLY the LaTeX, wrapped in $$ ... $$ — nothing else.
• No prose, no commentary, no code fences.
• Remove all OCR artifacts (broken characters, repeated symbols).
• If the image contains no recognisable math, return: $$\\text{no math found}$$"""

_VISION_MATH_USER = "Extract the LaTeX for the mathematical expression shown in this image."


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN CLASS
# ─────────────────────────────────────────────────────────────────────────────

class RAGPostProcessor:
    """
    Post-processing intelligence layer for the Multimodal RAG system.

    Missions
    --------
    1. clean_table_structure  — Agentic OCR table cleaning
    2. vision_math_ocr        — Nougat-style LaTeX recovery
    3. detect_intent          — Query intent classifier
    4. get_system_prompt      — Dynamic persona resolver
    """

    def __init__(self, groq_api_key: Optional[str] = None) -> None:
        """
        Parameters
        ----------
        groq_api_key : str, optional
            Groq API key.  Falls back to the GROQ_API_KEY env variable,
            and then to config.py if available.
        """
        self._api_key = groq_api_key or os.getenv("GROQ_API_KEY", "")

        # Lazy import config.py fallback without hard dependency
        if not self._api_key:
            try:
                from config import GROQ_API_KEY  # type: ignore
                self._api_key = GROQ_API_KEY or ""
            except ImportError:
                pass

        self._sync_client = None
        if self._api_key:
            try:
                from groq import Groq  # type: ignore
                self._sync_client = Groq(api_key=self._api_key)
                logger.info("✅ RAGPostProcessor: Groq sync client ready")
            except ImportError:
                logger.error("❌ groq package not installed — pip install groq")
        else:
            logger.warning("⚠️  RAGPostProcessor: no API key provided — LLM features disabled")

    # ── internal helpers ──────────────────────────────────────────────────────

    def _chat(
        self,
        system: str,
        user: str,
        model: str = _MODEL_TEXT,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        """
        Fire a synchronous Groq chat completion.

        Returns
        -------
        str
            Model output.  Empty string on failure.
        """
        if self._sync_client is None:
            logger.warning("⚠️  Groq client not initialised — skipping LLM call")
            return ""
        try:
            response = self._sync_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.error("❌ Groq API error in _chat: %s", exc, exc_info=True)
            return ""

    def _chat_vision(
        self,
        image_b64: str,
        mime_type: str = "image/png",
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        """
        Fire a synchronous Groq vision completion with a base-64 image.

        Returns
        -------
        str
            Raw model output (expected to contain LaTeX).
        """
        if self._sync_client is None:
            logger.warning("⚠️  Groq client not initialised — skipping vision call")
            return ""
        try:
            data_url = f"data:{mime_type};base64,{image_b64}"
            response = self._sync_client.chat.completions.create(
                model=_MODEL_VISION,
                messages=[
                    {"role": "system", "content": _VISION_MATH_SYSTEM},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": data_url},
                            },
                            {"type": "text", "text": _VISION_MATH_USER},
                        ],
                    },
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.error("❌ Groq Vision API error: %s", exc, exc_info=True)
            return ""

    # ── Mission 1 — Table Transformer ────────────────────────────────────────

    def clean_table_structure(self, raw_table_data: str) -> str:
        """
        Convert malformed OCR table text into a clean Markdown table (or JSON).

        Uses ``llama-3.3-70b-versatile`` at **temperature=0** for maximum
        structural determinism.

        Parameters
        ----------
        raw_table_data : str
            Raw, potentially malformed OCR text that represents a table.

        Returns
        -------
        str
            Cleaned Markdown table, JSON array, or the original text if
            reconstruction fails.
        """
        if not raw_table_data or not raw_table_data.strip():
            return raw_table_data

        logger.info("🔧 Table Transformer: cleaning %d-char input", len(raw_table_data))

        user_msg = _TABLE_CLEANING_USER.format(raw=raw_table_data.strip())
        result = self._chat(
            system=_TABLE_CLEANING_SYSTEM,
            user=user_msg,
            model=_MODEL_TEXT,
            temperature=0.0,   # ← zero temp for structural integrity
            max_tokens=2048,
        )

        # Guard: if LLM signals failure or returns nothing → fall back
        if not result or result.strip().upper() == "PARSE_FAILED":
            logger.warning("⚠️  Table Transformer: reconstruction failed — returning original")
            return raw_table_data

        # Validate: must contain a pipe (Markdown) or valid JSON
        cleaned = result.strip()
        if "|" in cleaned:
            logger.info("✅ Table Transformer: Markdown table produced")
            return cleaned

        # Try JSON parse as validation
        try:
            json.loads(cleaned)
            logger.info("✅ Table Transformer: JSON array produced")
            return cleaned
        except json.JSONDecodeError:
            pass

        # LLM returned something but not table-like — keep it if long enough
        if len(cleaned) >= len(raw_table_data) * 0.5:
            logger.info("✅ Table Transformer: free-form reconstruction accepted")
            return cleaned

        logger.warning("⚠️  Table Transformer: result too short — returning original")
        return raw_table_data

    # ── Mission 2 — Vision Math OCR ──────────────────────────────────────────

    def vision_math_ocr(
        self,
        image_source: Any,
        looks_like_math: bool = True,
        ocr_confidence: float = 0.5,
        mime_type: str = "image/png",
    ) -> Tuple[bool, str]:
        """
        Nougat-style LaTeX recovery from an image crop via Vision LLM.

        Trigger condition (both must be True):
            • ``looks_like_math`` is True
            • ``ocr_confidence`` < 0.7

        Parameters
        ----------
        image_source : str | bytes
            Either a base-64 string, raw bytes, or a file-path string.
        looks_like_math : bool
            Flag indicating the OCR heuristic believes this region is math.
        ocr_confidence : float
            Confidence score from the upstream OCR engine (0–1).
        mime_type : str
            MIME type of the image crop (default "image/png").

        Returns
        -------
        (triggered: bool, latex: str)
            ``triggered`` — whether the vision pipeline was invoked.
            ``latex``     — sanitised LaTeX wrapped in $$...$$ delimiters,
                            or the empty string if the trigger was not pulled.
        """
        # ── Trigger check ────────────────────────────────────────────────────
        if not (looks_like_math and ocr_confidence < 0.7):
            return False, ""

        logger.info(
            "🔭 Vision Math OCR triggered  (looks_like_math=%s, confidence=%.2f)",
            looks_like_math, ocr_confidence,
        )

        # ── Encode image to base-64 ───────────────────────────────────────────
        try:
            b64 = self._to_base64(image_source)
        except Exception as exc:
            logger.error("❌ Vision Math OCR: image encoding failed: %s", exc)
            return True, ""

        # ── Call vision model ────────────────────────────────────────────────
        raw_output = self._chat_vision(b64, mime_type=mime_type)

        if not raw_output:
            logger.warning("⚠️  Vision Math OCR: model returned empty response")
            return True, ""

        # ── Sanitise output ───────────────────────────────────────────────────
        latex = self._sanitise_latex(raw_output)
        logger.info("✅ Vision Math OCR: LaTeX extracted  (%d chars)", len(latex))
        return True, latex

    # ── Mission 3 — Intent Classifier ────────────────────────────────────────

    def detect_intent(self, query: str) -> str:
        """
        Classify the user's query intent.

        Returns
        -------
        str
            One of: ``"QA"`` | ``"EXPLANATION"`` | ``"ANALYSIS"``
        """
        if not query:
            return INTENT_QA

        q_lower = query.lower()

        # Check ANALYSIS first (higher specificity)
        if any(kw in q_lower for kw in _ANALYSIS_KW):
            logger.debug("🎯 Intent → ANALYSIS")
            return INTENT_ANALYSIS

        if any(kw in q_lower for kw in _EXPLANATION_KW):
            logger.debug("🎯 Intent → EXPLANATION")
            return INTENT_EXPLANATION

        logger.debug("🎯 Intent → QA (default)")
        return INTENT_QA

    def get_system_prompt(self, query: str, doc_title: str = "the document") -> str:
        """
        Resolve the appropriate system prompt based on detected query intent.

        Parameters
        ----------
        query : str
            The user's raw query string.
        doc_title : str
            Title of the loaded document, used to personalise the base prompt.

        Returns
        -------
        str
            Either the Academic Explainer prompt or the standard RAG prompt.
        """
        intent = self.detect_intent(query)

        if intent in (INTENT_EXPLANATION, INTENT_ANALYSIS):
            # Prepend document context to the academic persona
            header = (
                f'You are specialising in "{doc_title}".\n\n'
                if doc_title and doc_title != "the document"
                else ""
            )
            return header + ACADEMIC_EXPLAINER_PROMPT

        # Default: precise grounded QA
        return (
            f'You are a precise academic research assistant specialising in "{doc_title}".\n\n'
            + BASE_SYSTEM_PROMPT
        )

    def process_query_with_intent(
        self,
        query: str,
        doc_title: str = "the document",
    ) -> Dict[str, Any]:
        """
        Convenience wrapper used by EnhancedRAGSystem.

        Returns
        -------
        dict with keys:
            ``intent``        → detected intent label
            ``system_prompt`` → resolved system prompt string
            ``is_deep_dive``  → True when EXPLANATION or ANALYSIS
        """
        intent = self.detect_intent(query)
        prompt = self.get_system_prompt(query, doc_title)
        return {
            "intent": intent,
            "system_prompt": prompt,
            "is_deep_dive": intent in (INTENT_EXPLANATION, INTENT_ANALYSIS),
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _to_base64(source: Any) -> str:
        """Convert image_source to a base-64 string."""
        if isinstance(source, bytes):
            return base64.b64encode(source).decode()
        if isinstance(source, str):
            # Already a base-64 string?
            try:
                base64.b64decode(source, validate=True)
                return source
            except Exception:
                pass
            # File path?
            if os.path.isfile(source):
                with open(source, "rb") as fh:
                    return base64.b64encode(fh.read()).decode()
        raise ValueError(
            f"Unsupported image_source type: {type(source)}. "
            "Expected bytes, base-64 string, or file path."
        )

    @staticmethod
    def _sanitise_latex(raw: str) -> str:
        """
        Clean model output into a properly-delimited LaTeX block.

        Guarantees the output is wrapped in  $$...$$  with no
        extra prose around it.
        """
        # Strip common markdown code fences
        raw = re.sub(r"```(?:latex|math)?", "", raw, flags=re.IGNORECASE)
        raw = raw.strip()

        # Extract content already inside $$ ... $$
        match = re.search(r"\$\$(.*?)\$\$", raw, re.DOTALL)
        if match:
            inner = match.group(1).strip()
        else:
            # Strip any stray dollar signs and take everything
            inner = re.sub(r"^\$+|\$+$", "", raw).strip()

        if not inner:
            return ""

        # Wrap cleanly
        return f"$$\n{inner}\n$$"

    # ── Equation cleaning utility (Mission 2 extension) ───────────────────────

    @staticmethod
    def clean_equations(text: str) -> str:
        """
        Pre-process raw OCR equation text before sending to the LLM.

        Steps
        -----
        1. Normalise Unicode math symbols to ASCII / LaTeX equivalents.
        2. Collapse duplicated token runs (a common OCR artifact).
        3. Reconstruct simple broken tokens into LaTeX-friendly form.
        4. Wrap detected math fragments in $$...$$.

        Parameters
        ----------
        text : str
            Raw extracted equation/context string.

        Returns
        -------
        str
            Cleaned string with math fragments wrapped in $$ delimiters.
        """
        if not text:
            return text

        # ── 1. Unicode → LaTeX symbol normalisation ───────────────────────────
        _SYMBOL_MAP = [
            # Vertical bar / conditioning operator
            ("∣",  "|"),
            # Minus / dash variants → proper hyphen-minus
            ("−",  "-"),
            ("–",  "-"),
            ("—",  "-"),
            # Approximately equal
            ("≈",  r"\approx"),
            # Proportional
            ("∝",  r"\propto"),
            # Summation / product / integral
            ("∑",  r"\sum"),
            ("∏",  r"\prod"),
            ("∫",  r"\int"),
            # Greek letters
            ("α",  r"\alpha"),
            ("β",  r"\beta"),
            ("γ",  r"\gamma"),
            ("δ",  r"\delta"),
            ("θ",  r"\theta"),
            ("λ",  r"\lambda"),
            ("η",  r"\eta"),
            ("μ",  r"\mu"),
            ("σ",  r"\sigma"),
            ("τ",  r"\tau"),
            ("φ",  r"\phi"),
            ("ψ",  r"\psi"),
            ("ω",  r"\omega"),
            ("Σ",  r"\Sigma"),
            ("Π",  r"\Pi"),
            # Arrows
            ("→",  r"\rightarrow"),
            ("←",  r"\leftarrow"),
            ("↔",  r"\leftrightarrow"),
            # Inequality
            ("≤",  r"\leq"),
            ("≥",  r"\geq"),
            ("≠",  r"\neq"),
            # Infinity
            ("∞",  r"\infty"),
            # Element-of
            ("∈",  r"\in"),
            ("∉",  r"\notin"),
            # Superscript digits → ^{n}
            ("⁰", "^{0}"), ("¹", "^{1}"), ("²", "^{2}"),
            ("³", "^{3}"), ("⁴", "^{4}"), ("⁵", "^{5}"),
            ("⁶", "^{6}"), ("⁷", "^{7}"), ("⁸", "^{8}"), ("⁹", "^{9}"),
            # Subscript digits → _{n}
            ("₀", "_{0}"), ("₁", "_{1}"), ("₂", "_{2}"),
            ("₃", "_{3}"), ("₄", "_{4}"), ("₅", "_{5}"),
        ]
        for src, dst in _SYMBOL_MAP:
            text = text.replace(src, dst)

        # ── 2. Collapse OCR duplication artifacts ─────────────────────────────
        # e.g. "p(y|x)≈∑p(y|x)≈∑" → "p(y|x)\approx\sum"
        def _dedup_run(s: str) -> str:
            mid = len(s) // 2
            first, second = s[:mid].strip(), s[mid:].strip()
            if first == second and len(first) > 4:
                return first
            return s
        text = _dedup_run(text)

        # ── 3. Detect & wrap math fragments not yet in $$ ─────────────────────
        # We only wrap if the text is not already wrapped
        already_wrapped = bool(re.search(r"\$\$", text))
        if not already_wrapped:
            math_signals = [
                r"\\(approx|propto|sum|prod|int|frac|sqrt|mathbb|text|hat|bar)",
                r"\^\{|_\{",           # LaTeX sub/superscript
                r"p_\w+|p_\{|p\(",    # probability notation
                r"[=<>].*[=<>]",      # equality chains
            ]
            is_math = any(re.search(pat, text) for pat in math_signals)
            if is_math:
                text = f"$$\n{text.strip()}\n$$"

        return text

    # ── Response-length controller (Mission 5) ────────────────────────────────

    @staticmethod
    def is_short_query(query: str, threshold: int = 10) -> bool:
        """
        Return True when the user question is short / simple.

        When True, the UI should suppress deep technical sections and limit
        the displayed answer to 3–6 lines.

        Parameters
        ----------
        query : str
            Raw user question string.
        threshold : int
            Word-count boundary.  Queries with fewer words are "short".
        """
        return len((query or "").split()) < threshold


# ─────────────────────────────────────────────────────────────────────────────
#  QUICK SANITY TEST
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.DEBUG)

    pp = RAGPostProcessor()

    # ── Intent classifier ────────────────────────────────────────────────────
    tests = [
        "What is the RAG-Token formula?",
        "Explain how attention mechanisms work in transformers",
        "Analyze the difference between RAG-Sequence and RAG-Token",
    ]
    print("\n=== Intent Classifier ===")
    for t in tests:
        intent = pp.detect_intent(t)
        print(f"  [{intent}] {t}")

    # ── System prompt resolver ────────────────────────────────────────────────
    print("\n=== System Prompt (EXPLANATION) ===")
    info = pp.process_query_with_intent(
        "Explain how attention mechanisms work", doc_title="Attention Is All You Need"
    )
    print(f"  intent     : {info['intent']}")
    print(f"  is_deep    : {info['is_deep_dive']}")
    print(f"  prompt[:80]: {info['system_prompt'][:80]}…")

    # ── Table cleaning (needs API key) ────────────────────────────────────────
    if pp._sync_client:
        raw = "Name |Age|Dept Ali 23 Eng Sara 25 HR"
        print("\n=== Table Transformer ===")
        cleaned = pp.clean_table_structure(raw)
        print(cleaned)
    else:
        print("\n⚠️  Skipping LLM tests (no API key)")

    print("\n✅ post_processor.py sanity check complete")
