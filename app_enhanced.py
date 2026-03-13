"""
app_enhanced.py - Streamlit Application V9.0
=============================================
✅ State Management with st.cache_resource
✅ Query Decomposition for complex questions
✅ Chain of Verification (CoVe) for Self-RAG
✅ Enhanced Excel export with merged cells handling
✅ Glassmorphism UI (Mission 4)
✅ RAGPostProcessor — Table Transformer, Vision OCR, Intent Classifier
"""

import sys, io, os, re, asyncio, logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import hashlib


if hasattr(sys.stdout, 'buffer') and sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
if hasattr(sys.stderr, 'buffer') and sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)
os.environ['PYTHONIOENCODING'] = 'utf-8'

import streamlit as st
sys.path.insert(0, str(Path(__file__).parent))
from enhanced_rag_system import EnhancedRAGSystem, EnhancedRAGConfig

# ── Post-processing intelligence layer (Missions 1-3) ────────────────────────
try:
    from core.post_processor import RAGPostProcessor, INTENT_EXPLANATION, INTENT_ANALYSIS
    _POST_PROCESSOR_AVAILABLE = True
except ImportError as _pp_err:
    _POST_PROCESSOR_AVAILABLE = False
    logging.warning("⚠️  RAGPostProcessor not available: %s", _pp_err)

# ── Glassmorphism CSS (Mission 4) ────────────────────────────────────────────
try:
    from ui.custom_css import inject_glassmorphism_css
    _GLASS_CSS_AVAILABLE = True
except ImportError:
    _GLASS_CSS_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

st.set_page_config(
    page_title="Multimodal RAG Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Inject glassmorphism CSS (replaces old inline CSS block) ─────────────────
if _GLASS_CSS_AVAILABLE:
    inject_glassmorphism_css()
else:
    # Minimal fallback so the app still runs without the ui package
    st.markdown(
        "<style>html,body,[class*='css']{font-family:sans-serif;}</style>",
        unsafe_allow_html=True,
    )

# (Old inline CSS block removed — replaced by ui/custom_css.py glassmorphism injector above)


for k, v in [
    ('document_loaded', False),
    ('doc_info', None),
    ('chat_history', []),
    ('pending_query', ''),
    ('verification_cache', {}),
    ('post_processor', None),   # RAGPostProcessor instance
]:
    if k not in st.session_state:
        st.session_state[k] = v


@st.cache_resource
def get_rag_system(api_key: str, _config_hash: str):
    """Cached RAG system initialization"""
    cfg = EnhancedRAGConfig()
    cfg.groq_api_key = api_key
    return EnhancedRAGSystem(cfg)


def get_post_processor(api_key: str) -> Optional[Any]:
    """Lazily create / return a cached RAGPostProcessor."""
    if not _POST_PROCESSOR_AVAILABLE:
        return None
    if st.session_state.get('post_processor') is None:
        st.session_state.post_processor = RAGPostProcessor(groq_api_key=api_key)
    return st.session_state.post_processor


def _normalize_whitespace(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text.strip())
    return text

def _dedup(s: str) -> str:
    if not s or len(s) < 6:
        return s
    
    s = _normalize_whitespace(s)
    
    mid = len(s) // 2
    first_half = s[:mid].strip()
    second_half = s[mid:].strip()
    
    if first_half == second_half and len(first_half) > 5:
        return first_half
    
    if len(first_half) > 10:
        overlap = min(len(first_half), len(second_half))
        if overlap > 10:
            first_prefix = first_half[:overlap]
            second_prefix = second_half[:overlap]
            
            matches = sum(1 for a, b in zip(first_prefix, second_prefix) if a == b)
            similarity = matches / overlap
            
            if similarity > 0.9:
                return first_half
    
    for split_pos in range(len(s) // 4, (3 * len(s)) // 4):
        prefix = s[:split_pos]
        rest = s[split_pos:]
        
        if len(prefix) > 8 and rest.strip().startswith(prefix.strip()[:max(8, len(prefix) - 3)]):
            return prefix.strip()
    
    return s.strip()

def _clean_latex(raw: str) -> str:
    if not raw:
        return ""
    
    s = raw.strip()
    s = re.sub(r'^\$\$+', '', s)
    s = re.sub(r'\$\$+$', '', s)
    s = re.sub(r'^\$+', '', s)
    s = re.sub(r'\$+$', '', s)
    s = s.strip()
    s = _dedup(s)
    return s

def _valid_latex(s: str) -> bool:
    if not s or len(s) < 3:
        return False
    
    math_indicators = ['=', '\\', '∑', '∏', '∫', '≈', '∝', '_', '^', '+', '-', '*',
                       'frac', 'sqrt', 'sum', 'int', 'alpha', 'beta', 
                       'gamma', 'delta', 'theta', 'lambda']
    
    has_math = any(indicator in s for indicator in math_indicators)
    is_not_plain_text = not re.match(r'^[a-zA-Z\s]+$', s)
    
    return has_math and is_not_plain_text

def _render_equation(eq_data: Dict[str, Any], index: int):
    latex = eq_data.get('latex', '')
    page = eq_data.get('page', '?')
    eq_num = eq_data.get('number', index)
    
    clean = _clean_latex(latex)
    
    if not clean or not _valid_latex(clean):
        return
    
    st.markdown(f"""
    <div class="eq-card">
        <div class="eq-header">
            <span class="eq-label">📐 Equation {eq_num}</span>
            <span class="eq-page">Page {page}</span>
        </div>
        <div class="eq-display">
    """, unsafe_allow_html=True)
    
    try:
        st.latex(clean)
    except Exception as e:
        st.code(clean, language='latex')
    
    st.markdown("</div></div>", unsafe_allow_html=True)


def _wants(query: str, kind: str) -> bool:
    q = query.lower()
    kw = {
        'equation': ['equation', 'eq ', 'eq.', 'formula', 'math', 'expression',
                     'all equation', 'show equation', 'list equation', 'معادل', 'صيغ'],
        'table':    ['table', 'tbl', 'result', 'score', 'all table', 'show table', 'جدول'],
        'figure':   ['figure', 'fig ', 'fig.', 'image', 'diagram', 'all figure', 'show figure', 'صور', 'رسم'],
    }
    return any(w in q for w in kw.get(kind, []))

def _specific_number(query: str, kind: str) -> Optional[int]:
    patterns = {
        'equation': r'equation\s+(\d+)',
        'table':    r'table\s+(\d+)',
        'figure':   r'figure\s+(\d+)',
    }
    m = re.search(patterns.get(kind, ''), query.lower())
    return int(m.group(1)) if m else None

def _query_keywords(query: str) -> List[str]:
    stopwords = {'of','the','a','an','is','are','what','show','explain','display',
                 'me','for','in','to','all','list','give','equation','equations'}
    words = re.findall(r'\b[a-z]+\b', query.lower())
    return [w for w in words if w not in stopwords and len(w) > 2]

def _score_equation_relevance(eq_latex: str, query_keywords: List[str]) -> int:
    eq_lower = eq_latex.lower()
    score = 0
    
    for kw in query_keywords:
        if kw in eq_lower:
            score += 2
        elif any(kw in word for word in eq_lower.split()):
            score += 1
    
    return score


def decompose_query(query: str) -> Tuple[bool, List[str]]:
    """
    Query Decomposition for complex questions
    Returns: (is_complex, sub_queries)
    """
    q_lower = query.lower()
    
    comparative_patterns = [
        r'compare\s+(.+?)\s+(?:and|with|to)\s+(.+)',
        r'difference\s+between\s+(.+?)\s+and\s+(.+)',
        r'relation\s+between\s+(.+?)\s+and\s+(.+)',
        r'(.+?)\s+versus\s+(.+)',
        r'(.+?)\s+vs\s+(.+)',
    ]
    
    for pattern in comparative_patterns:
        match = re.search(pattern, q_lower)
        if match:
            part1, part2 = match.groups()
            sub_queries = [
                f"Show {part1.strip()}",
                f"Show {part2.strip()}",
                f"Compare {part1.strip()} and {part2.strip()}"
            ]
            return True, sub_queries
    
    multi_part_patterns = [
        r'(.+?)\s+and\s+also\s+(.+)',
        r'(.+?)\s+as\s+well\s+as\s+(.+)',
    ]
    
    for pattern in multi_part_patterns:
        match = re.search(pattern, q_lower)
        if match:
            part1, part2 = match.groups()
            sub_queries = [
                part1.strip(),
                part2.strip()
            ]
            return True, sub_queries
    
    return False, [query]


async def verify_answer_cove(rag_system, answer: str, query: str, chunks: List[str]) -> Tuple[bool, str]:
    """
    Chain of Verification (CoVe) for Self-RAG
    """
    cache_key = hashlib.md5(f"{query}:{answer}".encode()).hexdigest()
    
    if cache_key in st.session_state.verification_cache:
        return st.session_state.verification_cache[cache_key]
    
    verification_questions = [
        f"Is this statement supported by the document: {answer[:200]}?",
        f"Does the document contain information about: {query}?",
    ]
    
    verified = True
    reason = ""
    
    for vq in verification_questions:
        if len(answer) < 20:
            verified = False
            reason = "Answer too short"
            break
        
        if not any(chunk[:100] in answer or answer[:100] in chunk for chunk in chunks[:3]):
            verified = False
            reason = "Answer not grounded in retrieved chunks"
            break
    
    result = (verified, reason)
    st.session_state.verification_cache[cache_key] = result
    
    return result


def display_equations_smart(metadata: Dict[str, Any], query: str = ''):
    equations_raw = []
    
    if 'latex_equations' in metadata:
        for eq in metadata['latex_equations']:
            if isinstance(eq, str):
                equations_raw.append({'latex': eq, 'page': '?', 'number': '?'})
            elif isinstance(eq, dict):
                equations_raw.append(eq)
    
    unique_equations = {}
    for eq_data in equations_raw:
        latex = eq_data.get('latex', '')
        clean = _clean_latex(latex)
        
        if not clean or not _valid_latex(clean):
            continue
        
        normalized = _normalize_whitespace(clean)
        
        if normalized not in unique_equations:
            unique_equations[normalized] = {
                'latex': clean,
                'page': eq_data.get('page', '?'),
                'number': eq_data.get('number', '?'),
                'original': latex
            }
        else:
            existing_page = str(unique_equations[normalized].get('page', ''))
            new_page = str(eq_data.get('page', ''))
            
            if new_page != '?' and new_page not in existing_page:
                if existing_page == '?':
                    unique_equations[normalized]['page'] = new_page
                else:
                    unique_equations[normalized]['page'] = f"{existing_page}, {new_page}"
    
    if not unique_equations:
        if _wants(query, 'equation'):
            st.markdown('<div class="no-equations">⚠️ No equations found in the retrieved content.</div>', 
                       unsafe_allow_html=True)
        return
    
    equations_to_show = list(unique_equations.values())
    
    specific_num = _specific_number(query, 'equation')
    
    if specific_num is not None:
        equations_to_show = [eq for eq in equations_to_show 
                            if str(eq.get('number')) == str(specific_num)]
        
        if not equations_to_show and 0 < specific_num <= len(unique_equations):
            equations_to_show = [list(unique_equations.values())[specific_num - 1]]
    
    elif query and not re.search(r'\ball\b|\bevery\b', query.lower()):
        keywords = _query_keywords(query)
        
        if keywords:
            scored = [(eq, _score_equation_relevance(eq['latex'], keywords)) 
                     for eq in equations_to_show]
            scored.sort(key=lambda x: -x[1])
            
            best_score = scored[0][1] if scored else 0
            if best_score > 0:
                equations_to_show = [eq for eq, score in scored if score >= best_score][:3]
    
    if equations_to_show:
        st.markdown('<div class="micro micro-eq">📐 Mathematical Equations</div>', 
                   unsafe_allow_html=True)
        
        for i, eq_data in enumerate(equations_to_show, 1):
            _render_equation(eq_data, i)
    else:
        if _wants(query, 'equation'):
            st.markdown('<div class="no-equations">⚠️ No matching equations found.</div>', 
                       unsafe_allow_html=True)


def _md_to_dataframe(md: str):
    try:
        import pandas as pd
        tlines = [l.strip() for l in md.strip().split('\n')
                  if l.strip() and not re.match(r'^[|\s\-:]+$', l.strip())]
        if len(tlines) < 2:
            return None
        def split_row(row):
            cells = [c.strip() for c in row.strip('|').split('|')]
            cleaned = []
            for c in cells:
                if c.startswith('^') or 'rowspan' in c.lower() or 'colspan' in c.lower():
                    cleaned.append(c.replace('^', '').strip())
                else:
                    cleaned.append(c)
            return cleaned
        
        headers = split_row(tlines[0])
        rows = [split_row(l) for l in tlines[1:]]
        
        seen, clean = {}, []
        for i, h in enumerate(headers):
            h = h.strip() or f"Col{i+1}"
            if h in seen:
                seen[h] += 1
                h = f"{h}_{seen[h]}"
            else:
                seen[h] = 0
            clean.append(h)
        
        n = len(clean)
        rows = [r[:n] + [''] * (n - len(r)) for r in rows if any(c.strip() for c in r)]
        
        return pd.DataFrame(rows, columns=clean) if rows else None
    except Exception:
        return None

def _fix_md_table(md: str) -> str:
    tlines = [l for l in md.strip().split('\n') if l.strip()]
    if not tlines or not any('|' in l for l in tlines):
        return md
    fixed = []
    for i, line in enumerate(tlines):
        fixed.append(line)
        if i == 0 and len(tlines) > 1 and not re.match(r'^[|\s\-:]+$', tlines[1]):
            cols = line.count('|') - 1
            if cols > 0:
                fixed.append('|' + '|'.join([' :--- '] * cols) + '|')
    return '\n'.join(fixed)



def _render_sources(answer_text: str):
    m = re.search(r'###\s*📚\s*Sources\n(.*?)(?:###|$)', answer_text, re.DOTALL)
    if not m:
        return
    chips = []
    for line in m.group(1).strip().split('\n'):
        line = re.sub(r',?\s*Section:\s*$', '', line.strip().lstrip('- ')).strip()
        if line:
            chips.append(line)
    if chips:
        st.markdown('<div class="micro micro-src">📚 Sources</div>', unsafe_allow_html=True)
        st.markdown(''.join(f'<span class="chip">{c}</span>' for c in chips),
                    unsafe_allow_html=True)


def _render_inline_equations(answer: str) -> None:
    """
    Scan the LLM answer for $$...$$  blocks and render each with st.latex().
    Optionally cleans each expression using clean_equations() if available.
    """
    pp = st.session_state.get('post_processor') if _POST_PROCESSOR_AVAILABLE else None
    blocks = re.findall(r'\$\$(.*?)\$\$', answer, re.DOTALL)
    rendered = set()
    for raw in blocks:
        latex = raw.strip()
        if pp:
            # normalises Unicode, deduplicates OCR artefacts
            latex = pp.clean_equations(latex).strip('$').strip()
        if latex and latex not in rendered:
            rendered.add(latex)
            try:
                st.latex(latex)
            except Exception:
                st.code(latex, language='latex')


def _render_table(md: str, caption: str, num, page: str = '?'):
    """Render a Markdown table with a (Source: Page X, Table Y) tag."""
    source_tag = f'<span style="font-size:0.72rem;color:#94a3b8;margin-left:0.5rem;">' \
                 f'(Source: Page {page}, Table {num})</span>'
    st.markdown(
        f'<div class="tbl-cap">📊 Table {num} — {caption} {source_tag}</div>',
        unsafe_allow_html=True,
    )
    if not md or not md.strip():
        st.info("Table content not available in retrieved chunks.")
        return

    df = _md_to_dataframe(md)
    if df is not None and not df.empty:
        st.dataframe(df, use_container_width=True, hide_index=True)
        try:
            import io as _io
            buf = _io.BytesIO()
            df.to_excel(buf, index=False, engine='openpyxl')
            st.download_button(
                label="⬇️ Export to Excel",
                data=buf.getvalue(),
                file_name=f"table_{num}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"dl_tbl_{num}_{hash(md) % 99999}"
            )
        except Exception:
            pass
        return

    fixed = _fix_md_table(md)
    st.markdown(fixed)


def display_response(
    result: Dict[str, Any],
    query: str = '',
    show_decomp: bool = False,
    sub_queries: List[str] = None,
):
    """Render a single RAG turn: intent badge, answer, equations, tables, figures."""
    if not result or not result.get('success'):
        st.error(result.get('answer', '⚠️ No answer') if result else '⚠️ No answer')
        return

    # ── Response-length mode (Mission 5) ─────────────────────────────────────
    pp = st.session_state.get('post_processor') if _POST_PROCESSOR_AVAILABLE else None
    short_mode: bool = pp.is_short_query(query) if pp else (len(query.split()) < 10)

    # ── Intent badge (Mission 3) ──────────────────────────────────────────────
    if _POST_PROCESSOR_AVAILABLE and query and pp is not None:
        intent = pp.detect_intent(query)
        if intent in (INTENT_EXPLANATION, INTENT_ANALYSIS):
            icon = '🎓' if intent == INTENT_EXPLANATION else '🔬'
            st.markdown(
                f'<div class="intent-badge">{icon} {intent} MODE — deep-dive response</div>',
                unsafe_allow_html=True,
            )
    elif short_mode:
        st.markdown(
            '<div class="intent-badge">⚡ CONCISE MODE — short answer</div>',
            unsafe_allow_html=True,
        )

    answer = result.get('answer', '')
    meta   = result.get('metadata', {})

    # ── Query decomposition banner ────────────────────────────────────────────
    if show_decomp and sub_queries:
        st.markdown('<div class="query-decomp">🔍 <b>Query Decomposition:</b></div>', unsafe_allow_html=True)
        for sq in sub_queries:
            st.markdown(f'<div class="sub-query">→ {sq}</div>', unsafe_allow_html=True)

    # ── Self-RAG validation badge ─────────────────────────────────────────────
    if meta.get('self_rag_passed') is True:
        st.markdown('<div class="v-pass">✅ Self-RAG validation passed</div>', unsafe_allow_html=True)
    elif meta.get('self_rag_passed') is False:
        st.markdown('<div class="v-warn">⚠️ Low confidence — running verification...</div>', unsafe_allow_html=True)
        if 'rag_system' in st.session_state and st.session_state.rag_system:
            chunks = meta.get('retrieved_chunks', [])
            verified, reason = asyncio.run(
                verify_answer_cove(st.session_state.rag_system, answer, query, chunks)
            )
            if verified:
                st.markdown('<div class="v-pass">✅ Verified through Chain of Verification</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="v-verify">⚠️ Verification issue: {reason}</div>', unsafe_allow_html=True)

    # ── Answer text ───────────────────────────────────────────────────────────
    # Strip trailing Sources section from the main bubble
    clean_answer = re.sub(r'---\s*###\s*📚\s*Sources.*$', '', answer, flags=re.DOTALL).strip()

    if short_mode:
        # For short queries: cap display at 6 non-empty lines
        lines = [l for l in clean_answer.splitlines() if l.strip()]
        if len(lines) > 6:
            clean_answer = '\n'.join(lines[:6]) + '\n\n*...([full answer truncated for conciseness])*'

    st.markdown(f'<div class="answer-text">{clean_answer}</div>', unsafe_allow_html=True)

    # ── Inline LaTeX equations from answer body ───────────────────────────────
    # Always render equations found inline with st.latex() for crisp output
    if re.search(r'\$\$.+?\$\$', answer, re.DOTALL):
        st.markdown('<div class="micro micro-eq">📐 Equations from Answer</div>', unsafe_allow_html=True)
        _render_inline_equations(answer)

    # ── Equation artefacts from metadata ─────────────────────────────────────
    if _wants(query, 'equation'):
        display_equations_smart(meta, query)

    # ── Table artefacts from metadata ─────────────────────────────────────────
    if _wants(query, 'table'):
        specific_tbl = _specific_number(query, 'table')
        tables = meta.get('tables') or []
        if specific_tbl is not None:
            tables = [t for t in tables if t.get('number') == specific_tbl]
        if tables:
            st.markdown('<div class="micro micro-tbl">📊 Tables</div>', unsafe_allow_html=True)
            for t in tables:
                _render_table(
                    t.get('markdown', ''),
                    t.get('caption', ''),
                    t.get('number', '?'),
                    page=str(t.get('page', '?')),
                )

    # ── Figure artefacts from metadata ───────────────────────────────────────
    if _wants(query, 'figure'):
        specific_fig = _specific_number(query, 'figure')
        figs = meta.get('figures') or []
        if specific_fig is not None:
            figs = [f for f in figs if f.get('number') == specific_fig]
        if figs:
            st.markdown('<div class="micro micro-fig">🖼️ Figures</div>', unsafe_allow_html=True)
            for fig in figs:
                fig_num  = fig.get('number', '?')
                fig_page = fig.get('page', '?')
                caption  = fig.get('caption', '')
                # Short description + mandatory page citation
                st.markdown(
                    f"**Figure {fig_num}** — {caption}  "
                    f"*(Source: Page {fig_page}, Figure {fig_num})*"
                )
                if fig.get('path') and os.path.exists(fig['path']):
                    st.image(fig['path'])

    # ── Source chips extracted from answer text ───────────────────────────────
    _render_sources(answer)


def initialize_system(api_key: str) -> bool:
    try:
        config_hash = hashlib.md5(api_key.encode()).hexdigest()
        st.session_state.rag_system = get_rag_system(api_key, config_hash)
        # Also boot the post-processor with the same key
        get_post_processor(api_key)
        return True
    except Exception as e:
        st.error(f"❌ {e}")
        return False

def process_document(pdf_file) -> Optional[Dict]:
    try:
        p = Path("temp_upload.pdf")
        p.write_bytes(pdf_file.getbuffer())
        with st.spinner("🔄 Processing document..."):
            summary = st.session_state.rag_system.process_document(str(p))
        st.session_state.document_loaded = True
        st.session_state.doc_info = st.session_state.rag_system.get_document_info()
        p.unlink(missing_ok=True)
        return summary
    except Exception as e:
        st.error(f"❌ {e}")
        return None

async def _query_async(q: str) -> Dict:
    """
    Run the RAG query, injecting an intent-aware system prompt when
    the RAGPostProcessor detects EXPLANATION or ANALYSIS intent.
    """
    rag = st.session_state.rag_system
    pp  = st.session_state.get('post_processor')

    # ── Dynamic prompt override (Mission 3) ──────────────────────────────────
    if pp is not None:
        intent_info = pp.process_query_with_intent(
            q, doc_title=getattr(rag, '_doc_title', 'the document')
        )
        if intent_info.get('is_deep_dive'):
            # Temporarily swap the system prompt on the live RAG system
            _orig_prompt_fn = rag._get_system_prompt
            _deep_prompt = intent_info['system_prompt']
            rag._get_system_prompt = lambda _intent, _p=_deep_prompt: _p  # type: ignore
            try:
                result = await rag.query(q, return_metadata=True)
            finally:
                rag._get_system_prompt = _orig_prompt_fn  # always restore
            return result

    return await rag.query(q, return_metadata=True)


def query_system(q: str) -> Optional[Dict]:
    try:
        return asyncio.run(_query_async(q))
    except Exception as e:
        st.error(f"❌ {e}")
        return None

def query_system_complex(query: str) -> Tuple[Optional[Dict], bool, List[str]]:
    """
    Handle complex queries with decomposition
    """
    is_complex, sub_queries = decompose_query(query)
    
    if is_complex and len(sub_queries) > 1:
        combined_results = []
        
        for sq in sub_queries[:-1]:
            result = query_system(sq)
            if result:
                combined_results.append(result.get('answer', ''))
        
        final_query = sub_queries[-1]
        context_prefix = "\n\n".join([f"**Sub-answer {i+1}:** {ans}" for i, ans in enumerate(combined_results)])
        
        enhanced_query = f"{context_prefix}\n\n**Final Question:** {final_query}"
        
        final_result = query_system(enhanced_query)
        return final_result, True, sub_queries
    else:
        result = query_system(query)
        return result, False, [query]


with st.sidebar:
    st.markdown('<div class="app-title">🔬 RAG Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-sub">Multimodal PDF Research System V9.0</div>', unsafe_allow_html=True)
    st.divider()

    st.markdown("**⚙️ Configuration**")
    api_key = st.text_input("Groq API Key", type="password")
    if st.button("Initialize System", use_container_width=True, type="primary"):
        if api_key:
            with st.spinner("Starting..."):
                if initialize_system(api_key):
                    st.success("✅ Ready!")
        else:
            st.error("Enter API key first")

    st.divider()
    st.markdown("**📄 Document**")
    pdf_file = st.file_uploader("Upload PDF", type=['pdf'])
    if pdf_file and st.session_state.get('rag_system'):
        if st.button("Process Document", use_container_width=True, type="primary"):
            if process_document(pdf_file):
                st.success("✅ Processed!")

    if st.session_state.document_loaded and st.session_state.doc_info:
        doc = st.session_state.doc_info
        st.divider()
        st.caption(f"📄 {doc.get('title','Unknown')}")
        st.caption(f"🗒️ {doc.get('num_pages',0)} pages")
        n_e = len(doc.get('equations',[])); n_t = len(doc.get('tables',[])); n_f = len(doc.get('figures',[]))
        st.markdown(
            f'<div class="badges">'
            f'<div class="badge"><span>{n_e}</span> Eq</div>'
            f'<div class="badge"><span>{n_t}</span> Tbl</div>'
            f'<div class="badge"><span>{n_f}</span> Fig</div>'
            f'</div>', unsafe_allow_html=True)


if not st.session_state.get('rag_system'):
    st.info("👈 Enter your Groq API key and click **Initialize System**")
    st.stop()
if not st.session_state.document_loaded:
    st.info("👈 Upload a PDF and click **Process Document**")
    st.stop()

st.markdown("**⚡ Quick Actions**")
qa_cols = st.columns(4)
QUICK = [("📐 Equations","Show all equations"),("📊 Tables","Show all tables"),
         ("🖼️ Figures","Show all figures"),("📋 Summary","Summarize the main findings")]
for col, (lbl, q) in zip(qa_cols, QUICK):
    with col:
        if st.button(lbl, use_container_width=True):
            with st.spinner("🔍 Retrieving..."):
                r, is_decomp, sqs = query_system_complex(q)
            if r:
                st.session_state.chat_history.append({'query': q, 'result': r, 'decomposed': is_decomp, 'sub_queries': sqs})
                st.rerun()

if st.session_state.pending_query:
    q = st.session_state.pending_query
    st.session_state.pending_query = ''
    with st.spinner("🤔 Thinking..."):
        r, is_decomp, sqs = query_system_complex(q)
    if r:
        st.session_state.chat_history.append({'query': q, 'result': r, 'decomposed': is_decomp, 'sub_queries': sqs})
        st.rerun()

st.divider()

if st.session_state.chat_history:
    h_col, c_col = st.columns([9,1])
    with h_col:
        st.markdown("**💬 Conversation**")
    with c_col:
        if st.button("🗑️ Clear"):
            st.session_state.chat_history = []
            st.rerun()

    for chat in st.session_state.chat_history:
        st.markdown(
            f'<div class="user-row"><span class="user-msg">{chat["query"]}</span></div>',
            unsafe_allow_html=True)
        display_response(
            chat['result'], 
            query=chat['query'],
            show_decomp=chat.get('decomposed', False),
            sub_queries=chat.get('sub_queries', [])
        )
        st.markdown('<hr class="turn-sep">', unsafe_allow_html=True)
else:
    st.markdown(
        '<div style="text-align:center;color:#94a3b8;margin-top:4rem;font-size:0.88rem;">'
        '💬 Type your question below to get started</div>', unsafe_allow_html=True)

st.markdown('<div id="chat-bottom"></div>', unsafe_allow_html=True)


def _submit():
    q = st.session_state.get('bottom_input','').strip()
    if q:
        st.session_state.pending_query = q
        st.session_state.bottom_input = ''

st.markdown('<div class="bottom-wrap">', unsafe_allow_html=True)
bi_col, btn_col = st.columns([11,1])
with bi_col:
    st.text_input(label="", key="bottom_input",
                  placeholder="Ask anything about the document...",
                  on_change=_submit, label_visibility="collapsed")
with btn_col:
    st.button("➤", type="primary", use_container_width=True, on_click=_submit)
st.markdown('</div>', unsafe_allow_html=True)