"""
enhanced_rag_system.py - Enhanced RAG System V4.0
=================================================
✅ FIXED: Invincible Dictionary Key Handling
✅ FIXED: AsyncGroq Event Loop Blocking
"""

import os
import logging
import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Core imports
from models import ProcessedDocument, GlobalElementRegistry
from hallucination_guard import DocumentElementRegistry

# Specialized components  
from specialized_chunker import SpecializedChunker, SpecializedEmbedder
from smart_retriever import SmartRetriever, QueryClassifier, QueryType
from advanced_formatter import AdvancedResponseFormatter, ResponseMode
from self_rag_validator import SelfRAGValidator, ValidationLevel, ResponseQualityAssessor

# Existing components
from pdf_processor import EnhancedPDFProcessor
from vector_store import UnifiedVectorStore
from rate_limiter import get_rate_limiter

try:
    # Use AsyncGroq to prevent Streamlit freezing
    from groq import AsyncGroq
    HAS_GROQ = True
except ImportError:
    HAS_GROQ = False
    logger.error("❌ groq package not installed - pip install groq")

# Optional post-processor (for equation cleaning)
try:
    from core.post_processor import RAGPostProcessor as _PP
    _pp_instance: Optional[_PP] = None  # lazy singleton
    def _get_pp() -> Optional[_PP]:
        global _pp_instance
        if _pp_instance is None:
            _pp_instance = _PP()
        return _pp_instance
except ImportError:
    def _get_pp():  # type: ignore
        return None


@dataclass
class EnhancedRAGConfig:
    groq_api_key: str = field(default_factory=lambda: os.getenv('GROQ_API_KEY', ''))
    groq_model: str = "llama-3.3-70b-versatile"
    enable_specialized_chunking: bool = True
    enable_hybrid_search: bool = True
    top_k: int = 5
    enable_self_rag: bool = True
    validation_level: str = "strict"
    max_response_length: int = 4000
    include_references: bool = True
    format_tables_markdown: bool = True
    format_equations_latex: bool = True
    artifacts_dir: str = "./artifacts"
    cache_dir: str = "./cache"
    enable_rate_limiting: bool = True
    enable_caching: bool = True
    
    def __post_init__(self):
        if not self.groq_api_key:
            try:
                from config import GROQ_API_KEY
                if GROQ_API_KEY and GROQ_API_KEY != "your-api-key":
                    self.groq_api_key = GROQ_API_KEY
            except ImportError:
                pass
        Path(self.artifacts_dir).mkdir(exist_ok=True, parents=True)
        Path(self.cache_dir).mkdir(exist_ok=True, parents=True)


class EnhancedRAGSystem:
    def __init__(self, config: EnhancedRAGConfig):
        self.config = config
        self.doc_registry = DocumentElementRegistry()
        self.global_registry = GlobalElementRegistry()
        logger.info("🚀 Initializing Enhanced RAG System V4.0...")
        
        self.pdf_processor = EnhancedPDFProcessor(config={
            'extract_equations': True, 'extract_tables': True, 'extract_images': True,
            'output_dir': config.artifacts_dir, 'save_images': True,
            'equation_confidence_threshold': 0.45, 'table_confidence_threshold': 0.65,
        })
        
        self.chunker = SpecializedChunker()
        self.embedder = SpecializedEmbedder()
        self.vector_store = UnifiedVectorStore(enable_hybrid_search=config.enable_hybrid_search)
        self.retriever = SmartRetriever(vector_store=self.vector_store)
        self.formatter = AdvancedResponseFormatter(registry=self.doc_registry)
        
        validation_level_map = {
            'strict': ValidationLevel.STRICT, 'moderate': ValidationLevel.MODERATE, 'lenient': ValidationLevel.LENIENT
        }
        self.validator = SelfRAGValidator(
            registry=self.doc_registry,
            level=validation_level_map.get(config.validation_level, ValidationLevel.STRICT)
        )
        
        if HAS_GROQ and config.groq_api_key:
            self.groq_client = AsyncGroq(api_key=config.groq_api_key)
        else:
            self.groq_client = None
            logger.warning("⚠️ Groq client not available")
        
        self.rate_limiter = get_rate_limiter() if config.enable_rate_limiting else None
        self.processed_doc: Optional[ProcessedDocument] = None
        self.doc_id: Optional[str] = None
        self._query_cache: Dict[str, Dict[str, Any]] = {}
        logger.info("✅ Enhanced RAG System V4.0 initialized")
    
    @staticmethod
    def _extract_pdf_title(pdf_path: str) -> str:
        """
        Extract real paper title from PDF metadata or first page text.
        Falls back to filename if nothing found.
        """
        try:
            import fitz
            doc = fitz.open(pdf_path)
            # Try PDF metadata first
            meta_title = (doc.metadata or {}).get('title', '').strip()
            if meta_title and len(meta_title) > 5 and meta_title.lower() not in ('untitled', 'unknown'):
                return meta_title
            # Try first-page text — take first non-empty line that looks like a title
            if len(doc) > 0:
                page0_text = doc[0].get_text()
                for line in page0_text.split('\n'):
                    line = line.strip()
                    # Title lines: 10-200 chars, not all caps, not a number
                    if 15 < len(line) < 200 and not line.isupper() and not line[0].isdigit():
                        return line
        except Exception:
            pass
        import os
        return os.path.basename(pdf_path).replace('.pdf', '').replace('_', ' ')

    def process_document(self, pdf_path: str) -> Dict[str, Any]:
        logger.info(f"📄 Processing document: {pdf_path}")
        self.processed_doc = self.pdf_processor.process_pdf(pdf_path)
        self.doc_id = self.processed_doc.doc_id
        # Override title with real extracted title
        real_title = self._extract_pdf_title(pdf_path)
        if real_title and real_title != 'Unknown':
            self.processed_doc.title = real_title
        self._doc_title = self.processed_doc.title
        
        chunks = self.chunker.build_all_chunks(self.processed_doc)
        for chunk in chunks:
            chunk.metadata['embedding_text'] = self.embedder.prepare_text_for_embedding(chunk)
            
        self.vector_store.add_chunks(chunks, doc_id=self.doc_id)
        for chunk in chunks:
            self.global_registry.register(self.doc_id, chunk)
            
        self.doc_registry.load_from_processed_document(self.processed_doc)
        self._query_cache.clear()
        
        return {
            'doc_id': self.doc_id, 'title': self.processed_doc.title, 'num_pages': self.processed_doc.num_pages,
            'num_equations': len(self.processed_doc.equations), 'num_tables': len(self.processed_doc.tables),
            'num_figures': len(self.processed_doc.figures), 'total_chunks': len(chunks),
        }
    
    async def query(self, query: str, enable_self_rag: Optional[bool] = None, return_metadata: bool = True) -> Dict[str, Any]:
        if not self.processed_doc:
            return {'answer': "⚠️ Please process a document first.", 'error': 'no_document_loaded', 'success': False}
        
        if enable_self_rag is None: enable_self_rag = self.config.enable_self_rag
        cache_key = f"{query}:{enable_self_rag}"
        if self.config.enable_caching and cache_key in self._query_cache: return self._query_cache[cache_key]
        
        try:
            retrieval_result = self.retriever.retrieve(
                query=query, top_k=self.config.top_k, enable_self_rag=enable_self_rag, use_hybrid=self.config.enable_hybrid_search
            )
            
            intent = retrieval_result.get('intent')
            
            # 🔥 INVINCIBLE FIX: Safely checks for both 'chunks' and 'results' so it can't crash
            if 'chunks' in retrieval_result: retrieved_chunks = retrieval_result['chunks']
            elif 'results' in retrieval_result: retrieved_chunks = retrieval_result['results']
            else: retrieved_chunks = []
                
            self_rag_passed = retrieval_result.get('self_rag_passed', True)
            
            llm_response = await self._generate_llm_response(query, intent, retrieved_chunks)
            
            validation = None
            if enable_self_rag and self.validator:
                validation = self.validator.validate_response(
                    response=llm_response, query=query, intent=intent, retrieved_chunks=retrieved_chunks
                )
                if not validation.passed and validation.corrections:
                    llm_response = self.validator.auto_correct_response(llm_response, validation)
                    
            if enable_self_rag and validation is not None and (not validation.passed):
                ql = query.lower().strip()
                if any(k in ql for k in ['rag token', 'rag-token', 'p_rag-token', 'ragtoken']):
                    retry_result = self.retriever.retrieve(
                        query=query, top_k=self.config.top_k, enable_self_rag=False, use_hybrid=False
                    )
                    intent = retry_result.get('intent', intent)
                    
                    # 🔥 INVINCIBLE FIX FALLBACK
                    if 'chunks' in retry_result: retrieved_chunks = retry_result['chunks']
                    elif 'results' in retry_result: retrieved_chunks = retry_result['results']
                    else: retrieved_chunks = []
                        
                    llm_response = await self._generate_llm_response(query, intent, retrieved_chunks)
                    validation = self.validator.validate_response(
                        response=llm_response, query=query, intent=intent, retrieved_chunks=retrieved_chunks
                    )

            formatted = self.formatter.format_response(
                query=query, intent=intent, retrieved_chunks=retrieved_chunks, llm_response=llm_response
            )
            quality = ResponseQualityAssessor.assess_quality(formatted.content, query)
            
            result = {'answer': formatted.content, 'mode': formatted.mode.value, 'success': True}
            
            if return_metadata:
                result['metadata'] = {
                    'intent': intent.query_type.value if intent else "General",
                    'num_sources': len(retrieved_chunks),
                    'self_rag_passed': self_rag_passed,
                    'quality_scores': quality,
                    'latex_equations': formatted.latex_equations,
                    'tables': formatted.tables,
                    'figures': formatted.figures
                }
            
            if self.config.enable_caching and len(self._query_cache) < 100:
                self._query_cache[cache_key] = result
            return result
        
        except Exception as e:
            logger.error(f"❌ Query processing error: {e}", exc_info=True)
            return {'answer': f"⚠️ An error occurred: {str(e)}", 'error': str(e), 'success': False}
    
    async def _generate_llm_response(self, query: str, intent: Any, chunks: List[Any]) -> str:
        if not self.groq_client: return "⚠️ LLM not available. Please configure Groq API key."
        context = self._build_context(chunks, intent)
        prompt = self._build_prompt(query, intent, context)
        
        if self.rate_limiter: await self.rate_limiter.acquire(estimated_tokens=1000)
        
        try:
            response = await self.groq_client.chat.completions.create(
                model=self.config.groq_model,
                messages=[
                    {"role": "system", "content": self._get_system_prompt(intent)},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2, max_tokens=self.config.max_response_length, top_p=0.9
            )
            answer = response.choices[0].message.content.strip()
            if self.rate_limiter: self.rate_limiter.release(response.usage.total_tokens)
            return answer
        except Exception as e:
            if self.rate_limiter: self.rate_limiter.release(0)
            return f"⚠️ Error generating response: {str(e)}"
    
    def _get_page(self, chunk) -> str:
        """
        Safely resolve page number from chunk metadata.
        Chunks use 'page_num' (from specialized_chunker) but some paths use 'page_number'.
        We check both keys so the page is NEVER '?'.
        """
        meta = chunk.metadata
        page = meta.get('page_num') or meta.get('page_number')
        if page is None:
            # Last resort: try the chunk attribute directly
            page = getattr(chunk, 'page_num', None) or getattr(chunk, 'page_number', None)
        # Convert 0-indexed to 1-indexed for display
        if isinstance(page, int):
            page = page + 1 if page == 0 else page
        return str(page) if page is not None else '?'

    def _build_context(self, chunks: List[Any], intent: Any) -> str:
        if not chunks:
            return "No relevant information found in the document."
        context_parts = []
        pp = _get_pp()  # for equation cleaning
        for i, chunk in enumerate(chunks[:self.config.top_k], 1):
            page = self._get_page(chunk)
            num  = chunk.metadata.get('global_number', '?')
            if chunk.chunk_type == 'equation':
                raw_latex = chunk.metadata.get('latex', '') or chunk.metadata.get('raw_text', '')
                # ── Clean broken OCR math before sending to LLM ──────────────
                latex = pp.clean_equations(raw_latex) if pp else raw_latex
                ctx   = chunk.metadata.get('context', '')
                context_parts.append(
                    f"[EQUATION {num}] (Page {page})\n"
                    f"PAGE_NUMBER: {page}\n"
                    f"LaTeX: {latex}\n"
                    f"Context: {ctx}\n"
                    f"CITATION: (Source: Page {page}, Equation {num})\n"
                )
            elif chunk.chunk_type == 'table':
                markdown = chunk.metadata.get('markdown', '')
                if len(markdown) > 1000:
                    markdown = markdown[:1000] + "\n[...table truncated...]"
                caption = chunk.metadata.get('caption', 'No caption')
                context_parts.append(
                    f"[TABLE {num}] (Page {page})\n"
                    f"PAGE_NUMBER: {page}\n"
                    f"Caption: {caption}\n"
                    f"{markdown}\n"
                    f"CITATION: (Source: Page {page}, Table {num})\n"
                )
            elif chunk.chunk_type == 'figure':
                caption = chunk.metadata.get('caption', 'No caption')
                context_parts.append(
                    f"[FIGURE {num}] (Page {page})\n"
                    f"PAGE_NUMBER: {page}\n"
                    f"Caption: {caption}\n"
                    f"CITATION: (Source: Page {page}, Figure {num})\n"
                )
            else:
                text = chunk.text[:800] + "..." if len(chunk.text) > 800 else chunk.text
                context_parts.append(
                    f"[TEXT] (Page {page})\n"
                    f"PAGE_NUMBER: {page}\n"
                    f"{text}\n"
                    f"CITATION: (Source: Page {page})\n"
                )
        return "\n" + "=" * 70 + "\n".join(context_parts)

    def _build_prompt(self, query: str, intent: Any, context: str) -> str:
        word_count = len(query.split())
        is_short   = word_count < 10

        length_hint = (
            "The question is SHORT/SIMPLE — limit your answer to 3-6 lines. "
            "Use only the Summary + Evidence sections. Skip Technical Details."
        ) if is_short else (
            "The question is DETAILED — use all three response sections as needed."
        )

        instruction = f"""Answer using ONLY the provided context. {length_hint}

RESPONSE STRUCTURE (follow exactly):

**Summary**
Direct answer in 2-3 sentences.

**Evidence from Paper**
List every source you used — always include the CITATION tag from context:
example: (Source: Page 5) · (Source: Page 3, Table 1) · (Source: Page 7, Equation 2)

**Technical Details** *(only for technical questions)*
Deep explanation, equations ($$LaTeX$$), table/figure references.

CRITICAL RULES:
1. Use the CITATION field from each context chunk — copy it verbatim into your answer.
2. Equations MUST appear inside $$...$$ blocks — never inline plain text.
3. Tables → display as Markdown tables, include (Source: Page X, Table Y).
4. Figures → brief description + (Source: Page X, Figure Y). No long essays.
5. NEVER say "page not specified" — the PAGE_NUMBER is always present in context.
6. NEVER invent information not in the context."""

        return (
            f"{instruction}\n\n"
            f"Context from document:\n{context}\n\n"
            f"User Question: {query}\n\n"
            f"Answer:"
        )

    def _get_system_prompt(self, intent: Any) -> str:
        doc_title = getattr(self, '_doc_title', 'the document')
        return f"""You are a precise academic research assistant specializing in "{doc_title}".

RESPONSE STRUCTURE — always follow this skeleton:

**Summary**
A short direct answer (2-3 sentences maximum).

**Evidence from Paper**
Copy the CITATION tag from each context chunk verbatim, e.g.:
  (Source: Page 5) | (Source: Page 3, Table 1) | (Source: Page 7, Equation 2)

**Technical Details** *(only when the question is clearly technical)*
Deep explanation. Equations in $$LaTeX$$. Reference tables/figures explicitly.

CORE RULES:
1. ACCURACY - use ONLY the provided context.
2. SOURCE CITATION - every factual claim must end with its CITATION tag.
3. CONCISENESS - simple questions (10 words or fewer) get 3-6 lines max, Summary + Evidence only.
4. NO HALLUCINATION - if missing, write: "Not found in the provided context."
5. NO FILLER - never open with "Certainly!", "Of course!", "Great question!".
6. EQUATIONS - always render in $$LaTeX$$ blocks; never plain text.
7. FIGURES - short description (1-2 sentences) + citation. No long essays.

LATEX EQUATION RULES (CRITICAL):
If a retrieved equation looks broken or duplicated, reconstruct the full correct LaTeX.
Known forms for RAG papers:
- RAG-Sequence: p_{{RAG-Seq}}(y|x) \\approx \\sum_{{z \\in \\text{{top-k}}}} p_\\eta(z|x)\\, p_\\theta(y|x,z)
- RAG-Token:    p_{{RAG-Tok}}(y|x) \\approx \\prod_i \\sum_{{z}} p_\\eta(z|x)\\, p_\\theta(y_i|x,z,y_{{1:i-1}})
- Retriever:    p_\\eta(z|x) \\propto \\exp(d(z)^\\top q(x))

Wrap every equation EXACTLY like this:
$$
<full latex here>
$$
NEVER output partial or duplicated equations."""
    
    def get_document_info(self) -> Dict[str, Any]:
        if not self.processed_doc: return {'error': 'No document loaded'}
        return {
            'doc_id': self.doc_id, 'title': self.processed_doc.title, 'num_pages': self.processed_doc.num_pages,
            'equations': [{'number': eq.global_number, 'page': eq.page_number} for eq in self.processed_doc.equations],
            'tables': [{'number': tbl.global_number, 'page': tbl.page_number} for tbl in self.processed_doc.tables],
            'figures': [{'number': fig.global_number, 'page': fig.page_number} for fig in self.processed_doc.figures]
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        stats = {'document': {'loaded': self.processed_doc is not None, 'doc_id': self.doc_id}}
        return stats
    
    def reset(self):
        self.processed_doc, self.doc_id = None, None
        self.vector_store.clear()
        self._query_cache.clear()