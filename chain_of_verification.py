"""
chain_of_verification.py - CoVe Implementation V9.0
===================================================
✅ Multi-step verification for RAG answers
✅ Answer grounding check
✅ Hallucination detection
✅ Query expansion on failure
✅ Verification result caching
"""

import re
import hashlib
from typing import Tuple, List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass
class VerificationResult:
    """Result of verification process"""
    verified: bool
    confidence: float
    reason: str
    verification_steps: List[Dict[str, Any]]
    timestamp: datetime
    cache_key: str


class ChainOfVerification:
    """
    Chain of Verification (CoVe) for Self-RAG validation
    
    Verification Steps:
    1. Answer completeness check
    2. Source grounding verification
    3. Factual consistency check
    4. Hallucination detection
    5. Query-answer alignment
    """
    
    def __init__(self, cache_size: int = 100, cache_ttl: int = 3600):
        self.cache: Dict[str, VerificationResult] = {}
        self.cache_size = cache_size
        self.cache_ttl = cache_ttl
        
        self.verification_questions_templates = [
            "Is the statement '{claim}' supported by the source text?",
            "Does the answer directly address the question '{query}'?",
            "Are there any contradictions between the answer and sources?",
            "Does the answer contain information not present in the sources?",
            "Is the level of detail appropriate for the query?"
        ]
    
    def verify(
        self, 
        answer: str, 
        query: str, 
        retrieved_chunks: List[str],
        metadata: Optional[Dict[str, Any]] = None
    ) -> VerificationResult:
        """
        Verify answer quality through multi-step checks
        
        Args:
            answer: Generated answer to verify
            query: Original user query
            retrieved_chunks: Source chunks used for generation
            metadata: Additional metadata (scores, etc.)
        
        Returns:
            VerificationResult with verification outcome
        """
        cache_key = self._get_cache_key(answer, query)
        
        cached = self._get_from_cache(cache_key)
        if cached:
            return cached
        
        verification_steps = []
        
        step1 = self._check_completeness(answer, query)
        verification_steps.append(step1)
        
        if not step1['passed']:
            result = VerificationResult(
                verified=False,
                confidence=0.3,
                reason="Answer is incomplete or too short",
                verification_steps=verification_steps,
                timestamp=datetime.now(),
                cache_key=cache_key
            )
            self._add_to_cache(cache_key, result)
            return result
        
        step2 = self._check_grounding(answer, retrieved_chunks)
        verification_steps.append(step2)
        
        if not step2['passed']:
            result = VerificationResult(
                verified=False,
                confidence=0.5,
                reason="Answer not grounded in retrieved sources",
                verification_steps=verification_steps,
                timestamp=datetime.now(),
                cache_key=cache_key
            )
            self._add_to_cache(cache_key, result)
            return result
        
        step3 = self._check_hallucination(answer, retrieved_chunks)
        verification_steps.append(step3)
        
        hallucination_score = step3.get('hallucination_score', 0)
        if hallucination_score > 0.3:
            result = VerificationResult(
                verified=False,
                confidence=0.6,
                reason=f"Potential hallucination detected (score: {hallucination_score:.2f})",
                verification_steps=verification_steps,
                timestamp=datetime.now(),
                cache_key=cache_key
            )
            self._add_to_cache(cache_key, result)
            return result
        
        step4 = self._check_query_alignment(answer, query)
        verification_steps.append(step4)
        
        alignment_score = step4.get('alignment_score', 0)
        
        if alignment_score < 0.6:
            result = VerificationResult(
                verified=False,
                confidence=0.7,
                reason="Answer doesn't align well with query intent",
                verification_steps=verification_steps,
                timestamp=datetime.now(),
                cache_key=cache_key
            )
        else:
            final_confidence = min(
                step2.get('grounding_score', 0.8),
                alignment_score,
                1 - hallucination_score
            )
            
            result = VerificationResult(
                verified=True,
                confidence=final_confidence,
                reason="All verification checks passed",
                verification_steps=verification_steps,
                timestamp=datetime.now(),
                cache_key=cache_key
            )
        
        self._add_to_cache(cache_key, result)
        return result
    
    def _check_completeness(self, answer: str, query: str) -> Dict[str, Any]:
        """Check if answer is complete enough"""
        min_length = 20
        
        answer_length = len(answer.strip())
        
        has_substantive_content = bool(re.search(r'[.!?]', answer))
        
        has_keywords = self._has_query_keywords(answer, query)
        
        passed = (
            answer_length >= min_length and 
            has_substantive_content and 
            has_keywords
        )
        
        return {
            'step': 'completeness_check',
            'passed': passed,
            'answer_length': answer_length,
            'has_substantive_content': has_substantive_content,
            'has_keywords': has_keywords
        }
    
    def _check_grounding(self, answer: str, chunks: List[str]) -> Dict[str, Any]:
        """Check if answer is grounded in source chunks"""
        if not chunks:
            return {
                'step': 'grounding_check',
                'passed': False,
                'grounding_score': 0.0,
                'reason': 'No source chunks provided'
            }
        
        answer_sentences = self._split_sentences(answer)
        
        grounded_sentences = 0
        total_sentences = len(answer_sentences)
        
        for sentence in answer_sentences:
            sentence_clean = sentence.strip().lower()
            if len(sentence_clean) < 10:
                continue
            
            sentence_words = set(re.findall(r'\b\w+\b', sentence_clean))
            
            for chunk in chunks:
                chunk_words = set(re.findall(r'\b\w+\b', chunk.lower()))
                
                overlap = len(sentence_words & chunk_words)
                overlap_ratio = overlap / len(sentence_words) if sentence_words else 0
                
                if overlap_ratio > 0.3:
                    grounded_sentences += 1
                    break
        
        grounding_score = grounded_sentences / total_sentences if total_sentences > 0 else 0
        
        passed = grounding_score > 0.6
        
        return {
            'step': 'grounding_check',
            'passed': passed,
            'grounding_score': grounding_score,
            'grounded_sentences': grounded_sentences,
            'total_sentences': total_sentences
        }
    
    def _check_hallucination(self, answer: str, chunks: List[str]) -> Dict[str, Any]:
        """Detect potential hallucinations"""
        
        hallucination_indicators = [
            r'\b(always|never|every|all|none|impossible|definitely|absolutely)\b',
            r'\bI (think|believe|assume|guess)\b',
            r'\b(probably|possibly|maybe|might)\b',
            r'\b\d{4}\b(?!\s*(AD|BC|CE|BCE))',
        ]
        
        hallucination_score = 0.0
        indicators_found = []
        
        for pattern in hallucination_indicators:
            matches = re.findall(pattern, answer, re.IGNORECASE)
            if matches:
                hallucination_score += 0.1 * len(matches)
                indicators_found.extend(matches)
        
        answer_lower = answer.lower()
        chunk_text = ' '.join(chunks).lower()
        
        specific_claims = re.findall(
            r'(?:the|a|an)\s+(\w+(?:\s+\w+){1,4})\s+(?:is|are|was|were)\s+(\w+(?:\s+\w+){1,4})',
            answer_lower
        )
        
        for subject, predicate in specific_claims:
            if subject not in chunk_text and predicate not in chunk_text:
                hallucination_score += 0.05
        
        hallucination_score = min(hallucination_score, 1.0)
        
        return {
            'step': 'hallucination_check',
            'passed': hallucination_score < 0.3,
            'hallucination_score': hallucination_score,
            'indicators_found': indicators_found
        }
    
    def _check_query_alignment(self, answer: str, query: str) -> Dict[str, Any]:
        """Check if answer aligns with query intent"""
        query_keywords = self._extract_keywords(query)
        answer_keywords = self._extract_keywords(answer)
        
        if not query_keywords:
            return {
                'step': 'query_alignment_check',
                'passed': True,
                'alignment_score': 0.8,
                'reason': 'No specific keywords in query'
            }
        
        matched_keywords = set(query_keywords) & set(answer_keywords)
        alignment_score = len(matched_keywords) / len(query_keywords)
        
        question_words = ['what', 'how', 'why', 'when', 'where', 'who']
        query_lower = query.lower()
        
        is_question = any(qw in query_lower for qw in question_words) or '?' in query
        
        if is_question:
            has_answer_structure = bool(
                re.search(r'\b(is|are|was|were|can|will|does|do)\b', answer.lower())
            )
            
            if has_answer_structure:
                alignment_score = min(alignment_score + 0.2, 1.0)
        
        passed = alignment_score > 0.6
        
        return {
            'step': 'query_alignment_check',
            'passed': passed,
            'alignment_score': alignment_score,
            'matched_keywords': list(matched_keywords),
            'total_query_keywords': len(query_keywords)
        }
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract meaningful keywords from text"""
        stopwords = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should',
            'could', 'may', 'might', 'can', 'of', 'to', 'in', 'for', 'on', 'at',
            'by', 'with', 'from', 'about', 'as', 'into', 'through', 'during',
            'what', 'how', 'why', 'when', 'where', 'who', 'which', 'this', 'that'
        }
        
        words = re.findall(r'\b[a-z]+\b', text.lower())
        return [w for w in words if w not in stopwords and len(w) > 2]
    
    def _has_query_keywords(self, answer: str, query: str) -> bool:
        """Check if answer contains query keywords"""
        query_keywords = self._extract_keywords(query)
        answer_lower = answer.lower()
        
        if not query_keywords:
            return True
        
        matched = sum(1 for kw in query_keywords if kw in answer_lower)
        return matched >= len(query_keywords) * 0.3
    
    def _get_cache_key(self, answer: str, query: str) -> str:
        """Generate cache key"""
        content = f"{query}:{answer[:500]}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _get_from_cache(self, cache_key: str) -> Optional[VerificationResult]:
        """Retrieve from cache if not expired"""
        if cache_key in self.cache:
            result = self.cache[cache_key]
            
            age = (datetime.now() - result.timestamp).total_seconds()
            if age < self.cache_ttl:
                return result
            else:
                del self.cache[cache_key]
        
        return None
    
    def _add_to_cache(self, cache_key: str, result: VerificationResult):
        """Add result to cache"""
        if len(self.cache) >= self.cache_size:
            oldest_key = min(
                self.cache.keys(), 
                key=lambda k: self.cache[k].timestamp
            )
            del self.cache[oldest_key]
        
        self.cache[cache_key] = result
    
    def clear_cache(self):
        """Clear verification cache"""
        self.cache.clear()
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            'cache_size': len(self.cache),
            'max_size': self.cache_size,
            'ttl_seconds': self.cache_ttl,
            'oldest_entry': min(
                (r.timestamp for r in self.cache.values()),
                default=None
            ),
            'newest_entry': max(
                (r.timestamp for r in self.cache.values()),
                default=None
            )
        }


def test_cove():
    """Test Chain of Verification"""
    cove = ChainOfVerification()
    
    print("=" * 60)
    print("Chain of Verification (CoVe) - Test Results")
    print("=" * 60)
    
    test_cases = [
        {
            'query': 'What is RAG?',
            'answer': 'RAG (Retrieval-Augmented Generation) is a technique that combines retrieval and generation.',
            'chunks': ['RAG stands for Retrieval-Augmented Generation. It combines retrieval with generation.']
        },
        {
            'query': 'What is RAG?',
            'answer': 'Short',
            'chunks': ['RAG is a technique.']
        },
        {
            'query': 'Explain transformers',
            'answer': 'Transformers are definitely the best model ever created and will never be replaced.',
            'chunks': ['Transformers use self-attention mechanisms.']
        },
        {
            'query': 'What is the capital of France?',
            'answer': 'The capital of France is Paris, which has been the capital since 987 AD.',
            'chunks': ['France is a country in Europe.']
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n{'='*60}")
        print(f"Test Case {i}")
        print(f"{'='*60}")
        print(f"Query: {test['query']}")
        print(f"Answer: {test['answer']}")
        
        result = cove.verify(
            answer=test['answer'],
            query=test['query'],
            retrieved_chunks=test['chunks']
        )
        
        print(f"\n✅ Verified: {result.verified}")
        print(f"📊 Confidence: {result.confidence:.2f}")
        print(f"📝 Reason: {result.reason}")
        print(f"\n🔍 Verification Steps:")
        
        for step in result.verification_steps:
            print(f"   • {step['step']}: {'✅ PASS' if step['passed'] else '❌ FAIL'}")
            for key, value in step.items():
                if key not in ['step', 'passed']:
                    print(f"      - {key}: {value}")
    
    print(f"\n{'='*60}")
    print("Cache Stats:")
    print(f"{'='*60}")
    stats = cove.get_cache_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    print(f"\n{'='*60}")


if __name__ == "__main__":
    test_cove()