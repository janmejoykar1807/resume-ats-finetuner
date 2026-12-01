"""
╔══════════════════════════════════════════════════════════════════╗
║              AI RESUME BUILDER — Personal Edition               ║
║         RAG-Based Resume Optimization & ATS Scoring             ║
║                                                                  ║
║  Modules:                                                        ║
║   1. ResumeParser     — Extracts structured sections             ║
║   2. JDAnalyzer       — Pulls keywords, skills, requirements     ║
║   3. SemanticMatcher  — TF-IDF + cosine similarity matching      ║
║   4. ATSScorer        — Multi-dimensional ATS scoring            ║
║   5. ResumeGenerator  — LLM-powered resume rewriter              ║
║   6. DOCXExporter     — ATS-friendly Word document export        ║
║   7. Pipeline         — End-to-end orchestration                 ║
║                                                                  ║
║  Usage:                                                          ║
║   python resume_builder.py                                       ║
║   (Follow the interactive prompts)                               ║
╚══════════════════════════════════════════════════════════════════╝
"""

import re
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime

# ─── Optional imports (graceful degradation) ───
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("⚠ scikit-learn not installed. Semantic matching will use basic mode.")
    print("  Install with: pip install scikit-learn numpy")

try:
    from docx import Document as DocxDocument
    from docx.shared import Pt, Inches, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.style import WD_STYLE_TYPE
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False
    print("⚠ python-docx not installed. DOCX export will be disabled.")
    print("  Install with: pip install python-docx")


# Generic JD words that are not skills; kept out of keyword suggestions.
GENERIC_JD_WORDS = {'experience','build','deploy','senior','models','tools','data',
                    'product','learning','machine','engineering','frameworks','plus',
                    'best','capabilities','high','strong','including','related','field',
                    'scientist','recommendations','cloud','production','systems','year','years'}


def is_meaningful_keyword(kw: str) -> bool:
    """True if a keyword/phrase is worth suggesting (no generic word in it)."""
    generic = GENERIC_JD_WORDS | JDAnalyzer.STOP_WORDS
    return len(kw) > 3 and not any(part in generic for part in kw.lower().split())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MODULE 1: RESUME PARSER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class ResumeParser:
    """
    Parses raw resume text into structured sections.
    
    HOW IT WORKS:
    - Uses regex patterns to detect common section headers
    - Splits the resume into a dictionary of {section_name: content}
    - Extracts contact info (email, phone, LinkedIn, etc.)
    - Identifies bullet points and experience entries
    
    BEGINNER TIP:
    This is essentially "Named Entity Recognition lite" — we're finding
    structure in unstructured text using pattern matching.
    """
    
    # Common section headers that ATS systems look for
    SECTION_PATTERNS = {
        'contact':        r'(?i)^(contact\s*info|personal\s*info|personal\s*details)',
        'summary':        r'(?i)^(professional\s*summary|summary|objective|profile|about\s*me|career\s*summary)',
        'experience':     r'(?i)^(experience|work\s*experience|professional\s*experience|employment|work\s*history)',
        'education':      r'(?i)^(education|academic|qualifications|degrees)',
        'skills':         r'(?i)^(skills|technical\s*skills|core\s*competencies|competencies|technologies|tools)',
        'certifications': r'(?i)^(certifications?|licenses?|credentials?|professional\s*development)',
        'projects':       r'(?i)^(projects?|key\s*projects?|notable\s*projects?|portfolio)',
        'awards':         r'(?i)^(awards?|honors?|achievements?|recognition)',
        'publications':   r'(?i)^(publications?|research|papers?)',
        'languages':      r'(?i)^(languages?|linguistic)',
        'volunteering':   r'(?i)^(volunteer|community|extracurricular|activities)',
    }
    
    # Patterns for extracting contact information
    EMAIL_PATTERN    = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    # Starts at an optional "+" or digit/paren, allows separators, ends on a digit.
    # Handles US "(940) 555-0123" and international "+91 98765 43210" without truncating.
    PHONE_PATTERN    = r'(?:\+|\()?\d[\d\s().-]{7,}\d'
    LINKEDIN_PATTERN = r'(?:linkedin\.com/in/|linkedin:\s*)([a-zA-Z0-9_-]+)'
    GITHUB_PATTERN   = r'(?:github\.com/|github:\s*)([a-zA-Z0-9_-]+)'
    
    def parse(self, raw_text: str) -> dict:
        """
        Main parsing method. Takes raw resume text, returns structured dict.
        
        Returns:
            {
                'raw_text': str,
                'contact': { 'name': str, 'email': str, 'phone': str, ... },
                'sections': { 'summary': str, 'experience': str, ... },
                'word_count': int,
                'bullet_count': int,
            }
        """
        result = {
            'raw_text': raw_text,
            'contact': self._extract_contact(raw_text),
            'sections': self._extract_sections(raw_text),
            'word_count': len(raw_text.split()),
            'bullet_count': len(re.findall(r'(?m)^\s*[•\-\*▪►→]\s', raw_text)),
        }
        return result
    
    def _extract_contact(self, text: str) -> dict:
        """Extract contact information from the top portion of the resume."""
        # Usually contact info is in the first 5-6 lines
        top_lines = '\n'.join(text.strip().split('\n')[:8])
        
        contact = {
            'name': text.strip().split('\n')[0].strip() if text.strip() else '',
            'email': '',
            'phone': '',
            'linkedin': '',
            'github': '',
            'location': '',
        }
        
        email_match = re.search(self.EMAIL_PATTERN, top_lines)
        if email_match:
            contact['email'] = email_match.group()
        
        phone_match = re.search(self.PHONE_PATTERN, top_lines)
        if phone_match:
            contact['phone'] = phone_match.group().strip()
        
        linkedin_match = re.search(self.LINKEDIN_PATTERN, text, re.IGNORECASE)
        if linkedin_match:
            contact['linkedin'] = linkedin_match.group()
        
        github_match = re.search(self.GITHUB_PATTERN, text, re.IGNORECASE)
        if github_match:
            contact['github'] = github_match.group()
        
        # Location: look for City, State or City, Country patterns
        loc_match = re.search(r'(?i)([A-Z][a-z]+(?:\s[A-Z][a-z]+)*,\s*[A-Z]{2,}(?:\s\d{5})?)', top_lines)
        if loc_match:
            contact['location'] = loc_match.group().strip()
        
        return contact
    
    def _extract_sections(self, text: str) -> dict:
        """Split resume text into labeled sections."""
        lines = text.split('\n')
        sections = {}
        current_section = 'header'  # Everything before the first section header
        current_content = []
        
        for line in lines:
            stripped = line.strip()
            matched_section = None
            
            for section_name, pattern in self.SECTION_PATTERNS.items():
                if re.match(pattern, stripped):
                    matched_section = section_name
                    break
            
            # Also catch ALL-CAPS headers (common in resumes)
            if not matched_section and stripped.isupper() and 2 <= len(stripped.split()) <= 5 and len(stripped) > 3:
                for section_name, pattern in self.SECTION_PATTERNS.items():
                    if re.match(pattern, stripped):
                        matched_section = section_name
                        break
                # If it's all caps but doesn't match known patterns, use it as-is
                if not matched_section and len(stripped) > 3:
                    matched_section = stripped.lower().replace(' ', '_')
            
            if matched_section:
                # Save previous section
                if current_content:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = matched_section
                current_content = []
            else:
                current_content.append(line)
        
        # Save last section
        if current_content:
            sections[current_section] = '\n'.join(current_content).strip()
        
        return sections


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MODULE 2: JOB DESCRIPTION ANALYZER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class JDAnalyzer:
    """
    Analyzes a Job Description to extract:
    - Required skills (hard & soft)
    - Experience requirements
    - Education requirements
    - Key action words/phrases
    - Priority keywords (by frequency)
    
    HOW IT WORKS:
    - Uses keyword frequency analysis
    - Detects requirement patterns ("must have", "X+ years", etc.)
    - Categorizes skills into hard skills vs soft skills
    - Ranks keywords by importance (frequency × position weight)
    
    BEGINNER TIP:
    This is a simplified version of "Information Extraction" — a core NLP task.
    In production, you'd use spaCy NER or a fine-tuned BERT model for this.
    """
    
    STOP_WORDS = {
        'the','a','an','is','are','was','were','be','been','being','have','has','had',
        'do','does','did','will','would','shall','should','may','might','must','can',
        'could','and','but','or','nor','for','yet','so','in','on','at','to','from',
        'by','with','about','against','between','through','during','before','after',
        'above','below','of','up','down','out','off','over','under','again','further',
        'then','once','here','there','when','where','why','how','all','each','every',
        'both','few','more','most','other','some','such','no','not','only','own',
        'same','than','too','very','just','because','as','until','while','that',
        'which','who','whom','this','these','those','am','it','its','we','they',
        'them','their','our','your','my','what','into','also','if','any','you',
        'including','within','across','well','work','working','role','team','join',
        'looking','ability','strong','knowledge','new','company','position','ideal',
        'candidate','job','etc','like','able','using','use','used','related','including',
    }
    
    SOFT_SKILL_KEYWORDS = {
        'communication','leadership','teamwork','problem-solving','problem solving',
        'critical thinking','time management','adaptability','creativity','collaboration',
        'attention to detail','interpersonal','organizational','negotiation','presentation',
        'mentoring','coaching','stakeholder management','strategic thinking','analytical',
        'self-motivated','proactive','innovative','decision-making','conflict resolution',
    }
    
    def analyze(self, jd_text: str) -> dict:
        """
        Analyze a job description and return structured requirements.
        
        Returns:
            {
                'title': str,
                'keywords': [(word, frequency), ...],
                'hard_skills': [str, ...],
                'soft_skills': [str, ...],
                'experience_years': int or None,
                'education': [str, ...],
                'requirements': [str, ...],     # "must have" items
                'nice_to_haves': [str, ...],    # "preferred" items
                'action_phrases': [str, ...],   # key bi/trigrams
            }
        """
        result = {
            'title': self._extract_title(jd_text),
            'keywords': self._extract_keywords(jd_text),
            'hard_skills': [],
            'soft_skills': [],
            'experience_years': self._extract_experience_years(jd_text),
            'education': self._extract_education(jd_text),
            'requirements': self._extract_requirements(jd_text),
            'nice_to_haves': self._extract_nice_to_haves(jd_text),
            'action_phrases': self._extract_phrases(jd_text),
        }
        
        # Categorize skills
        all_kw = [w for w, _ in result['keywords']]
        for kw in all_kw:
            if kw.lower() in self.SOFT_SKILL_KEYWORDS:
                result['soft_skills'].append(kw)
            elif len(kw) > 2:
                result['hard_skills'].append(kw)
        
        result['hard_skills'] = result['hard_skills'][:30]
        result['soft_skills'] = result['soft_skills'][:10]
        
        return result
    
    def _extract_title(self, text: str) -> str:
        """Extract job title (usually the first meaningful line)."""
        lines = text.strip().split('\n')
        for line in lines[:5]:
            stripped = line.strip()
            if 5 < len(stripped) < 100 and not stripped.startswith('http'):
                return stripped
        return "Unknown Position"
    
    def _extract_keywords(self, text: str) -> list:
        """Extract and rank keywords by frequency."""
        words = re.findall(r'[a-zA-Z][a-zA-Z+#.-]*[a-zA-Z+#]|[a-zA-Z]{3,}', text.lower())
        filtered = [w for w in words if w not in self.STOP_WORDS and len(w) > 2]
        counts = Counter(filtered)
        return counts.most_common(50)
    
    def _extract_experience_years(self, text: str) -> int:
        """Extract required years of experience."""
        patterns = [
            r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)',
            r'(?:minimum|at least|min)\s*(\d+)\s*(?:years?|yrs?)',
            r'(\d+)\s*-\s*\d+\s*(?:years?|yrs?)',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return int(match.group(1))
        return None
    
    def _extract_education(self, text: str) -> list:
        """Extract education requirements."""
        edu_patterns = [
            r"(?:bachelor'?s?|master'?s?|mba|phd|doctorate|associate'?s?)\s*(?:degree)?\s*(?:in\s+[a-zA-Z\s,]+)?",
            r'(?:b\.?s\.?|m\.?s\.?|b\.?a\.?|m\.?a\.?|b\.?tech|m\.?tech)\s*(?:in\s+[a-zA-Z\s]+)?',
        ]
        results = []
        for pattern in edu_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            results.extend([m.strip() for m in matches])
        return list(set(results))[:5]
    
    def _extract_requirements(self, text: str) -> list:
        """Extract 'must have' requirements."""
        patterns = [
            r'(?:must\s+have|required|essential|mandatory)[:\s]*([^\n.]+)',
            r'(?:^|\n)\s*[•\-\*]\s*(.+?(?:required|must|essential))',
        ]
        results = []
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            results.extend([m.strip() for m in matches])
        return results[:10]
    
    def _extract_nice_to_haves(self, text: str) -> list:
        """Extract 'nice to have' / preferred qualifications."""
        patterns = [
            r'(?:nice\s+to\s+have|preferred|bonus|desirable|plus)[:\s]*([^\n.]+)',
            r'(?:^|\n)\s*[•\-\*]\s*(.+?(?:preferred|nice to have|bonus|plus))',
        ]
        results = []
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            results.extend([m.strip() for m in matches])
        return results[:10]
    
    def _extract_phrases(self, text: str) -> list:
        """Extract important bi-grams and tri-grams."""
        words = re.findall(r'[a-zA-Z][a-zA-Z+#.-]*[a-zA-Z+#]|[a-zA-Z]{3,}', text.lower())
        filtered = [w for w in words if w not in self.STOP_WORDS and len(w) > 2]
        
        bigrams = [f"{filtered[i]} {filtered[i+1]}" for i in range(len(filtered)-1)]
        trigrams = [f"{filtered[i]} {filtered[i+1]} {filtered[i+2]}" for i in range(len(filtered)-2)]
        
        bigram_counts = Counter(bigrams)
        trigram_counts = Counter(trigrams)
        
        # Return phrases that appear more than once
        phrases = [(p, c) for p, c in bigram_counts.most_common(20) if c >= 2]
        phrases += [(p, c) for p, c in trigram_counts.most_common(10) if c >= 2]
        
        return [p for p, _ in sorted(phrases, key=lambda x: -x[1])][:15]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MODULE 3: SEMANTIC MATCHER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class SemanticMatcher:
    """
    Matches resume content against job description using TF-IDF + cosine similarity.
    
    HOW IT WORKS:
    - Converts both texts into TF-IDF vectors (numerical representations)
    - Computes cosine similarity to measure "how close" they are
    - Identifies which specific keywords are matched vs missing
    - Calculates section-level alignment scores
    
    BEGINNER TIP:
    TF-IDF (Term Frequency × Inverse Document Frequency) is the simplest
    form of text embedding. In production, you'd use sentence-transformers
    or OpenAI embeddings for much better semantic understanding.
    
    For example, TF-IDF won't know that "ML" and "Machine Learning" are the same,
    but sentence-transformers would. This is a great starting point though!
    """
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words='english',
            ngram_range=(1, 2),     # Capture single words AND two-word phrases
            max_features=500,       # Limit vocabulary size
            min_df=1,
            # Only 2 documents are fitted (resume, JD). Any max_df < 1.0 drops every
            # term the two share, which forces similarity to 0 and hides all matches.
            max_df=1.0,
        ) if HAS_SKLEARN else None
    
    def compute_similarity(self, resume_text: str, jd_text: str) -> dict:
        """
        Compute semantic similarity between resume and JD.
        
        Returns:
            {
                'overall_similarity': float (0-1),
                'matched_keywords': [str],
                'missing_keywords': [str],
                'keyword_match_rate': float (0-1),
                'top_resume_terms': [(word, score)],
                'top_jd_terms': [(word, score)],
                'gap_analysis': str,
            }
        """
        if not HAS_SKLEARN:
            return self._basic_matching(resume_text, jd_text)
        
        # Fit TF-IDF on both documents
        tfidf_matrix = self.vectorizer.fit_transform([resume_text, jd_text])
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Overall cosine similarity
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        
        # Get important terms for each document
        resume_scores = tfidf_matrix[0].toarray()[0]
        jd_scores = tfidf_matrix[1].toarray()[0]
        
        # Top terms in each
        resume_top_idx = np.argsort(resume_scores)[-20:][::-1]
        jd_top_idx = np.argsort(jd_scores)[-30:][::-1]
        
        top_resume_terms = [(feature_names[i], round(resume_scores[i], 3)) for i in resume_top_idx if resume_scores[i] > 0]
        top_jd_terms = [(feature_names[i], round(jd_scores[i], 3)) for i in jd_top_idx if jd_scores[i] > 0]
        
        # Keyword matching
        jd_important = {feature_names[i] for i in jd_top_idx if jd_scores[i] > 0.05}
        resume_words_set = set(resume_text.lower().split())
        
        matched = []
        missing = []
        for kw in jd_important:
            # Check if keyword (or its parts) exist in resume
            if kw in resume_text.lower() or all(part in resume_words_set for part in kw.split()):
                matched.append(kw)
            else:
                missing.append(kw)
        
        match_rate = len(matched) / max(len(jd_important), 1)
        
        # Gap analysis summary
        gap = self._generate_gap_analysis(matched, missing, similarity)
        
        return {
            'overall_similarity': round(similarity, 3),
            'matched_keywords': sorted(matched),
            'missing_keywords': sorted(missing),
            'keyword_match_rate': round(match_rate, 3),
            'top_resume_terms': top_resume_terms[:15],
            'top_jd_terms': top_jd_terms[:15],
            'gap_analysis': gap,
        }
    
    def _basic_matching(self, resume_text: str, jd_text: str) -> dict:
        """Fallback matching without sklearn."""
        resume_words = set(re.findall(r'[a-z]{3,}', resume_text.lower()))
        jd_words = set(re.findall(r'[a-z]{3,}', jd_text.lower()))
        
        stop = JDAnalyzer.STOP_WORDS
        resume_words -= stop
        jd_words -= stop
        
        matched = list(resume_words & jd_words)
        missing = list(jd_words - resume_words)
        
        match_rate = len(matched) / max(len(jd_words), 1)
        similarity = match_rate  # Simple proxy
        
        return {
            'overall_similarity': round(similarity, 3),
            'matched_keywords': sorted(matched)[:30],
            'missing_keywords': sorted(missing, key=lambda x: -len(x))[:20],
            'keyword_match_rate': round(match_rate, 3),
            'top_resume_terms': [],
            'top_jd_terms': [],
            'gap_analysis': self._generate_gap_analysis(matched, missing, similarity),
        }
    
    def _generate_gap_analysis(self, matched, missing, similarity) -> str:
        """Generate a human-readable gap analysis."""
        if similarity > 0.6:
            level = "STRONG"
            advice = "Your resume is well-aligned. Focus on fine-tuning keyword placement."
        elif similarity > 0.35:
            level = "MODERATE"
            advice = "Good foundation, but several key terms from the JD are missing."
        else:
            level = "WEAK"
            advice = "Significant gaps exist. Major keyword integration needed."
        
        return (
            f"Alignment Level: {level} ({similarity:.0%})\n"
            f"{advice}\n"
            f"Keywords Matched: {len(matched)} | Missing: {len(missing)}"
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MODULE 4: ATS SCORER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class ATSScorer:
    """
    Scores a resume for ATS (Applicant Tracking System) compatibility.
    
    SCORING DIMENSIONS (weighted):
    - Keyword Match (40%): How many JD keywords appear in the resume
    - Section Structure (20%): Are standard ATS sections present?
    - Formatting (15%): ATS-friendly formatting (no tables, images, etc.)
    - Quantification (10%): Does the resume have measurable achievements?
    - Action Verbs (10%): Strong, active language?
    - Length (5%): Appropriate resume length?
    
    HOW ATS WORKS (beginner context):
    Real ATS systems (Workday, Greenhouse, Lever, Taleo) parse resumes
    and rank them by keyword match to the job description. They look for:
    - Exact keyword matches (case-insensitive)
    - Standard section headers they can categorize
    - Clean text without formatting artifacts
    - Dates in recognizable formats
    """
    
    WEIGHTS = {
        'keyword_match':   0.40,
        'section_structure': 0.20,
        'formatting':      0.15,
        'quantification':  0.10,
        'action_verbs':    0.10,
        'length':          0.05,
    }
    
    REQUIRED_SECTIONS = ['summary', 'experience', 'education', 'skills']
    BONUS_SECTIONS = ['certifications', 'projects', 'awards', 'publications']
    
    ACTION_VERBS = [
        'achieved','administered','analyzed','built','collaborated','created',
        'delivered','designed','developed','directed','drove','enabled',
        'engineered','established','executed','generated','grew','implemented',
        'improved','increased','initiated','launched','led','managed',
        'mentored','negotiated','optimized','orchestrated','pioneered',
        'reduced','revamped','scaled','spearheaded','streamlined','supervised',
        'transformed','architected','automated','consolidated','cultivated',
    ]
    
    def score(self, parsed_resume: dict, jd_analysis: dict, semantic_match: dict) -> dict:
        """
        Compute comprehensive ATS score.
        
        Returns:
            {
                'overall_score': int (0-100),
                'subscores': { dimension: { score: int, max: 100, details: str } },
                'grade': str (A+, A, B+, B, C+, C, D, F),
                'recommendations': [str],
                'pass_likelihood': str,
            }
        """
        subscores = {}
        
        # 1. Keyword Match Score
        km_score = min(100, int(semantic_match.get('keyword_match_rate', 0) * 130))
        subscores['keyword_match'] = {
            'score': km_score,
            'max': 100,
            'details': f"Matched {len(semantic_match.get('matched_keywords',[]))} of {len(semantic_match.get('matched_keywords',[]))+len(semantic_match.get('missing_keywords',[]))} key terms",
        }
        
        # 2. Section Structure Score
        found = parsed_resume.get('sections', {})
        required_found = sum(1 for s in self.REQUIRED_SECTIONS if s in found)
        bonus_found = sum(1 for s in self.BONUS_SECTIONS if s in found)
        section_score = int((required_found / len(self.REQUIRED_SECTIONS)) * 80 + min(bonus_found * 5, 20))
        subscores['section_structure'] = {
            'score': section_score,
            'max': 100,
            'details': f"Required: {required_found}/{len(self.REQUIRED_SECTIONS)} | Bonus: {bonus_found} found",
        }
        
        # 3. Formatting Score
        raw = parsed_resume.get('raw_text', '')
        fmt_issues = []
        fmt_score = 100
        
        if re.search(r'\[image\]|\[logo\]|\[chart\]|\[table\]', raw, re.I):
            fmt_score -= 25
            fmt_issues.append("Graphics/images detected (ATS can't parse these)")
        if re.search(r'\t{2,}|  {4,}', raw):
            fmt_score -= 10
            fmt_issues.append("Excessive spacing/tabs detected")
        if not re.search(r'\d{4}', raw):
            fmt_score -= 15
            fmt_issues.append("No dates found (ATS needs date parsing)")
        if len(raw.split('\n')) < 10:
            fmt_score -= 15
            fmt_issues.append("Very short — may lack sufficient detail")
        
        subscores['formatting'] = {
            'score': max(0, fmt_score),
            'max': 100,
            'details': '; '.join(fmt_issues) if fmt_issues else 'Clean ATS-friendly formatting',
        }
        
        # 4. Quantification Score
        quant_patterns = [
            r'\d+\s*%', r'\$\s*[\d,.]+[KkMmBb]?', r'\d+\s*\+',
            r'(?:increased|decreased|improved|reduced|generated|saved|grew|boosted)\s+(?:by\s+)?\d+',
        ]
        quant_count = sum(len(re.findall(p, raw, re.I)) for p in quant_patterns)
        quant_score = min(100, quant_count * 15)
        subscores['quantification'] = {
            'score': quant_score,
            'max': 100,
            'details': f"Found {quant_count} quantified achievements",
        }
        
        # 5. Action Verbs Score
        raw_lower = raw.lower()
        verb_count = sum(1 for v in self.ACTION_VERBS if re.search(rf'\b{v}\b', raw_lower))
        verb_score = min(100, verb_count * 10)
        subscores['action_verbs'] = {
            'score': verb_score,
            'max': 100,
            'details': f"Found {verb_count} strong action verbs",
        }
        
        # 6. Length Score
        wc = parsed_resume.get('word_count', 0)
        if 300 <= wc <= 800:
            len_score = 100
            len_detail = "Optimal length for 1-page resume"
        elif 200 <= wc < 300 or 800 < wc <= 1200:
            len_score = 75
            len_detail = "Slightly outside ideal range"
        elif wc > 1200:
            len_score = 60
            len_detail = "Consider trimming — may be too long"
        else:
            len_score = 40
            len_detail = "Too short — add more detail"
        
        subscores['length'] = {
            'score': len_score,
            'max': 100,
            'details': f"{wc} words — {len_detail}",
        }
        
        # Overall weighted score
        overall = sum(subscores[dim]['score'] * weight for dim, weight in self.WEIGHTS.items())
        overall = min(100, max(0, int(overall)))
        
        # Grade
        grade = self._compute_grade(overall)
        
        # Recommendations
        recommendations = self._generate_recommendations(subscores, semantic_match, parsed_resume)
        
        # Pass likelihood
        if overall >= 80:
            likelihood = "HIGH — Your resume should pass most ATS filters"
        elif overall >= 60:
            likelihood = "MODERATE — Likely to pass basic filters but may not rank highly"
        elif overall >= 40:
            likelihood = "LOW — Needs significant optimization to pass ATS screening"
        else:
            likelihood = "VERY LOW — Major rework needed before applying"
        
        return {
            'overall_score': overall,
            'subscores': subscores,
            'grade': grade,
            'recommendations': recommendations,
            'pass_likelihood': likelihood,
        }
    
    def _compute_grade(self, score: int) -> str:
        if score >= 95: return 'A+'
        if score >= 90: return 'A'
        if score >= 85: return 'B+'
        if score >= 75: return 'B'
        if score >= 65: return 'C+'
        if score >= 55: return 'C'
        if score >= 40: return 'D'
        return 'F'
    
    def _generate_recommendations(self, subscores, semantic, parsed) -> list:
        recs = []
        
        if subscores['keyword_match']['score'] < 70:
            missing = [kw for kw in semantic.get('missing_keywords', []) if is_meaningful_keyword(kw)][:5]
            if missing:
                recs.append(f"Add these missing JD keywords: {', '.join(missing)}")
        
        if subscores['section_structure']['score'] < 80:
            found = set(parsed.get('sections', {}).keys())
            for s in self.REQUIRED_SECTIONS:
                if s not in found:
                    recs.append(f"Add a '{s.upper()}' section — ATS expects this")
        
        if subscores['quantification']['score'] < 50:
            recs.append("Add more numbers! Use metrics like %, $, or counts to quantify achievements")
        
        if subscores['action_verbs']['score'] < 50:
            recs.append("Start more bullet points with strong verbs: Led, Built, Drove, Optimized, Delivered")
        
        if subscores['formatting']['score'] < 80:
            recs.append("Remove any graphics, tables, or complex formatting that ATS can't read")
        
        if not parsed.get('contact', {}).get('email'):
            recs.append("Add your email address — ATS needs this for the contact record")
        
        if not parsed.get('contact', {}).get('linkedin'):
            recs.append("Add your LinkedIn URL — increasingly expected by recruiters")
        
        if not recs:
            recs.append("Your resume looks strong! Fine-tune keyword placement for maximum impact.")
        
        return recs


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MODULE 5: RESUME GENERATOR (LLM-Powered)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class ResumeGenerator:
    """
    Generates an optimized resume using an LLM (Claude API).
    
    If no API key is available, falls back to a rule-based rewriter
    that applies keyword injection, section restructuring, and
    bullet point enhancement.
    
    HOW IT WORKS (LLM mode):
    - Constructs a detailed prompt with the parsed resume + JD analysis
    - Sends to Claude API for intelligent rewriting
    - Post-processes the output for ATS compliance
    
    HOW IT WORKS (rule-based fallback):
    - Restructures sections in ATS-preferred order
    - Lists missing JD keywords as suggestions (never adds unverified skills)
    - Enhances bullet points with action verbs
    - Adds a tailored summary section
    
    BEGINNER TIP:
    The "RAG" aspect comes from us retrieving and analyzing the JD first,
    then using that analysis to augment the prompt we send to the LLM.
    This is Retrieval-Augmented Generation in its simplest form!
    """
    
    # Override with the ANTHROPIC_MODEL env var when this model is retired.
    DEFAULT_MODEL = "claude-sonnet-5-5"
    
    def __init__(self, api_key: str = None, model: str = None, offline: bool = False):
        # offline=True never reads ANTHROPIC_API_KEY and never calls the API.
        self.api_key = '' if offline else (api_key or os.environ.get('ANTHROPIC_API_KEY', ''))
        self.model = model or os.environ.get('ANTHROPIC_MODEL', self.DEFAULT_MODEL)
        self.suggested_keywords = []
    
    def generate(self, parsed_resume: dict, jd_analysis: dict, semantic_match: dict) -> str:
        """
        Generate an optimized resume.
        Falls back to rule-based if no API key is configured.
        """
        self.suggested_keywords = []
        if self.api_key:
            try:
                return self._llm_generate(parsed_resume, jd_analysis, semantic_match)
            except Exception as e:
                print(f"  ⚠ LLM generation failed ({e}). Using rule-based fallback.")
        
        return self._rule_based_generate(parsed_resume, jd_analysis, semantic_match)
    
    def _llm_generate(self, parsed_resume, jd_analysis, semantic_match) -> str:
        """Generate using Claude API."""
        import urllib.request
        
        missing_kw = ', '.join(semantic_match.get('missing_keywords', [])[:15])
        matched_kw = ', '.join(semantic_match.get('matched_keywords', [])[:15])
        
        prompt = f"""Rewrite this resume to be ATS-optimized for the target job.

CURRENT RESUME:
{parsed_resume['raw_text']}

TARGET JOB TITLE: {jd_analysis.get('title', 'Not specified')}
REQUIRED EXPERIENCE: {jd_analysis.get('experience_years', 'Not specified')} years
KEY HARD SKILLS NEEDED: {', '.join(jd_analysis.get('hard_skills', [])[:15])}
KEY SOFT SKILLS NEEDED: {', '.join(jd_analysis.get('soft_skills', [])[:5])}
IMPORTANT PHRASES: {', '.join(jd_analysis.get('action_phrases', [])[:10])}

ALREADY MATCHED KEYWORDS: {matched_kw}
MISSING KEYWORDS TO ADD: {missing_kw}

RULES:
1. Output ONLY the optimized resume text — no explanations or markdown.
2. Use these sections in order: CONTACT, PROFESSIONAL SUMMARY, EXPERIENCE, SKILLS, EDUCATION, CERTIFICATIONS, PROJECTS.
3. Start bullets with strong action verbs. Quantify where possible.
4. Integrate missing keywords NATURALLY — don't keyword-stuff.
5. Mirror the job title if the candidate's role is similar.
6. Keep it truthful — enhance and reframe, never fabricate.
7. Use clean plain text formatting (no tables, columns, or special characters)."""

        payload = json.dumps({
            "model": self.model,
            "max_tokens": 4000,
            "messages": [{"role": "user", "content": prompt}],
        }).encode('utf-8')
        
        req = urllib.request.Request(
            'https://api.anthropic.com/v1/messages',
            data=payload,
            headers={
                'Content-Type': 'application/json',
                'x-api-key': self.api_key,
                'anthropic-version': '2023-06-01',
            },
        )
        
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        
        return ''.join(block.get('text', '') for block in data.get('content', [])).strip()
    
    def _rule_based_generate(self, parsed_resume, jd_analysis, semantic_match) -> str:
        """
        Rule-based resume optimization (no LLM needed).
        This is a great fallback and teaches you how resume optimization works at a fundamental level.
        """
        sections = parsed_resume.get('sections', {})
        contact = parsed_resume.get('contact', {})
        missing_kw = semantic_match.get('missing_keywords', [])[:10]
        jd_title = jd_analysis.get('title', '')
        hard_skills = jd_analysis.get('hard_skills', [])
        
        output_parts = []
        
        # ── Contact Section ──
        name = contact.get('name', 'YOUR NAME')
        email = contact.get('email', 'your.email@email.com')
        phone = contact.get('phone', '(XXX) XXX-XXXX')
        location = contact.get('location', 'City, State')
        linkedin = contact.get('linkedin', '')
        
        contact_line = f"{name}\n{email} | {phone} | {location}"
        if linkedin:
            contact_line += f" | {linkedin}"
        output_parts.append(contact_line)
        
        # ── Professional Summary ──
        summary = sections.get('summary', '')
        if not summary:
            # Generate a summary from available info
            exp_text = sections.get('experience', '')
            skills_text = sections.get('skills', '')
            top_skills = ', '.join(hard_skills[:5]) if hard_skills else 'relevant skills'
            years = jd_analysis.get('experience_years', 'several')
            summary = (
                f"Results-driven professional with {years}+ years of experience "
                f"in {top_skills}. Proven track record of delivering impactful solutions "
                f"and driving measurable outcomes. Seeking to leverage expertise in a "
                f"challenging role."
            )
        
        # Missing keywords are NOT written into the resume: claiming experience the
        # candidate never listed would be fabrication. They are surfaced instead as
        # suggestions (see self.suggested_keywords) for the user to add only if true.
        self.suggested_keywords = [kw for kw in missing_kw if is_meaningful_keyword(kw)][:10]

        output_parts.append(f"\nPROFESSIONAL SUMMARY\n{summary}")
        
        # ── Experience ──
        exp = sections.get('experience', '')
        if exp:
            # Enhance bullet points with action verbs
            lines = exp.split('\n')
            enhanced_lines = []
            action_verbs = ['Led', 'Developed', 'Implemented', 'Managed', 'Designed',
                           'Optimized', 'Delivered', 'Drove', 'Built', 'Spearheaded']
            verb_idx = 0
            
            for line in lines:
                stripped = line.strip()
                if stripped.startswith(('•', '-', '*', '▪', '►', '→')):
                    bullet_text = re.sub(r'^[•\-\*▪►→]\s*', '', stripped)
                    # If doesn't start with action verb, add one
                    first_word = bullet_text.split()[0] if bullet_text.split() else ''
                    # Past-tense verbs ("Performed", "Supported") already lead the bullet;
                    # prefixing another verb would produce "Led performed ...".
                    already_verb = first_word.lower().endswith('ed') or \
                        first_word.lower() in [v.lower() for v in ATSScorer.ACTION_VERBS]
                    if first_word and not already_verb:
                        bullet_text = f"{action_verbs[verb_idx % len(action_verbs)]} {bullet_text[0].lower()}{bullet_text[1:]}"
                        verb_idx += 1
                    enhanced_lines.append(f"  - {bullet_text}")
                else:
                    enhanced_lines.append(line)
            
            output_parts.append(f"\nEXPERIENCE\n" + '\n'.join(enhanced_lines))
        
        # ── Skills ──
        skills = sections.get('skills', '')
        # Merge existing skills with JD skills — filter out generic words
        skill_blacklist = {'experience','build','deploy','senior','models','tools','data',
                          'product','learning','machine','engineering','frameworks','plus',
                          'best','capabilities','high','strong','including','related','field',
                          'role','team','work','ability','knowledge','company','looking',
                          'candidate','join','well','new','position','ideal','scientist',
                          'recommendations','cloud','production','systems','year','years'}
        all_skills = set()
        if skills:
            # Extract existing skill names
            # Split on list separators only; a hyphen inside a name ("scikit-learn") is not one.
            for token in re.split(r'[,|•\n]', skills):
                token = re.sub(r'^[-*▪►→]\s*', '', token.strip()).strip()
                if token and len(token) > 1:
                    all_skills.add(token)
        resume_lower = parsed_resume.get('raw_text', '').lower()
        existing_lower = ' | '.join(all_skills).lower()
        for hs in hard_skills[:15]:
            if hs.lower() in skill_blacklist or len(hs) <= 2:
                continue
            # Only list a JD skill if the resume already mentions it (truthful), and
            # skip fragments of skills already listed (e.g. "power" from "Power BI").
            if not re.search(rf'\b{re.escape(hs.lower())}\b', resume_lower):
                continue
            if re.search(rf'\b{re.escape(hs.lower())}\b', existing_lower):
                continue
            all_skills.add(hs.title() if len(hs) > 3 and hs.islower() else hs)
        
        # Remove any single generic words that slipped through
        all_skills = {s for s in all_skills if s.lower() not in skill_blacklist and len(s.strip()) > 1}
        
        if all_skills:
            skills_text = ' | '.join(sorted(all_skills, key=lambda x: x.lower()))
            output_parts.append(f"\nSKILLS\n{skills_text}")
        
        # ── Education ──
        edu = sections.get('education', '')
        if edu:
            output_parts.append(f"\nEDUCATION\n{edu}")
        
        # ── Certifications ──
        certs = sections.get('certifications', '')
        if certs:
            output_parts.append(f"\nCERTIFICATIONS\n{certs}")
        
        # ── Projects ──
        projects = sections.get('projects', '')
        if projects:
            output_parts.append(f"\nPROJECTS\n{projects}")
        
        # ── Any remaining sections ──
        handled = {'header', 'contact', 'summary', 'experience', 'skills', 'education', 'certifications', 'projects'}
        for sec_name, sec_content in sections.items():
            if sec_name not in handled and sec_content.strip():
                output_parts.append(f"\n{sec_name.upper().replace('_', ' ')}\n{sec_content}")
        
        return '\n'.join(output_parts)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MODULE 6: DOCX EXPORTER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class DOCXExporter:
    """
    Exports the optimized resume to a clean, ATS-friendly .docx file.
    
    ATS-FRIENDLY FORMATTING RULES:
    - Single column layout (no tables for layout)
    - Standard fonts (Calibri, Arial, Garamond)
    - Clear section headers (bold, slightly larger)
    - Consistent bullet formatting
    - No headers/footers with critical info
    - No text boxes, images, or graphics
    - 10-11pt body text, 0.5-1 inch margins
    
    BEGINNER TIP:
    python-docx creates Word documents programmatically.
    Think of it as writing HTML but for Word — you add paragraphs,
    runs (text with formatting), and styles.
    """
    
    def export(self, optimized_text: str, output_path: str, contact: dict = None):
        """Export optimized resume text to a .docx file."""
        if not HAS_DOCX:
            # Fallback: save as plain text
            txt_path = output_path.replace('.docx', '.txt')
            with open(txt_path, 'w') as f:
                f.write(optimized_text)
            print(f"  ⚠ python-docx not available. Saved as: {txt_path}")
            return txt_path
        
        doc = DocxDocument()
        
        # ── Page Setup ──
        section = doc.sections[0]
        section.top_margin = Inches(0.6)
        section.bottom_margin = Inches(0.6)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)
        
        # ── Define Styles ──
        style = doc.styles['Normal']
        style.font.name = 'Calibri'
        style.font.size = Pt(10.5)
        style.font.color.rgb = RGBColor(0x2D, 0x2D, 0x2D)
        style.paragraph_format.space_after = Pt(2)
        style.paragraph_format.space_before = Pt(0)
        style.paragraph_format.line_spacing = 1.15
        
        # ── Parse and Add Content ──
        lines = optimized_text.split('\n')
        is_first_line = True
        
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            
            # Name (first line — make it big and bold)
            if is_first_line and not stripped.startswith(('PROFESSIONAL', 'EXPERIENCE', 'SKILLS', 'EDUCATION')):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.space_after = Pt(2)
                run = p.add_run(stripped)
                run.font.size = Pt(18)
                run.font.bold = True
                run.font.color.rgb = RGBColor(0x1A, 0x1A, 0x2E)
                is_first_line = False
                continue
            
            is_first_line = False
            
            # Contact info line (email, phone, etc.)
            if '@' in stripped and '|' in stripped:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.space_after = Pt(8)
                run = p.add_run(stripped)
                run.font.size = Pt(9.5)
                run.font.color.rgb = RGBColor(0x55, 0x55, 0x66)
                continue
            
            # Section headers (ALL CAPS lines)
            if stripped.isupper() and len(stripped.split()) <= 5 and len(stripped) > 3:
                p = doc.add_paragraph()
                p.space_before = Pt(12)
                p.space_after = Pt(4)
                run = p.add_run(stripped)
                run.font.size = Pt(11.5)
                run.font.bold = True
                run.font.color.rgb = RGBColor(0x1A, 0x1A, 0x2E)
                
                # Add a bottom border (thin line under section header)
                from docx.oxml.ns import qn
                pPr = p._element.get_or_add_pPr()
                pBdr = pPr.makeelement(qn('w:pBdr'), {})
                bottom = pBdr.makeelement(qn('w:bottom'), {
                    qn('w:val'): 'single',
                    qn('w:sz'): '4',
                    qn('w:space'): '1',
                    qn('w:color'): '4472C4',
                })
                pBdr.append(bottom)
                pPr.append(pBdr)
                continue
            
            # Bullet points
            if stripped.startswith(('-', '•', '*', '▪', '►', '→')):
                bullet_text = re.sub(r'^[•\-\*▪►→]\s*', '', stripped)
                p = doc.add_paragraph(style='List Bullet')
                p.space_after = Pt(1)
                run = p.add_run(bullet_text)
                run.font.size = Pt(10.5)
                continue
            
            # Job titles / dates (lines with dashes between years)
            if re.search(r'\d{4}\s*[-–—]\s*(?:Present|\d{4})', stripped):
                p = doc.add_paragraph()
                p.space_before = Pt(6)
                p.space_after = Pt(1)
                # Try to split into title and date
                parts = re.split(r'\s{2,}|\t|(?<=\d{4})\s*\|\s*', stripped, maxsplit=1)
                if len(parts) >= 1:
                    run = p.add_run(parts[0])
                    run.font.bold = True
                    run.font.size = Pt(10.5)
                if len(parts) >= 2:
                    run = p.add_run(f'  |  {parts[1]}')
                    run.font.size = Pt(10)
                    run.font.color.rgb = RGBColor(0x66, 0x66, 0x77)
                continue
            
            # Regular paragraph
            p = doc.add_paragraph()
            run = p.add_run(stripped)
            run.font.size = Pt(10.5)
        
        # ── Save ──
        doc.save(output_path)
        return output_path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MODULE 7: PIPELINE — End-to-End Orchestration
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class ResumeOptimizationPipeline:
    """
    Orchestrates the full resume optimization workflow:
    
    1. Parse resume → structured data
    2. Analyze JD → requirements & keywords
    3. Semantic match → gap analysis
    4. Score original → before-score
    5. Generate optimized resume → LLM or rule-based
    6. Score optimized → after-score
    7. Export to DOCX
    
    This is your "AI Model" — the intelligence comes from the combination
    of NLP analysis, semantic matching, scoring heuristics, and LLM generation.
    
    BEGINNER TIP:
    In ML, a "model" doesn't always mean a neural network. Here, your model
    is the entire pipeline — the scoring weights, matching algorithms,
    and generation logic ARE the learned intelligence.
    """
    
    def __init__(self, api_key: str = None, offline: bool = False):
        self.parser = ResumeParser()
        self.jd_analyzer = JDAnalyzer()
        self.matcher = SemanticMatcher()
        self.scorer = ATSScorer()
        self.generator = ResumeGenerator(api_key=api_key, offline=offline)
        self.exporter = DOCXExporter()
    
    def run(self, resume_text: str, jd_text: str, output_dir: str = '.') -> dict:
        """
        Run the full optimization pipeline.
        
        Returns a complete results dictionary with scores, analysis, and file paths.
        """
        print("\n" + "="*60)
        print("  AI RESUME BUILDER — Optimization Pipeline")
        print("="*60)
        
        # Step 1: Parse Resume
        print("\n▸ Step 1/7: Parsing resume...")
        parsed = self.parser.parse(resume_text)
        print(f"  ✓ Found {len(parsed['sections'])} sections, {parsed['word_count']} words, {parsed['bullet_count']} bullets")
        print(f"  ✓ Contact: {parsed['contact'].get('name', '?')} | {parsed['contact'].get('email', 'no email')}")
        
        # Step 2: Analyze JD
        print("\n▸ Step 2/7: Analyzing job description...")
        jd_analysis = self.jd_analyzer.analyze(jd_text)
        print(f"  ✓ Job Title: {jd_analysis['title']}")
        print(f"  ✓ Experience Required: {jd_analysis.get('experience_years', 'Not specified')} years")
        print(f"  ✓ Hard Skills: {len(jd_analysis['hard_skills'])} identified")
        print(f"  ✓ Soft Skills: {len(jd_analysis['soft_skills'])} identified")
        print(f"  ✓ Key Phrases: {len(jd_analysis['action_phrases'])} found")
        
        # Step 3: Semantic Matching
        print("\n▸ Step 3/7: Computing semantic alignment...")
        match_result = self.matcher.compute_similarity(resume_text, jd_text)
        print(f"  ✓ Similarity Score: {match_result['overall_similarity']:.1%}")
        print(f"  ✓ Keywords Matched: {len(match_result['matched_keywords'])}")
        print(f"  ✓ Keywords Missing: {len(match_result['missing_keywords'])}")
        
        # Step 4: Score Original
        print("\n▸ Step 4/7: Scoring original resume...")
        before_score = self.scorer.score(parsed, jd_analysis, match_result)
        print(f"  ✓ ATS Score: {before_score['overall_score']}/100 (Grade: {before_score['grade']})")
        
        # Step 5: Generate Optimized Resume
        print("\n▸ Step 5/7: Generating optimized resume...")
        optimized_text = self.generator.generate(parsed, jd_analysis, match_result)
        print(f"  ✓ Generated {len(optimized_text.split())} words")
        
        # Step 6: Score Optimized
        print("\n▸ Step 6/7: Scoring optimized resume...")
        optimized_parsed = self.parser.parse(optimized_text)
        optimized_match = self.matcher.compute_similarity(optimized_text, jd_text)
        after_score = self.scorer.score(optimized_parsed, jd_analysis, optimized_match)
        print(f"  ✓ ATS Score: {after_score['overall_score']}/100 (Grade: {after_score['grade']})")
        improvement = after_score['overall_score'] - before_score['overall_score']
        print(f"  ✓ Improvement: +{improvement} points")
        
        # Step 7: Export
        print("\n▸ Step 7/7: Exporting to DOCX...")
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        docx_path = os.path.join(output_dir, f'optimized_resume_{timestamp}.docx')
        txt_path = os.path.join(output_dir, f'optimized_resume_{timestamp}.txt')
        
        # Always save text version
        with open(txt_path, 'w') as f:
            f.write(optimized_text)
        print(f"  ✓ Text saved: {txt_path}")
        
        # Save DOCX
        exported_path = self.exporter.export(optimized_text, docx_path, parsed.get('contact'))
        print(f"  ✓ DOCX saved: {exported_path}")
        
        # ── Print Results Summary ──
        self._print_summary(before_score, after_score, match_result, optimized_match, jd_analysis)
        
        return {
            'before_score': before_score,
            'after_score': after_score,
            'original_match': match_result,
            'optimized_match': optimized_match,
            'jd_analysis': jd_analysis,
            'optimized_text': optimized_text,
            'docx_path': exported_path,
            'txt_path': txt_path,
            'suggested_keywords': self.generator.suggested_keywords,
        }
    
    def _print_summary(self, before, after, orig_match, opt_match, jd):
        """Print a beautiful results summary."""
        print("\n" + "━"*60)
        print("  OPTIMIZATION RESULTS")
        print("━"*60)
        
        # Score comparison
        print(f"\n  BEFORE  →  AFTER")
        print(f"  {before['overall_score']:>3}/100     {after['overall_score']:>3}/100  (+{after['overall_score']-before['overall_score']} pts)")
        print(f"  Grade: {before['grade']:<4}   Grade: {after['grade']}")
        print(f"\n  {after['pass_likelihood']}")
        
        # Sub-scores
        print(f"\n  SCORE BREAKDOWN:")
        print(f"  {'Dimension':<22} {'Before':>8} {'After':>8} {'Change':>8}")
        print(f"  {'─'*22} {'─'*8} {'─'*8} {'─'*8}")
        for dim in ATSScorer.WEIGHTS:
            b = before['subscores'][dim]['score']
            a = after['subscores'][dim]['score']
            change = a - b
            sign = '+' if change > 0 else ''
            label = dim.replace('_', ' ').title()
            print(f"  {label:<22} {b:>7} {a:>7} {sign}{change:>7}")
        
        # Keywords the JD wants but the resume doesn't show (add only if true)
        if self.generator.suggested_keywords:
            print(f"\n  KEYWORDS TO CONSIDER (add only if you have this experience):")
            print("  " + ", ".join(self.generator.suggested_keywords))
        
        # Recommendations
        if after['recommendations']:
            print(f"\n  RECOMMENDATIONS:")
            for i, rec in enumerate(after['recommendations'], 1):
                print(f"  {i}. {rec}")
        
        print("\n" + "━"*60)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# INTERACTIVE CLI
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def read_multiline_input(prompt: str) -> str:
    """Read multi-line input until user enters a blank line or 'END'."""
    print(prompt)
    print("  (Paste your text, then type END on a new line and press Enter)\n")
    lines = []
    while True:
        try:
            line = input()
            if line.strip().upper() == 'END':
                break
            lines.append(line)
        except EOFError:
            break
    return '\n'.join(lines)


def main():
    """Interactive CLI for the AI Resume Builder."""
    print("""
╔══════════════════════════════════════════════════════════════════╗
║                  AI RESUME BUILDER v1.0                         ║
║            Your Personal ATS Optimization Engine                ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  This tool will:                                                 ║
║  1. Parse your resume into structured sections                   ║
║  2. Analyze the job description for requirements & keywords      ║
║  3. Compute semantic alignment between resume & JD               ║
║  4. Score your resume for ATS compatibility                      ║
║  5. Generate an optimized version                                ║
║  6. Export to a clean, ATS-friendly .docx file                   ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
    """)
    
    # API Key (optional)
    api_key = os.environ.get('ANTHROPIC_API_KEY', '')
    if not api_key:
        print("  ℹ No ANTHROPIC_API_KEY found in environment.")
        print("  → LLM-powered optimization requires an API key.")
        print("  → Falling back to rule-based optimization (still effective!).")
        print("  → To enable LLM: export ANTHROPIC_API_KEY=your_key_here\n")
    
    # Read inputs
    resume_text = read_multiline_input("📄 Paste your current resume:")
    if not resume_text.strip():
        print("❌ No resume provided. Exiting.")
        return
    
    jd_text = read_multiline_input("\n🎯 Paste the target job description:")
    if not jd_text.strip():
        print("❌ No job description provided. Exiting.")
        return
    
    # Run pipeline
    pipeline = ResumeOptimizationPipeline(api_key=api_key)
    output_dir = os.path.expanduser('~/resume_output')
    os.makedirs(output_dir, exist_ok=True)
    
    results = pipeline.run(resume_text, jd_text, output_dir=output_dir)
    
    print(f"\n  📁 Files saved to: {output_dir}/")
    print(f"  📝 Text version:  {results['txt_path']}")
    print(f"  📄 DOCX version:  {results['docx_path']}")
    print(f"\n  Done! Good luck with your application! 🎯\n")


if __name__ == '__main__':
    main()
