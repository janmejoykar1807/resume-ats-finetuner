"""
╔══════════════════════════════════════════════════════════════════════╗
║       MODULE 1: SYNTHETIC TRAINING DATA GENERATOR                   ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  WHY SYNTHETIC DATA?                                                 ║
║  Fine-tuning needs (input, output) pairs. For resume optimization:   ║
║    input  = "original resume + job description"                      ║
║    output = "ATS-optimized resume"                                   ║
║                                                                      ║
║  We can't easily collect thousands of real resume pairs, so we       ║
║  generate them synthetically using:                                  ║
║    1. Template-based generation (no API needed)                      ║
║    2. LLM-augmented generation (uses Claude for higher quality)      ║
║    3. Perturbation-based augmentation (create variants of existing)  ║
║                                                                      ║
║  BEGINNER TIP:                                                       ║
║  Synthetic data generation is a standard ML technique. GPT/Claude    ║
║  are frequently used to create training data for smaller models.     ║
║  This is called "model distillation" — a large model teaches a       ║
║  smaller one.                                                        ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import json
import random
import os
import re
import time
from typing import List, Dict, Tuple
from dataclasses import dataclass


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# KNOWLEDGE BASE — Templates for synthetic generation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SKILLS_BY_INDUSTRY = {
    "technology": {
        "hard": ["Python", "Java", "JavaScript", "React", "Node.js", "AWS", "Docker", "Kubernetes",
                 "PostgreSQL", "MongoDB", "Redis", "Git", "CI/CD", "REST APIs", "GraphQL",
                 "TypeScript", "Go", "Terraform", "Linux", "Microservices"],
        "soft": ["problem-solving", "collaboration", "communication", "agile methodology"],
        "titles": ["Software Engineer", "Backend Developer", "Full Stack Developer", "DevOps Engineer",
                   "Platform Engineer", "Site Reliability Engineer", "Engineering Manager"],
    },
    "data_science": {
        "hard": ["Python", "SQL", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch",
                 "Scikit-learn", "Pandas", "NumPy", "PySpark", "Databricks", "Power BI", "Tableau",
                 "NLP", "Computer Vision", "A/B Testing", "Statistical Analysis", "R", "Hadoop", "MLOps"],
        "soft": ["analytical thinking", "communication", "storytelling with data", "stakeholder management"],
        "titles": ["Data Scientist", "ML Engineer", "Data Analyst", "Analytics Engineer",
                   "Research Scientist", "AI Engineer", "Head of Data Science"],
    },
    "finance": {
        "hard": ["Financial Modeling", "Excel", "VBA", "Bloomberg Terminal", "SQL", "Python",
                 "Risk Analysis", "Valuation", "M&A", "DCF", "LBO", "Financial Reporting",
                 "Budgeting", "Forecasting", "SAP", "QuickBooks", "GAAP", "IFRS", "Regulatory Compliance"],
        "soft": ["attention to detail", "analytical skills", "negotiation", "client management"],
        "titles": ["Financial Analyst", "Investment Banker", "Portfolio Manager", "Risk Analyst",
                   "CFO", "Controller", "FP&A Analyst", "Quantitative Analyst"],
    },
    "marketing": {
        "hard": ["Google Analytics", "SEO", "SEM", "Content Marketing", "Social Media Marketing",
                 "HubSpot", "Salesforce", "A/B Testing", "Email Marketing", "Copywriting",
                 "Brand Strategy", "Market Research", "Google Ads", "Facebook Ads", "CRM"],
        "soft": ["creativity", "communication", "strategic thinking", "project management"],
        "titles": ["Marketing Manager", "Digital Marketing Specialist", "Content Strategist",
                   "Brand Manager", "Growth Marketing Lead", "CMO", "Product Marketing Manager"],
    },
    "healthcare": {
        "hard": ["EMR/EHR Systems", "HIPAA Compliance", "Clinical Research", "Patient Care",
                 "Medical Terminology", "Epic", "Cerner", "ICD-10 Coding", "Quality Assurance",
                 "Data Analysis", "FDA Regulations", "GCP", "Clinical Trials", "SAS"],
        "soft": ["empathy", "communication", "teamwork", "attention to detail"],
        "titles": ["Healthcare Analyst", "Clinical Research Coordinator", "Health Informatics Specialist",
                   "Quality Improvement Manager", "Biostatistician", "Medical Director"],
    },
    "engineering": {
        "hard": ["CAD/CAM", "SolidWorks", "AutoCAD", "MATLAB", "Simulink", "FEA Analysis",
                 "Project Management", "Six Sigma", "Lean Manufacturing", "PLC Programming",
                 "GD&T", "ISO 9001", "Root Cause Analysis", "FMEA", "3D Printing"],
        "soft": ["problem-solving", "teamwork", "technical communication", "leadership"],
        "titles": ["Mechanical Engineer", "Electrical Engineer", "Civil Engineer", "Process Engineer",
                   "Manufacturing Engineer", "Systems Engineer", "VP Engineering"],
    },
    "product_management": {
        "hard": ["Jira", "Confluence", "Product Roadmapping", "User Research", "A/B Testing",
                 "SQL", "Data Analysis", "Figma", "Agile/Scrum", "OKRs", "PRDs",
                 "Market Analysis", "Competitive Analysis", "Customer Journey Mapping"],
        "soft": ["stakeholder management", "strategic thinking", "communication", "leadership"],
        "titles": ["Product Manager", "Senior PM", "Group PM", "Director of Product",
                   "VP Product", "Chief Product Officer", "Technical Product Manager"],
    },
    "consulting": {
        "hard": ["PowerPoint", "Excel", "Financial Modeling", "Market Sizing", "Case Analysis",
                 "Data Analysis", "SQL", "Tableau", "Process Optimization", "Change Management",
                 "Stakeholder Management", "Strategy", "Business Development"],
        "soft": ["communication", "structured thinking", "client management", "leadership"],
        "titles": ["Management Consultant", "Strategy Consultant", "Business Analyst",
                   "Senior Consultant", "Principal", "Partner", "Associate"],
    },
    "sales": {
        "hard": ["Salesforce", "HubSpot", "Cold Calling", "Pipeline Management", "CRM",
                 "Sales Forecasting", "Contract Negotiation", "Lead Generation", "Account Management",
                 "Revenue Operations", "Sales Enablement", "Prospecting"],
        "soft": ["negotiation", "relationship building", "communication", "resilience"],
        "titles": ["Sales Representative", "Account Executive", "Sales Manager",
                   "VP Sales", "Business Development Manager", "Sales Director"],
    },
    "human_resources": {
        "hard": ["HRIS", "Workday", "ADP", "Recruiting", "Onboarding", "Performance Management",
                 "Compensation & Benefits", "Employee Relations", "FMLA", "ADA Compliance",
                 "Talent Acquisition", "Succession Planning", "Learning & Development"],
        "soft": ["empathy", "communication", "conflict resolution", "organizational skills"],
        "titles": ["HR Manager", "Recruiter", "HRBP", "Talent Acquisition Lead",
                   "VP Human Resources", "Chief People Officer", "HR Analyst"],
    },
}

COMPANIES = [
    "TechNova Solutions", "Apex Dynamics", "CloudScale Inc", "DataForge Analytics",
    "Pinnacle Systems", "NexGen Corp", "Velocity Partners", "Summit Technologies",
    "CoreBridge Consulting", "Atlas Digital", "Meridian Health", "Quantum Financial",
    "Zenith Engineering", "Catalyst Labs", "BlueSky Ventures", "Horizon Group",
    "Prism Analytics", "Vector Labs", "Omega Systems", "Nova Enterprises",
]

UNIVERSITIES = [
    ("MIT", "Massachusetts Institute of Technology"),
    ("Stanford", "Stanford University"),
    ("IIT Bombay", "Indian Institute of Technology Bombay"),
    ("IIM Ahmedabad", "Indian Institute of Management Ahmedabad"),
    ("UC Berkeley", "University of California, Berkeley"),
    ("Georgia Tech", "Georgia Institute of Technology"),
    ("NUS", "National University of Singapore"),
    ("University of Michigan", "University of Michigan"),
    ("Carnegie Mellon", "Carnegie Mellon University"),
    ("University of Toronto", "University of Toronto"),
    ("Oxford", "University of Oxford"),
    ("ETH Zurich", "ETH Zurich"),
]

LOCATIONS = [
    "San Francisco, CA", "New York, NY", "Seattle, WA", "Austin, TX",
    "Boston, MA", "Chicago, IL", "Denver, CO", "Los Angeles, CA",
    "Bangalore, India", "Hyderabad, India", "London, UK", "Toronto, Canada",
    "Singapore", "Berlin, Germany", "Sydney, Australia",
]

ACTION_VERBS = [
    "Led", "Developed", "Implemented", "Designed", "Managed", "Optimized",
    "Spearheaded", "Orchestrated", "Delivered", "Built", "Launched", "Drove",
    "Achieved", "Streamlined", "Automated", "Transformed", "Scaled",
    "Pioneered", "Established", "Revamped", "Architected", "Mentored",
    "Negotiated", "Generated", "Reduced", "Increased", "Created",
]

METRICS = [
    ("revenue", ["${}M", "${}K"]),
    ("efficiency", ["{}%", "{}x"]),
    ("users", ["{} users", "{}K users", "{}M users"]),
    ("time", ["{} hours/week", "{} days", "{}%"]),
    ("cost", ["${}K", "${}M", "{}%"]),
    ("team", ["{} engineers", "{} people", "{}-person team"]),
]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATA GENERATOR CLASS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class SyntheticDataGenerator:
    """
    Generates synthetic (resume, job_description, optimized_resume) triples
    for fine-tuning a seq2seq model.
    
    Three generation strategies:
    1. Template-based: Fast, no API needed, good for bootstrap
    2. LLM-augmented: Uses Claude to create high-quality pairs
    3. Perturbation: Creates variations of existing samples
    """
    
    def __init__(self, api_key: str = ""):
        self.api_key = api_key
        self.rng = random.Random(42)
    
    # ─────────────────────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────────────────────
    
    def generate_dataset(self, num_samples: int, output_path: str,
                         use_llm: bool = False) -> str:
        """
        Generate a full training dataset and save to JSONL.
        
        Each line is: {"source": "...", "target": "..."}
        where source = instruction + resume + JD
        and target = optimized resume
        
        Args:
            num_samples: Number of training pairs to generate
            output_path: Where to save the JSONL file
            use_llm: Whether to use Claude API for higher quality
            
        Returns:
            Path to the generated dataset file
        """
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        
        samples = []
        
        # Strategy mix
        if use_llm and self.api_key:
            # 60% LLM-generated, 20% template, 20% perturbation
            n_llm = int(num_samples * 0.6)
            n_template = int(num_samples * 0.2)
            n_perturb = num_samples - n_llm - n_template
        else:
            # 70% template, 30% perturbation
            n_llm = 0
            n_template = int(num_samples * 0.7)
            n_perturb = num_samples - n_template
        
        print(f"\n  Generating {num_samples} training samples...")
        print(f"    Template-based: {n_template}")
        if n_llm > 0:
            print(f"    LLM-augmented:  {n_llm}")
        print(f"    Perturbations:  {n_perturb}")
        
        # 1. Template-based
        print(f"\n  ▸ Generating {n_template} template-based samples...")
        for i in range(n_template):
            sample = self._generate_template_sample()
            samples.append(sample)
            if (i + 1) % 50 == 0:
                print(f"    {i+1}/{n_template} done")
        
        # 2. LLM-augmented
        if n_llm > 0:
            print(f"\n  ▸ Generating {n_llm} LLM-augmented samples...")
            for i in range(n_llm):
                sample = self._generate_llm_sample()
                if sample:
                    samples.append(sample)
                if (i + 1) % 10 == 0:
                    print(f"    {i+1}/{n_llm} done")
                time.sleep(0.5)  # Rate limiting
        
        # 3. Perturbation-based
        if samples and n_perturb > 0:
            print(f"\n  ▸ Generating {n_perturb} perturbation samples...")
            base_samples = samples.copy()
            for i in range(n_perturb):
                base = self.rng.choice(base_samples)
                perturbed = self._perturb_sample(base)
                samples.append(perturbed)
        
        # Shuffle
        self.rng.shuffle(samples)
        
        # Save as JSONL
        with open(output_path, 'w') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        print(f"\n  ✓ Saved {len(samples)} samples to {output_path}")
        print(f"    File size: {os.path.getsize(output_path) / 1024:.1f} KB")
        
        return output_path
    
    # ─────────────────────────────────────────────────────────
    # STRATEGY 1: TEMPLATE-BASED GENERATION
    # ─────────────────────────────────────────────────────────
    
    def _generate_template_sample(self) -> Dict[str, str]:
        """
        Generate a single (resume, JD, optimized_resume) triple using templates.
        
        HOW IT WORKS:
        1. Pick random industry, level, and profile
        2. Generate a "weak" resume (missing keywords, poor structure)
        3. Generate a matching JD
        4. Generate the "optimized" version (keywords added, better structure)
        
        The model learns: given (weak_resume, JD) → produce optimized_resume
        """
        # Pick parameters
        industry = self.rng.choice(list(SKILLS_BY_INDUSTRY.keys()))
        info = SKILLS_BY_INDUSTRY[industry]
        level_idx = self.rng.randint(0, min(4, len(info["titles"]) - 1))
        years = {0: (0, 2), 1: (3, 5), 2: (5, 8), 3: (8, 12), 4: (12, 20)}
        min_yr, max_yr = years.get(level_idx, (3, 7))
        exp_years = self.rng.randint(min_yr, max_yr)
        
        title = self.rng.choice(info["titles"])
        company = self.rng.choice(COMPANIES)
        prev_company = self.rng.choice([c for c in COMPANIES if c != company])
        location = self.rng.choice(LOCATIONS)
        uni_short, uni_full = self.rng.choice(UNIVERSITIES)
        name = self._random_name()
        email = f"{name.lower().replace(' ', '.')}@email.com"
        
        # Select skills (JD will want more than resume has)
        all_hard = info["hard"]
        jd_skills = self.rng.sample(all_hard, min(len(all_hard), self.rng.randint(8, 14)))
        # Resume has only some of the JD skills (creating a gap to optimize)
        resume_skills = self.rng.sample(jd_skills, max(3, len(jd_skills) - self.rng.randint(2, 5)))
        # Plus some the JD doesn't mention
        extra_skills = [s for s in all_hard if s not in jd_skills]
        resume_skills += self.rng.sample(extra_skills, min(len(extra_skills), 2))
        
        missing_skills = [s for s in jd_skills if s not in resume_skills]
        soft_skills = self.rng.sample(info["soft"], min(len(info["soft"]), 2))
        
        # ── Generate WEAK resume (the "before") ──
        weak_resume = self._build_weak_resume(
            name, email, location, title, company, prev_company,
            resume_skills, exp_years, uni_full, level_idx
        )
        
        # ── Generate JD ──
        jd = self._build_job_description(
            title, jd_skills, soft_skills, exp_years, industry
        )
        
        # ── Generate OPTIMIZED resume (the "after") ──
        optimized = self._build_optimized_resume(
            name, email, location, title, company, prev_company,
            jd_skills, resume_skills, missing_skills, soft_skills,
            exp_years, uni_full, level_idx, industry
        )
        
        # Format as training sample
        source = self._format_source(weak_resume, jd)
        target = optimized
        
        return {"source": source, "target": target}
    
    def _build_weak_resume(self, name, email, location, title, company,
                           prev_company, skills, exp_years, university, level):
        """Build a resume with common weaknesses ATS tools would flag."""
        
        # Weak: no summary, passive voice, no metrics, poor section headers
        bullets_current = [
            f"Responsible for {self.rng.choice(['managing', 'handling', 'working on'])} {self.rng.choice(['various projects', 'team deliverables', 'client requests'])}",
            f"Worked with the team on {self.rng.choice(['development tasks', 'system improvements', 'project implementations'])}",
            f"Helped with {self.rng.choice(['data analysis', 'reporting', 'presentations', 'documentation'])}",
            f"Assisted in {self.rng.choice(['testing', 'deployment', 'maintenance', 'upgrades'])} activities",
        ]
        
        bullets_prev = [
            f"Was part of the team that {self.rng.choice(['built', 'maintained', 'updated'])} {self.rng.choice(['the platform', 'systems', 'applications'])}",
            f"Did {self.rng.choice(['analysis', 'research', 'planning'])} for {self.rng.choice(['projects', 'clients', 'stakeholders'])}",
            f"Participated in {self.rng.choice(['meetings', 'reviews', 'sprints'])} regularly",
        ]
        
        start_year = 2024 - exp_years
        mid_year = start_year + max(1, exp_years // 2)
        
        resume = f"""{name}
{email} | {location}

Work Experience

{title}
{company}
{mid_year} - Present
{''.join(chr(10) + '- ' + b for b in bullets_current)}

{self.rng.choice(['Junior ' + title, 'Associate', title.split()[0] + ' Analyst'])}
{prev_company}
{start_year} - {mid_year}
{''.join(chr(10) + '- ' + b for b in bullets_prev)}

Education
{self.rng.choice(["Bachelor's", "B.S.", "B.Tech"])} - {university} ({start_year - 4})

Skills
{', '.join(skills)}"""
        
        return resume
    
    def _build_job_description(self, title, skills, soft_skills, min_years, industry):
        """Build a realistic job description."""
        
        responsibilities = [
            f"Design and implement {self.rng.choice(['scalable', 'robust', 'innovative'])} solutions using {self.rng.choice(skills[:3])}",
            f"Collaborate with cross-functional teams including {self.rng.choice(['engineering', 'product', 'design', 'marketing'])} and {self.rng.choice(['leadership', 'stakeholders', 'clients'])}",
            f"Lead {self.rng.choice(['technical', 'strategic', 'operational'])} initiatives that drive {self.rng.choice(['business growth', 'efficiency', 'innovation'])}",
            f"Mentor and guide {self.rng.choice(['junior team members', 'analysts', 'engineers'])}",
            f"Present findings and recommendations to {self.rng.choice(['executive leadership', 'senior stakeholders', 'C-suite'])}",
            f"Drive adoption of best practices in {self.rng.choice(skills[2:5])}",
        ]
        
        jd = f"""{self.rng.choice(['Senior ', 'Lead ', ''])}{title}

About the Role:
We are seeking a talented {title} to join our {self.rng.choice(['growing', 'dynamic', 'innovative'])} team. You will {self.rng.choice(['build', 'lead', 'drive'])} {self.rng.choice(['critical projects', 'key initiatives', 'high-impact programs'])} that {self.rng.choice(['transform our business', 'drive growth', 'power our products'])}.

Responsibilities:
{''.join(chr(10) + '- ' + r for r in self.rng.sample(responsibilities, min(len(responsibilities), 4)))}

Requirements:
- {min_years}+ years of experience in {industry.replace('_', ' ')} or related field
- Strong proficiency in {', '.join(skills[:5])}
- Experience with {', '.join(skills[5:8])}
- {self.rng.choice(soft_skills).title()} and {self.rng.choice(soft_skills)} skills
- {self.rng.choice(["Bachelor's", "Master's"])} degree in relevant field

Nice to Have:
- Experience with {', '.join(skills[8:11])}
- Track record of {self.rng.choice(['delivering results', 'driving innovation', 'leading teams'])}"""
        
        return jd
    
    def _build_optimized_resume(self, name, email, location, title, company,
                                 prev_company, all_jd_skills, existing_skills,
                                 missing_skills, soft_skills, exp_years,
                                 university, level, industry):
        """Build the target optimized resume with ATS best practices."""
        
        start_year = 2024 - exp_years
        mid_year = start_year + max(1, exp_years // 2)
        
        # Strong summary incorporating JD keywords
        summary_skills = ', '.join(all_jd_skills[:4])
        summary = (
            f"Results-driven {title} with {exp_years}+ years of experience in "
            f"{summary_skills}, and {self.rng.choice(soft_skills)}. "
            f"Proven track record of delivering {self.rng.choice(['measurable business impact', 'high-impact solutions', 'data-driven results'])} "
            f"in {industry.replace('_', ' ')} environments."
        )
        
        # Strong bullets with action verbs + metrics
        metrics_pool = [
            f"improving {self.rng.choice(['efficiency', 'performance', 'throughput'])} by {self.rng.randint(15, 45)}%",
            f"reducing {self.rng.choice(['costs', 'processing time', 'errors'])} by {self.rng.randint(20, 50)}%",
            f"generating ${self.rng.randint(1, 9)}.{self.rng.randint(0, 9)}M in {self.rng.choice(['revenue', 'cost savings', 'pipeline'])}",
            f"serving {self.rng.randint(10, 500)}K+ {self.rng.choice(['users', 'customers', 'transactions'])} {self.rng.choice(['daily', 'monthly'])}",
            f"leading a team of {self.rng.randint(3, 12)} {self.rng.choice(['engineers', 'analysts', 'specialists'])}",
            f"increasing {self.rng.choice(['customer retention', 'conversion rate', 'NPS score'])} by {self.rng.randint(10, 35)}%",
        ]
        
        skill_mentions = all_jd_skills.copy()
        self.rng.shuffle(skill_mentions)
        
        bullets_current = []
        for i in range(self.rng.randint(4, 6)):
            verb = self.rng.choice(ACTION_VERBS)
            skill = skill_mentions[i % len(skill_mentions)]
            metric = self.rng.choice(metrics_pool)
            bullet = f"{verb} {self.rng.choice(['end-to-end', 'enterprise-grade', 'production', 'scalable'])} {skill} {self.rng.choice(['solutions', 'systems', 'pipelines', 'initiatives'])}, {metric}"
            bullets_current.append(bullet)
        
        bullets_prev = []
        for i in range(self.rng.randint(3, 4)):
            verb = self.rng.choice(ACTION_VERBS)
            skill = skill_mentions[(i + 5) % len(skill_mentions)]
            metric = self.rng.choice(metrics_pool)
            bullet = f"{verb} {skill}-based {self.rng.choice(['projects', 'workflows', 'analyses', 'models'])}, {metric}"
            bullets_prev.append(bullet)
        
        # All JD skills in skills section
        all_skills_str = " | ".join(all_jd_skills)
        
        optimized = f"""{name}
{email} | {location} | linkedin.com/in/{name.lower().replace(' ', '')}

PROFESSIONAL SUMMARY
{summary}

EXPERIENCE

{title} | {company} | {mid_year} – Present
{''.join(chr(10) + '- ' + b for b in bullets_current)}

{self.rng.choice(['Associate ' + title, title.split()[0] + ' Analyst', 'Junior ' + title])} | {prev_company} | {start_year} – {mid_year}
{''.join(chr(10) + '- ' + b for b in bullets_prev)}

SKILLS
{all_skills_str}

EDUCATION
{self.rng.choice(["Master's", "MBA", "Bachelor's"])} in {self.rng.choice(['Computer Science', 'Business Analytics', 'Engineering', 'Data Science', 'Finance'])} | {university} | {start_year - 2} – {start_year}"""
        
        return optimized
    
    # ─────────────────────────────────────────────────────────
    # STRATEGY 2: LLM-AUGMENTED GENERATION
    # ─────────────────────────────────────────────────────────
    
    def _generate_llm_sample(self) -> Dict[str, str]:
        """Use Claude API to generate a high-quality training pair."""
        if not self.api_key:
            return self._generate_template_sample()
        
        try:
            import urllib.request
            
            industry = self.rng.choice(list(SKILLS_BY_INDUSTRY.keys()))
            info = SKILLS_BY_INDUSTRY[industry]
            title = self.rng.choice(info["titles"])
            years = self.rng.randint(2, 12)
            skills = self.rng.sample(info["hard"], min(len(info["hard"]), 10))
            
            prompt = f"""Generate a training data sample for an ATS resume optimizer model.

Create THREE things in valid JSON (and nothing else):
1. "weak_resume" — A realistic but suboptimal resume for a {title} with {years} years experience. It should have common problems: passive language, missing metrics, weak bullets, missing keywords.
2. "job_description" — A realistic job description for a {title} position requiring skills in {', '.join(skills[:6])}.
3. "optimized_resume" — The same resume rewritten to be ATS-optimized: strong action verbs, quantified achievements, keywords from the JD integrated, proper ATS section headers.

Output ONLY a JSON object with keys: weak_resume, job_description, optimized_resume
No markdown, no code blocks, no explanation."""

            payload = json.dumps({
                "model": os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
                "max_tokens": 3000,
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
            
            text = ''.join(b.get('text', '') for b in data.get('content', []))
            # Parse JSON (handle possible markdown fences)
            text = re.sub(r'```json\s*', '', text)
            text = re.sub(r'```\s*', '', text)
            parsed = json.loads(text.strip())
            
            source = self._format_source(parsed["weak_resume"], parsed["job_description"])
            target = parsed["optimized_resume"]
            
            return {"source": source, "target": target}
            
        except Exception as e:
            print(f"    ⚠ LLM generation failed: {e}. Falling back to template.")
            return self._generate_template_sample()
    
    # ─────────────────────────────────────────────────────────
    # STRATEGY 3: PERTURBATION-BASED AUGMENTATION
    # ─────────────────────────────────────────────────────────
    
    def _perturb_sample(self, sample: Dict[str, str]) -> Dict[str, str]:
        """
        Create a variation of an existing sample by applying random perturbations.
        
        Techniques:
        - Swap skills/tools
        - Change company/university names
        - Modify metrics/numbers
        - Rearrange bullet order
        - Synonym replacement on verbs
        """
        source = sample["source"]
        target = sample["target"]
        
        perturbations = [
            self._swap_company_names,
            self._modify_metrics,
            self._swap_skills,
            self._change_years,
        ]
        
        # Apply 1-2 random perturbations
        for fn in self.rng.sample(perturbations, self.rng.randint(1, 2)):
            source = fn(source)
            target = fn(target)
        
        return {"source": source, "target": target}
    
    def _swap_company_names(self, text: str) -> str:
        for company in COMPANIES:
            if company in text:
                replacement = self.rng.choice([c for c in COMPANIES if c != company])
                text = text.replace(company, replacement, 1)
                break
        return text
    
    def _modify_metrics(self, text: str) -> str:
        def replace_number(match):
            num = int(match.group(1))
            delta = max(1, int(num * 0.2))
            new_num = num + self.rng.randint(-delta, delta)
            return str(max(1, new_num)) + match.group(2)
        return re.sub(r'(\d+)(%|K|M|\+)', replace_number, text)
    
    def _swap_skills(self, text: str) -> str:
        all_skills = []
        for info in SKILLS_BY_INDUSTRY.values():
            all_skills.extend(info["hard"])
        for skill in self.rng.sample(all_skills, min(3, len(all_skills))):
            if skill in text:
                replacement = self.rng.choice([s for s in all_skills if s != skill])
                text = text.replace(skill, replacement, 1)
                break
        return text
    
    def _change_years(self, text: str) -> str:
        def replace_year(match):
            year = int(match.group())
            return str(year + self.rng.choice([-1, 0, 1]))
        return re.sub(r'20[12]\d', replace_year, text)
    
    # ─────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────
    
    def _format_source(self, resume: str, jd: str) -> str:
        """Format the model input as: instruction + resume + JD."""
        return (
            "Optimize this resume for ATS compatibility with the given job description. "
            "Use strong action verbs, quantify achievements, integrate relevant keywords, "
            "and structure with standard ATS section headers.\n\n"
            f"RESUME:\n{resume}\n\n"
            f"JOB DESCRIPTION:\n{jd}\n\n"
            "OPTIMIZED RESUME:"
        )
    
    def _random_name(self) -> str:
        first_names = ["Alex", "Jordan", "Sam", "Morgan", "Taylor", "Casey", "Riley",
                       "Priya", "Arjun", "Chen", "Yuki", "Maria", "Ahmed", "Sofia",
                       "Raj", "Aisha", "David", "Emma", "Liam", "Olivia", "Wei"]
        last_names = ["Patel", "Johnson", "Chen", "Kim", "Rodriguez", "Nakamura",
                      "Williams", "Singh", "Anderson", "Liu", "Thompson", "Gupta",
                      "Martinez", "Lee", "Wilson", "Kumar", "Garcia", "Taylor"]
        return f"{self.rng.choice(first_names)} {self.rng.choice(last_names)}"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CLI ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate synthetic training data for resume optimizer")
    parser.add_argument("--num-samples", type=int, default=500, help="Number of samples to generate")
    parser.add_argument("--output", type=str, default="./data/synthetic_training_data.jsonl")
    parser.add_argument("--use-llm", action="store_true", help="Use Claude API for higher quality samples")
    args = parser.parse_args()
    
    gen = SyntheticDataGenerator(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
    gen.generate_dataset(args.num_samples, args.output, use_llm=args.use_llm)
