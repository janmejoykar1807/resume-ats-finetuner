"""
Demo runner for the AI Resume Builder.
Tests all modules with sample resume and JD data.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from resume_builder import (
    ResumeParser, JDAnalyzer, SemanticMatcher, ATSScorer,
    ResumeGenerator, DOCXExporter, ResumeOptimizationPipeline
)

# ── Sample Resume ──
SAMPLE_RESUME = """
Joy Sharma
joy.sharma@email.com | +91 98765 43210 | Hyderabad, India
linkedin.com/in/joysharma | github.com/joysharma

PROFESSIONAL SUMMARY
Data Scientist with 3+ years of experience in analytics, machine learning, and business intelligence. Skilled in Python, PySpark, Power BI, and Microsoft Fabric. MBA candidate at IIM Ahmedabad with a passion for turning data into actionable business insights.

EXPERIENCE
Data Scientist | TechCorp Analytics | Jan 2022 – Present
- Built machine learning models for customer churn prediction, improving retention by 18%
- Developed PySpark ETL pipelines processing 5TB+ daily data on Microsoft Fabric
- Created 15+ Power BI dashboards for C-suite executives tracking KPIs across 4 business units
- Collaborated with product teams to implement A/B testing framework, increasing conversion by 12%
- Managed D365 data integration project, reducing data silos across 3 departments

Data Analyst | DataMinds Solutions | Jul 2020 – Dec 2021
- Performed exploratory data analysis on 2M+ customer records to identify revenue opportunities
- Automated weekly reporting using Python, saving 20 hours/month for the analytics team
- Designed SQL-based data models supporting real-time analytics dashboards
- Supported statistical analysis for marketing campaigns with $500K+ budget

EDUCATION
MBA (Business Analytics) | IIM Ahmedabad | 2024 – 2025
B.Tech (Computer Science) | XYZ University | 2016 – 2020

SKILLS
Python, PySpark, SQL, Power BI, Microsoft Fabric, D365, Machine Learning, 
Deep Learning, Azure, Data Engineering, Statistical Analysis, A/B Testing,
Tableau, Excel, Pandas, Scikit-learn, TensorFlow

CERTIFICATIONS
- Microsoft Certified: Fabric Analytics Engineer (DP-600)
- Microsoft Certified: Azure Data Engineer (DP-203)
- Power BI Data Analyst Associate (PL-300)

PROJECTS
- SHG Training Platform: Built an NLP-powered training recommendation system for rural self-help groups
- Finfluencer Impact Study: Analyzed 10K+ social media posts to study financial influencer impact on Gen Z investing behavior
"""

# ── Sample Job Description ──
SAMPLE_JD = """
Senior Data Scientist — AI & Machine Learning

About the Role:
We are looking for a Senior Data Scientist to join our growing AI team. You will build and deploy machine learning models that power our product recommendations, fraud detection, and customer analytics capabilities. This is a high-impact role working directly with engineering and product leadership.

Responsibilities:
- Design, develop, and deploy machine learning models for production systems
- Build scalable data pipelines using PySpark, Databricks, or similar frameworks
- Conduct deep-dive analysis to uncover business insights and opportunities
- Lead A/B testing and experimentation frameworks
- Collaborate with cross-functional teams including engineering, product, and marketing
- Mentor junior data scientists and analysts
- Present findings and recommendations to executive stakeholders
- Drive adoption of MLOps best practices including model monitoring and CI/CD

Requirements:
- 4+ years of experience in data science, machine learning, or related field
- Strong proficiency in Python, SQL, and statistical analysis
- Experience with cloud platforms (AWS, Azure, or GCP)
- Hands-on experience with ML frameworks (scikit-learn, TensorFlow, PyTorch)
- Experience with big data tools (PySpark, Spark, Hadoop)
- Strong communication and presentation skills
- Experience with data visualization tools (Power BI, Tableau, Looker)
- Bachelor's or Master's degree in Computer Science, Statistics, Mathematics, or related field

Nice to Have:
- Experience with NLP or computer vision
- Knowledge of MLOps tools (MLflow, Kubeflow, Sagemaker)
- Experience with Databricks or Microsoft Fabric
- MBA or business background is a plus
- Published research or patents in ML/AI
"""

def main():
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'demo_output')
    os.makedirs(output_dir, exist_ok=True)

    pipeline = ResumeOptimizationPipeline(api_key=None)  # Rule-based mode
    results = pipeline.run(SAMPLE_RESUME, SAMPLE_JD, output_dir=output_dir)

    # Print the optimized resume
    print("\n" + "="*60)
    print("  OPTIMIZED RESUME TEXT")
    print("="*60)
    print(results['optimized_text'][:2000])
    if len(results['optimized_text']) > 2000:
        print("\n  ... (truncated for display)")

    return results

if __name__ == '__main__':
    results = main()
