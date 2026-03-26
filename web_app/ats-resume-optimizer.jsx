import { useState, useRef, useCallback, useEffect } from "react";

const FONT_LINK = "https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=Space+Mono:wght@400;700&display=swap";

// ─── ATS Scoring Engine ───
function computeATSScore(resume, jd) {
  if (!resume || !jd) return null;
  const normalize = (t) => t.toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);
  const resumeWords = new Set(normalize(resume));
  const jdWords = normalize(jd);

  // Keyword extraction from JD
  const stopWords = new Set(["the","a","an","is","are","was","were","be","been","being","have","has","had","do","does","did","will","would","shall","should","may","might","must","can","could","and","but","or","nor","for","yet","so","in","on","at","to","from","by","with","about","against","between","through","during","before","after","above","below","of","up","down","out","off","over","under","again","further","then","once","here","there","when","where","why","how","all","each","every","both","few","more","most","other","some","such","no","not","only","own","same","than","too","very","just","because","as","until","while","that","which","who","whom","this","these","those","am","it","its","we","they","them","their","our","your","my","what","into","also"]);
  
  const jdKeywords = [...new Set(jdWords.filter(w => !stopWords.has(w) && w.length > 2))];
  const matched = jdKeywords.filter(k => resumeWords.has(k));
  const missing = jdKeywords.filter(k => !resumeWords.has(k));

  // Bigram matching
  const getBigrams = (words) => {
    const b = [];
    const arr = words instanceof Set ? [...words] : words;
    for (let i = 0; i < arr.length - 1; i++) b.push(arr[i] + " " + arr[i + 1]);
    return b;
  };
  const resumeBigrams = new Set(getBigrams([...normalize(resume)]));
  const jdBigrams = [...new Set(getBigrams(jdWords.filter(w => !stopWords.has(w))))];
  const matchedBigrams = jdBigrams.filter(b => resumeBigrams.has(b));

  // Section detection
  const sections = {
    contact: /email|phone|linkedin|github|address|portfolio/i,
    summary: /summary|objective|profile|about/i,
    experience: /experience|work\s*history|employment/i,
    education: /education|degree|university|college|school/i,
    skills: /skills|competenc|proficienc|technical/i,
    certifications: /certif|license|credential/i,
    projects: /project|portfolio/i,
  };
  const foundSections = {};
  for (const [key, regex] of Object.entries(sections)) {
    foundSections[key] = regex.test(resume);
  }

  // Format checks
  const formatChecks = {
    hasQuantifiedResults: /\d+\s*%|\$\s*\d|increased|decreased|improved|reduced|generated|saved|grew|boosted/i.test(resume),
    hasActionVerbs: /^(Led|Managed|Developed|Implemented|Designed|Created|Built|Launched|Drove|Achieved|Optimized|Spearheaded|Orchestrated|Delivered|Executed)/im.test(resume),
    appropriateLength: resume.length > 300 && resume.length < 8000,
    noGraphicsIndicators: !/\[image\]|\[logo\]|\[chart\]|\[graph\]/i.test(resume),
    consistentDateFormat: /\d{4}\s*[-–]\s*(present|\d{4})/i.test(resume) || /\w+\s+\d{4}\s*[-–]\s*(present|\w+\s+\d{4})/i.test(resume),
  };

  // Scoring
  const keywordScore = jdKeywords.length > 0 ? (matched.length / jdKeywords.length) * 100 : 0;
  const bigramScore = jdBigrams.length > 0 ? (matchedBigrams.length / jdBigrams.length) * 100 : 0;
  const sectionScore = (Object.values(foundSections).filter(Boolean).length / Object.keys(sections).length) * 100;
  const formatScore = (Object.values(formatChecks).filter(Boolean).length / Object.keys(formatChecks).length) * 100;

  const overall = Math.round(keywordScore * 0.40 + bigramScore * 0.15 + sectionScore * 0.25 + formatScore * 0.20);

  // Prioritize missing keywords by frequency in JD
  const jdFreq = {};
  jdWords.forEach(w => { if (!stopWords.has(w) && w.length > 2) jdFreq[w] = (jdFreq[w] || 0) + 1; });
  const prioritizedMissing = missing.sort((a, b) => (jdFreq[b] || 0) - (jdFreq[a] || 0)).slice(0, 20);

  return {
    overall,
    keywordScore: Math.round(keywordScore),
    bigramScore: Math.round(bigramScore),
    sectionScore: Math.round(sectionScore),
    formatScore: Math.round(formatScore),
    matched: matched.slice(0, 30),
    missing: prioritizedMissing,
    matchedBigrams: matchedBigrams.slice(0, 15),
    foundSections,
    formatChecks,
    totalJDKeywords: jdKeywords.length,
    totalMatched: matched.length,
  };
}

// ─── Score Ring ───
function ScoreRing({ score, size = 120, stroke = 8, label }) {
  const r = (size - stroke) / 2;
  const circ = 2 * Math.PI * r;
  const offset = circ - (score / 100) * circ;
  const color = score >= 80 ? "#22c55e" : score >= 60 ? "#f59e0b" : "#ef4444";
  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 6 }}>
      <svg width={size} height={size} style={{ transform: "rotate(-90deg)" }}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--border-subtle, #1a1a2e)" strokeWidth={stroke} />
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={color} strokeWidth={stroke}
          strokeDasharray={circ} strokeDashoffset={offset} strokeLinecap="round"
          style={{ transition: "stroke-dashoffset 1.2s cubic-bezier(0.4,0,0.2,1)" }} />
      </svg>
      <div style={{ position: "relative", marginTop: -size + 4, height: size, display: "flex", alignItems: "center", justifyContent: "center" }}>
        <span style={{ fontFamily: "'Space Mono', monospace", fontSize: size * 0.28, fontWeight: 700, color }}>{score}</span>
      </div>
      {label && <span style={{ fontSize: 11, fontWeight: 500, color: "var(--text-muted, #8888aa)", textTransform: "uppercase", letterSpacing: 1.2 }}>{label}</span>}
    </div>
  );
}

// ─── Tag Chip ───
function Chip({ children, variant = "matched" }) {
  const styles = {
    matched: { background: "rgba(34,197,94,0.12)", color: "#22c55e", border: "1px solid rgba(34,197,94,0.25)" },
    missing: { background: "rgba(239,68,68,0.10)", color: "#ef4444", border: "1px solid rgba(239,68,68,0.2)" },
    bigram: { background: "rgba(99,102,241,0.12)", color: "#818cf8", border: "1px solid rgba(99,102,241,0.25)" },
  };
  return (
    <span style={{
      ...styles[variant], display: "inline-block", padding: "3px 10px", borderRadius: 6,
      fontSize: 12, fontFamily: "'Space Mono', monospace", fontWeight: 500, margin: 2,
    }}>{children}</span>
  );
}

// ─── Animated Loader ───
function Loader({ message }) {
  const [dots, setDots] = useState("");
  useEffect(() => {
    const iv = setInterval(() => setDots(d => d.length >= 3 ? "" : d + "."), 400);
    return () => clearInterval(iv);
  }, []);
  return (
    <div style={{
      display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center",
      gap: 20, padding: 60,
    }}>
      <div style={{ position: "relative", width: 56, height: 56 }}>
        <div style={{
          width: 56, height: 56, border: "3px solid var(--border-subtle, #1a1a2e)",
          borderTop: "3px solid #818cf8", borderRadius: "50%",
          animation: "ats-spin 0.9s linear infinite",
        }} />
      </div>
      <p style={{ fontFamily: "'DM Sans', sans-serif", fontSize: 15, color: "var(--text-muted, #8888aa)" }}>
        {message}{dots}
      </p>
      <style>{`@keyframes ats-spin { to { transform: rotate(360deg) } }`}</style>
    </div>
  );
}

// ─── Section Check Item ───
function SectionCheck({ name, found }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "4px 0" }}>
      <span style={{ fontSize: 14 }}>{found ? "✓" : "✗"}</span>
      <span style={{
        fontSize: 13, fontFamily: "'DM Sans', sans-serif",
        color: found ? "var(--text-primary, #e0e0f0)" : "var(--text-muted, #8888aa)",
        textDecoration: found ? "none" : "line-through",
      }}>{name}</span>
    </div>
  );
}

// ─── Main App ───
export default function ATSResumeOptimizer() {
  const [step, setStep] = useState("input"); // input | analyzing | results
  const [resume, setResume] = useState("");
  const [jd, setJD] = useState("");
  const [optimizedResume, setOptimizedResume] = useState("");
  const [score, setScore] = useState(null);
  const [optimizedScore, setOptimizedScore] = useState(null);
  const [error, setError] = useState("");
  const [loaderMsg, setLoaderMsg] = useState("Parsing your resume");
  const [activeTab, setActiveTab] = useState("optimized"); // optimized | score | comparison
  const outputRef = useRef(null);

  const loaderMessages = [
    "Parsing your resume",
    "Extracting JD requirements",
    "Mapping keyword gaps",
    "Optimizing for ATS engines",
    "Polishing final output",
  ];

  const handleOptimize = useCallback(async () => {
    if (!resume.trim() || !jd.trim()) {
      setError("Please paste both your resume and the job description.");
      return;
    }
    setError("");
    setStep("analyzing");
    setLoaderMsg(loaderMessages[0]);

    // Cycle loader messages
    let msgIdx = 0;
    const msgInterval = setInterval(() => {
      msgIdx = (msgIdx + 1) % loaderMessages.length;
      setLoaderMsg(loaderMessages[msgIdx]);
    }, 3500);

    // Compute before-score
    const beforeScore = computeATSScore(resume, jd);
    setScore(beforeScore);

    try {
      const response = await fetch("https://api.anthropic.com/v1/messages", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "claude-sonnet-4-20250514",
          max_tokens: 4000,
          system: `You are an expert ATS (Applicant Tracking System) resume optimizer. Your job is to rewrite the user's resume to maximize ATS compatibility for the given job description.

CRITICAL RULES:
1. OUTPUT ONLY the optimized resume text. No preamble, no explanations, no markdown formatting.
2. Use a clean, ATS-friendly format with clear section headers in ALL CAPS (e.g., PROFESSIONAL SUMMARY, EXPERIENCE, EDUCATION, SKILLS, CERTIFICATIONS, PROJECTS).
3. Integrate keywords and phrases from the job description naturally into the resume content.
4. Use strong action verbs at the start of each bullet point.
5. Include quantified achievements wherever possible (numbers, percentages, dollar amounts).
6. Maintain truthfulness — only enhance and reframe existing content, never fabricate experience.
7. Use standard section headings that ATS systems recognize.
8. Avoid tables, columns, headers/footers, images, or special characters that ATS can't parse.
9. Use a consistent date format (e.g., "Jan 2023 – Present").
10. Place the most relevant experience and skills prominently.
11. Mirror the exact job title from the JD if the candidate's role is similar.
12. Include a tailored Professional Summary at the top that echoes JD language.
13. Create a comprehensive SKILLS section that matches JD requirements.
14. Ensure contact info section has: Name, Email, Phone, LinkedIn, Location (City, State).
15. Keep it to an appropriate length (1-2 pages worth of content).

OUTPUT FORMAT: Plain text resume with clear sections. No markdown. No triple backticks. No explanation.`,
          messages: [
            {
              role: "user",
              content: `Here is my current resume:\n\n${resume}\n\n---\n\nHere is the job description I'm targeting:\n\n${jd}\n\nPlease rewrite my resume to be ATS-optimized for this specific role. Output ONLY the optimized resume text.`,
            },
          ],
        }),
      });

      const data = await response.json();
      clearInterval(msgInterval);

      if (data.error) {
        setError(`API Error: ${data.error.message || "Something went wrong."}`);
        setStep("input");
        return;
      }

      const optimized = data.content?.map((b) => b.text || "").join("\n").trim();
      if (!optimized) {
        setError("No optimized resume was returned. Please try again.");
        setStep("input");
        return;
      }

      setOptimizedResume(optimized);
      const afterScore = computeATSScore(optimized, jd);
      setOptimizedScore(afterScore);
      setStep("results");
    } catch (err) {
      clearInterval(msgInterval);
      setError(`Network error: ${err.message}`);
      setStep("input");
    }
  }, [resume, jd]);

  const handleCopy = () => {
    navigator.clipboard.writeText(optimizedResume);
  };

  const handleReset = () => {
    setStep("input");
    setOptimizedResume("");
    setScore(null);
    setOptimizedScore(null);
    setError("");
    setActiveTab("optimized");
  };

  // ─── STYLES ───
  const containerStyle = {
    fontFamily: "'DM Sans', sans-serif",
    minHeight: "100vh",
    background: "var(--bg-deep, #0c0c1d)",
    color: "var(--text-primary, #e0e0f0)",
    padding: 0,
    margin: 0,
  };

  const cardStyle = {
    background: "var(--card-bg, rgba(20,20,40,0.7))",
    border: "1px solid var(--border-subtle, rgba(255,255,255,0.06))",
    borderRadius: 16,
    padding: 28,
    backdropFilter: "blur(20px)",
  };

  const textareaStyle = {
    width: "100%",
    minHeight: 220,
    background: "var(--input-bg, rgba(10,10,25,0.8))",
    border: "1px solid var(--border-subtle, rgba(255,255,255,0.08))",
    borderRadius: 12,
    color: "var(--text-primary, #e0e0f0)",
    fontFamily: "'DM Sans', sans-serif",
    fontSize: 13.5,
    lineHeight: 1.65,
    padding: "16px 18px",
    resize: "vertical",
    outline: "none",
    transition: "border-color 0.2s",
    boxSizing: "border-box",
  };

  const btnPrimary = {
    background: "linear-gradient(135deg, #6366f1, #8b5cf6)",
    color: "#fff",
    border: "none",
    borderRadius: 12,
    padding: "14px 40px",
    fontSize: 15,
    fontWeight: 600,
    fontFamily: "'DM Sans', sans-serif",
    cursor: "pointer",
    transition: "all 0.2s",
    boxShadow: "0 4px 24px rgba(99,102,241,0.3)",
  };

  const btnSecondary = {
    background: "transparent",
    color: "var(--text-muted, #8888aa)",
    border: "1px solid var(--border-subtle, rgba(255,255,255,0.1))",
    borderRadius: 10,
    padding: "10px 24px",
    fontSize: 13,
    fontWeight: 500,
    fontFamily: "'DM Sans', sans-serif",
    cursor: "pointer",
    transition: "all 0.2s",
  };

  const tabStyle = (active) => ({
    padding: "10px 22px",
    fontSize: 13,
    fontWeight: active ? 600 : 400,
    fontFamily: "'DM Sans', sans-serif",
    color: active ? "#818cf8" : "var(--text-muted, #8888aa)",
    background: active ? "rgba(99,102,241,0.1)" : "transparent",
    border: active ? "1px solid rgba(99,102,241,0.25)" : "1px solid transparent",
    borderRadius: 10,
    cursor: "pointer",
    transition: "all 0.2s",
  });

  return (
    <div style={containerStyle}>
      <link href={FONT_LINK} rel="stylesheet" />
      <style>{`
        ::selection { background: rgba(99,102,241,0.3); }
        textarea:focus { border-color: rgba(99,102,241,0.4) !important; }
        button:hover { opacity: 0.88; transform: translateY(-1px); }
        @keyframes fadeUp { from { opacity:0; transform:translateY(16px); } to { opacity:1; transform:translateY(0); } }
        .fade-up { animation: fadeUp 0.5s ease-out forwards; }
        .fade-up-d1 { animation-delay: 0.1s; opacity: 0; }
        .fade-up-d2 { animation-delay: 0.2s; opacity: 0; }
        .fade-up-d3 { animation-delay: 0.3s; opacity: 0; }
      `}</style>

      {/* ─── HEADER ─── */}
      <div style={{
        padding: "36px 32px 24px",
        borderBottom: "1px solid var(--border-subtle, rgba(255,255,255,0.05))",
        display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 12,
      }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <span style={{
              fontFamily: "'Space Mono', monospace", fontSize: 22, fontWeight: 700,
              background: "linear-gradient(135deg, #818cf8, #c084fc)",
              WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent",
            }}>ATS RESUME OPTIMIZER</span>
            <span style={{
              fontSize: 10, fontWeight: 600, padding: "3px 8px", borderRadius: 6,
              background: "rgba(99,102,241,0.15)", color: "#818cf8", letterSpacing: 1,
            }}>AI-POWERED</span>
          </div>
          <p style={{ fontSize: 13, color: "var(--text-muted, #8888aa)", margin: "6px 0 0", lineHeight: 1.5 }}>
            Paste your resume & job description — get an ATS-optimized resume with keyword matching and scoring.
          </p>
        </div>
        {step === "results" && (
          <button style={btnSecondary} onClick={handleReset}>← New Optimization</button>
        )}
      </div>

      <div style={{ maxWidth: 1100, margin: "0 auto", padding: "28px 24px 60px" }}>

        {/* ─── INPUT STEP ─── */}
        {step === "input" && (
          <div className="fade-up">
            {error && (
              <div style={{
                background: "rgba(239,68,68,0.08)", border: "1px solid rgba(239,68,68,0.2)",
                borderRadius: 12, padding: "12px 18px", marginBottom: 20, fontSize: 13, color: "#ef4444",
              }}>{error}</div>
            )}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 24 }}>
              <div style={cardStyle}>
                <label style={{
                  display: "block", fontSize: 12, fontWeight: 600, color: "var(--text-muted, #8888aa)",
                  textTransform: "uppercase", letterSpacing: 1.2, marginBottom: 12,
                }}>
                  📄 Your Current Resume
                </label>
                <textarea
                  style={textareaStyle}
                  placeholder="Paste your full resume text here..."
                  value={resume}
                  onChange={(e) => setResume(e.target.value)}
                />
                <p style={{ fontSize: 11, color: "var(--text-muted, #666)", marginTop: 8 }}>
                  {resume.length > 0 ? `${resume.split(/\s+/).filter(Boolean).length} words` : "Tip: Copy-paste from your Word/PDF resume"}
                </p>
              </div>
              <div style={cardStyle}>
                <label style={{
                  display: "block", fontSize: 12, fontWeight: 600, color: "var(--text-muted, #8888aa)",
                  textTransform: "uppercase", letterSpacing: 1.2, marginBottom: 12,
                }}>
                  🎯 Target Job Description
                </label>
                <textarea
                  style={textareaStyle}
                  placeholder="Paste the full job description here..."
                  value={jd}
                  onChange={(e) => setJD(e.target.value)}
                />
                <p style={{ fontSize: 11, color: "var(--text-muted, #666)", marginTop: 8 }}>
                  {jd.length > 0 ? `${jd.split(/\s+/).filter(Boolean).length} words` : "Tip: Include requirements, qualifications, responsibilities"}
                </p>
              </div>
            </div>
            <div style={{ textAlign: "center", marginTop: 32 }}>
              <button style={btnPrimary} onClick={handleOptimize}>
                Optimize My Resume →
              </button>
            </div>
          </div>
        )}

        {/* ─── ANALYZING STEP ─── */}
        {step === "analyzing" && (
          <div style={{ ...cardStyle, marginTop: 20 }}>
            <Loader message={loaderMsg} />
          </div>
        )}

        {/* ─── RESULTS STEP ─── */}
        {step === "results" && (
          <div className="fade-up">
            {/* Score Summary Bar */}
            <div style={{
              ...cardStyle, marginBottom: 24, display: "flex", alignItems: "center",
              justifyContent: "space-around", flexWrap: "wrap", gap: 20,
              background: "linear-gradient(135deg, rgba(20,20,40,0.9), rgba(30,20,50,0.8))",
            }}>
              <div style={{ textAlign: "center" }}>
                <p style={{ fontSize: 11, color: "var(--text-muted, #8888aa)", textTransform: "uppercase", letterSpacing: 1.2, marginBottom: 8 }}>Before</p>
                <ScoreRing score={score?.overall || 0} size={100} label="" />
              </div>
              <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 4 }}>
                <span style={{
                  fontFamily: "'Space Mono', monospace", fontSize: 28, fontWeight: 700,
                  color: (optimizedScore?.overall || 0) > (score?.overall || 0) ? "#22c55e" : "#f59e0b",
                }}>
                  +{(optimizedScore?.overall || 0) - (score?.overall || 0)}
                </span>
                <span style={{ fontSize: 11, color: "var(--text-muted, #8888aa)" }}>POINTS GAINED</span>
              </div>
              <div style={{ textAlign: "center" }}>
                <p style={{ fontSize: 11, color: "var(--text-muted, #8888aa)", textTransform: "uppercase", letterSpacing: 1.2, marginBottom: 8 }}>After</p>
                <ScoreRing score={optimizedScore?.overall || 0} size={100} label="" />
              </div>
            </div>

            {/* Tabs */}
            <div style={{ display: "flex", gap: 8, marginBottom: 20 }}>
              {[
                { id: "optimized", label: "Optimized Resume" },
                { id: "score", label: "ATS Score Breakdown" },
                { id: "comparison", label: "Keyword Analysis" },
              ].map(t => (
                <button key={t.id} style={tabStyle(activeTab === t.id)} onClick={() => setActiveTab(t.id)}>
                  {t.label}
                </button>
              ))}
            </div>

            {/* ─── TAB: Optimized Resume ─── */}
            {activeTab === "optimized" && (
              <div className="fade-up" style={cardStyle}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 }}>
                  <h3 style={{ fontSize: 16, fontWeight: 600, margin: 0 }}>Your ATS-Optimized Resume</h3>
                  <button style={btnSecondary} onClick={handleCopy}>Copy to Clipboard</button>
                </div>
                <pre ref={outputRef} style={{
                  whiteSpace: "pre-wrap", wordWrap: "break-word",
                  fontFamily: "'DM Sans', sans-serif", fontSize: 13.5, lineHeight: 1.7,
                  background: "var(--input-bg, rgba(10,10,25,0.6))", borderRadius: 12,
                  padding: "24px 22px", border: "1px solid var(--border-subtle, rgba(255,255,255,0.06))",
                  color: "var(--text-primary, #e0e0f0)", maxHeight: 600, overflow: "auto",
                }}>{optimizedResume}</pre>
                <p style={{ fontSize: 11, color: "var(--text-muted, #666)", marginTop: 12, textAlign: "center" }}>
                  Copy this text into a clean, single-column Word document or Google Doc. Use a standard font (Calibri, Arial, or Garamond) at 10-11pt.
                </p>
              </div>
            )}

            {/* ─── TAB: Score Breakdown ─── */}
            {activeTab === "score" && optimizedScore && (
              <div className="fade-up" style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
                {/* Sub-Scores */}
                <div style={cardStyle}>
                  <h4 style={{ fontSize: 14, fontWeight: 600, marginBottom: 20, color: "var(--text-muted, #8888aa)", textTransform: "uppercase", letterSpacing: 1 }}>Score Components</h4>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
                    <ScoreRing score={optimizedScore.keywordScore} size={90} stroke={6} label="Keywords" />
                    <ScoreRing score={optimizedScore.bigramScore} size={90} stroke={6} label="Phrases" />
                    <ScoreRing score={optimizedScore.sectionScore} size={90} stroke={6} label="Sections" />
                    <ScoreRing score={optimizedScore.formatScore} size={90} stroke={6} label="Format" />
                  </div>
                  <div style={{
                    marginTop: 20, padding: "14px 16px", borderRadius: 10,
                    background: "rgba(99,102,241,0.06)", border: "1px solid rgba(99,102,241,0.12)", fontSize: 12, lineHeight: 1.6,
                  }}>
                    <strong style={{ color: "#818cf8" }}>Scoring Weights:</strong><br />
                    Keywords 40% · Phrase Match 15% · Sections 25% · Format 20%
                  </div>
                </div>

                {/* Section Checklist */}
                <div style={cardStyle}>
                  <h4 style={{ fontSize: 14, fontWeight: 600, marginBottom: 16, color: "var(--text-muted, #8888aa)", textTransform: "uppercase", letterSpacing: 1 }}>ATS Section Detection</h4>
                  <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                    <SectionCheck name="Contact Information" found={optimizedScore.foundSections.contact} />
                    <SectionCheck name="Professional Summary" found={optimizedScore.foundSections.summary} />
                    <SectionCheck name="Work Experience" found={optimizedScore.foundSections.experience} />
                    <SectionCheck name="Education" found={optimizedScore.foundSections.education} />
                    <SectionCheck name="Skills" found={optimizedScore.foundSections.skills} />
                    <SectionCheck name="Certifications" found={optimizedScore.foundSections.certifications} />
                    <SectionCheck name="Projects" found={optimizedScore.foundSections.projects} />
                  </div>
                  <div style={{ marginTop: 20, borderTop: "1px solid var(--border-subtle, rgba(255,255,255,0.06))", paddingTop: 16 }}>
                    <h4 style={{ fontSize: 14, fontWeight: 600, marginBottom: 12, color: "var(--text-muted, #8888aa)", textTransform: "uppercase", letterSpacing: 1 }}>Format Checks</h4>
                    <SectionCheck name="Quantified Achievements" found={optimizedScore.formatChecks.hasQuantifiedResults} />
                    <SectionCheck name="Action Verbs Used" found={optimizedScore.formatChecks.hasActionVerbs} />
                    <SectionCheck name="Appropriate Length" found={optimizedScore.formatChecks.appropriateLength} />
                    <SectionCheck name="No Graphics/Images" found={optimizedScore.formatChecks.noGraphicsIndicators} />
                    <SectionCheck name="Consistent Date Format" found={optimizedScore.formatChecks.consistentDateFormat} />
                  </div>
                </div>
              </div>
            )}

            {/* ─── TAB: Keyword Analysis ─── */}
            {activeTab === "comparison" && optimizedScore && (
              <div className="fade-up" style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20 }}>
                <div style={cardStyle}>
                  <h4 style={{ fontSize: 14, fontWeight: 600, marginBottom: 6, color: "#22c55e" }}>
                    Matched Keywords ({optimizedScore.totalMatched}/{optimizedScore.totalJDKeywords})
                  </h4>
                  <p style={{ fontSize: 11, color: "var(--text-muted, #666)", marginBottom: 14 }}>
                    JD keywords found in your optimized resume
                  </p>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                    {optimizedScore.matched.map((k, i) => <Chip key={i} variant="matched">{k}</Chip>)}
                  </div>
                  {optimizedScore.matchedBigrams.length > 0 && (
                    <>
                      <h4 style={{ fontSize: 14, fontWeight: 600, marginTop: 24, marginBottom: 6, color: "#818cf8" }}>
                        Matched Phrases ({optimizedScore.matchedBigrams.length})
                      </h4>
                      <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                        {optimizedScore.matchedBigrams.map((k, i) => <Chip key={i} variant="bigram">{k}</Chip>)}
                      </div>
                    </>
                  )}
                </div>
                <div style={cardStyle}>
                  <h4 style={{ fontSize: 14, fontWeight: 600, marginBottom: 6, color: "#ef4444" }}>
                    Missing Keywords ({optimizedScore.missing.length})
                  </h4>
                  <p style={{ fontSize: 11, color: "var(--text-muted, #666)", marginBottom: 14 }}>
                    High-priority JD keywords not yet in resume (sorted by frequency)
                  </p>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                    {optimizedScore.missing.map((k, i) => <Chip key={i} variant="missing">{k}</Chip>)}
                  </div>
                  {optimizedScore.missing.length > 0 && (
                    <div style={{
                      marginTop: 20, padding: "14px 16px", borderRadius: 10,
                      background: "rgba(239,68,68,0.05)", border: "1px solid rgba(239,68,68,0.12)",
                      fontSize: 12, lineHeight: 1.6, color: "var(--text-muted, #8888aa)",
                    }}>
                      <strong style={{ color: "#ef4444" }}>Tip:</strong> Try naturally incorporating these terms into your experience bullets or skills section — but only if they're truthful to your background.
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
