"use client";
import { useState, useEffect, useRef } from "react";
import { api } from "../lib/api";

// ── Types ──────────────────────────────────────────────────
type Step = "upload" | "configure" | "progress" | "results";

interface JobStatus {
  status: string;
  current_agent: string | null;
  progress_pct: number;
  awaiting_human_input: boolean;
  human_checkpoint: string | null;
  error: string | null;
}

interface Results {
  status: string;
  summary: Record<string, unknown>;
  feature_importance: Array<Record<string, unknown>>;
  decision_log: Array<Record<string, unknown>>;
  output_paths: Record<string, string>;
  download_urls: Record<string, string>;
}

// ── Agent display names ────────────────────────────────────
const AGENT_LABELS: Record<string, string> = {
  schema_agent: "Analyzing schema",
  join_agent: "Joining tables",
  cleaning_agent: "Cleaning data",
  feature_engineering_agent: "Engineering features",
  feature_selection_agent: "Selecting features",
  preprocessing_agent: "Preprocessing",
  output_agent: "Generating outputs",
  quality_auditor_agent: "Quality audit",
};

// ── Styles ─────────────────────────────────────────────────
const S = {
  container: { maxWidth: 860, margin: "0 auto" },
  title: { fontSize: 28, fontWeight: 700, color: "var(--brand)", marginBottom: 6 },
  subtitle: { color: "#666", marginBottom: 2 },
  label: { fontSize: 13, fontWeight: 500, color: "#444", marginBottom: 6, display: "block" },
  input: {
    width: "100%", padding: "10px 14px",
    border: "1.5px solid #e0e0e0", borderRadius: 8,
    fontSize: 14, outline: "none", color: "#1a1a2e",
    background: "white",
  },
  select: {
    width: "100%", padding: "10px 14px",
    border: "1.5px solid #e0e0e0", borderRadius: 8,
    fontSize: 14, outline: "none", color: "#1a1a2e",
    background: "white", cursor: "pointer",
  },
  btn: {
    background: "var(--brand)", color: "white",
    border: "none", borderRadius: 8,
    padding: "12px 28px", fontSize: 15,
    fontWeight: 600, cursor: "pointer",
    width: "100%", marginTop: 8,
  },
  btnOutline: {
    background: "white", color: "var(--brand)",
    border: "2px solid var(--brand)", borderRadius: 8,
    padding: "10px 24px", fontSize: 14,
    fontWeight: 600, cursor: "pointer",
  },
  badge: {
    display: "inline-block", padding: "3px 10px",
    borderRadius: 20, fontSize: 12, fontWeight: 500,
    background: "var(--brand-bg)", color: "var(--brand)",
  },
  row: { display: "flex", gap: 12, alignItems: "center" },
  grid2: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 },
  divider: { height: 1, background: "#f0f0f0", margin: "20px 0" },
};


export default function Home() {
  const [step, setStep] = useState<Step>("upload");
  const [jobId, setJobId] = useState<string | null>(null);
  const [status, setStatus] = useState<JobStatus | null>(null);
  const [results, setResults] = useState<Results | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  // Upload state
  const [file, setFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Configure state
  const [targetMode, setTargetMode] = useState("auto_detect");
  const [targetColumn, setTargetColumn] = useState("");
  const [problemType, setProblemType] = useState("");
  const [humanInLoop, setHumanInLoop] = useState(false);
  const [outputFormats, setOutputFormats] = useState({
    csv: true,
    python_script: true,
    sklearn_pipeline: true,
  });

  // Poll status
  useEffect(() => {
    if (step !== "progress" || !jobId) return;

    const poll = async () => {
      try {
        const s = await api.getStatus(jobId);
        setStatus(s);

        if (s.status === "complete") {
          const r = await api.getResults(jobId);
          setResults(r);
          setStep("results");
        } else if (s.status === "failed") {
          setError(s.error || "Pipeline failed");
        }
      } catch (e) {
        console.error(e);
      }
    };

    poll();
    const interval = setInterval(poll, 3000);
    return () => clearInterval(interval);
  }, [step, jobId]);

  // ── Upload handlers ──────────────────────────────────────

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files[0];
    if (f) setFile(f);
  };

  const handleUpload = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.uploadFile(file);
      setJobId(res.job_id);
      setStep("configure");
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Upload failed");
    } finally {
      setLoading(false);
    }
  };

  // ── Configure handler ────────────────────────────────────

  const handleConfigure = async () => {
    if (!jobId) return;
    setLoading(true);
    setError(null);
    try {
      const formats = Object.entries(outputFormats)
        .filter(([, v]) => v)
        .map(([k]) => k)
        .join(",");

      await api.configurePipeline({
        job_id: jobId,
        target_mode: targetMode,
        target_column: targetMode === "user_specified" ? targetColumn : undefined,
        problem_type: problemType || undefined,
        output_formats: formats,
        human_in_loop: humanInLoop,
      });
      setStep("progress");
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Configure failed");
    } finally {
      setLoading(false);
    }
  };

  // ── Download handler ─────────────────────────────────────

  const handleDownload = (url: string, fileName: string) => {
    const a = document.createElement("a");
    a.href = `http://localhost:8000${url}`;
    a.download = fileName;
    a.click();
  };

  const handleViewEDA = () => {
    if (!jobId) return;
    window.open(
      `http://localhost:8000/api/v1/download/${jobId}/eda_report.html`,
      "_blank"
    );
  };

  // ── STEP: Upload ─────────────────────────────────────────

  if (step === "upload") {
    return (
      <div style={S.container}>
        <div style={{ marginBottom: 32 }}>
          <div style={S.title}>DataForge AI</div>
          <div style={S.subtitle}>
            Upload any dataset — 8 AI agents clean, engineer, and select features automatically
          </div>
        </div>

        <div className="card">
          <div
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            style={{
              border: `2px dashed ${dragging || file ? "var(--brand)" : "#ddd"}`,
              borderRadius: 12,
              padding: "3rem 2rem",
              textAlign: "center",
              cursor: "pointer",
              background: dragging ? "var(--brand-bg)" : file ? "#f8f7ff" : "#fafafa",
              transition: "all 0.2s",
            }}
          >
            <div style={{ fontSize: 48, marginBottom: 12 }}>
              {file ? "📄" : "📂"}
            </div>
            {file ? (
              <>
                <div style={{ fontWeight: 600, fontSize: 16, color: "var(--brand)" }}>
                  {file.name}
                </div>
                <div style={{ color: "#888", fontSize: 13, marginTop: 4 }}>
                  {(file.size / 1024).toFixed(1)} KB — click to change
                </div>
              </>
            ) : (
              <>
                <div style={{ fontWeight: 600, fontSize: 16, marginBottom: 6 }}>
                  Drop your file here or click to browse
                </div>
                <div style={{ color: "#888", fontSize: 13 }}>
                  Supports CSV, Excel, JSON, SQL, Parquet, TSV, TXT
                </div>
              </>
            )}
            <input
              ref={fileInputRef}
              type="file"
              style={{ display: "none" }}
              accept=".csv,.xlsx,.xls,.json,.parquet,.tsv,.txt,.sql"
              onChange={(e) => e.target.files?.[0] && setFile(e.target.files[0])}
            />
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 16 }}>
            {[".csv", ".xlsx", ".json", ".parquet", ".sql", ".tsv", ".txt"].map(f => (
              <span key={f} style={S.badge}>{f}</span>
            ))}
          </div>

          {error && (
            <div style={{
              marginTop: 16, padding: "10px 14px",
              background: "#fff2f2", border: "1px solid #ffcccc",
              borderRadius: 8, color: "#c0392b", fontSize: 13,
            }}>
              {error}
            </div>
          )}

          <button
            onClick={handleUpload}
            disabled={!file || loading}
            style={{
              ...S.btn,
              opacity: !file || loading ? 0.5 : 1,
              cursor: !file || loading ? "not-allowed" : "pointer",
            }}
          >
            {loading ? "Uploading..." : "Upload File →"}
          </button>
        </div>

        {/* How it works */}
        <div style={{ marginTop: 32 }}>
          <div style={{ fontWeight: 600, fontSize: 16, marginBottom: 16, color: "#444" }}>
            How it works
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 12 }}>
            {[
              { icon: "🔍", title: "Schema Analysis", desc: "Detects target, types, domain" },
              { icon: "🧹", title: "Data Cleaning", desc: "Handles missing values, outliers" },
              { icon: "⚙️", title: "Feature Engineering", desc: "Creates meaningful features" },
              { icon: "🎯", title: "Feature Selection", desc: "Picks best features by consensus" },
              { icon: "📊", title: "Preprocessing", desc: "Encodes, scales, splits data" },
              { icon: "✅", title: "Quality Audit", desc: "Validates final dataset" },
            ].map(item => (
              <div key={item.title} className="card" style={{ padding: "1rem" }}>
                <div style={{ fontSize: 24, marginBottom: 6 }}>{item.icon}</div>
                <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 4 }}>{item.title}</div>
                <div style={{ fontSize: 12, color: "#888" }}>{item.desc}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  // ── STEP: Configure ──────────────────────────────────────

  if (step === "configure") {
    return (
      <div style={S.container}>
        <div style={{ marginBottom: 24 }}>
          <div style={S.title}>Configure Pipeline</div>
          <div style={S.subtitle}>
            Set your preferences — or just click Start and let AI decide everything
          </div>
        </div>

        <div className="card">
          {/* File info */}
          <div style={{
            display: "flex", alignItems: "center", gap: 12,
            padding: "12px 16px", background: "#f8f7ff",
            borderRadius: 8, marginBottom: 24,
          }}>
            <span style={{ fontSize: 24 }}>📄</span>
            <div>
              <div style={{ fontWeight: 600, fontSize: 14 }}>{file?.name}</div>
              <div style={{ fontSize: 12, color: "#888" }}>
                {(file?.size ? file.size / 1024 : 0).toFixed(1)} KB
              </div>
            </div>
            <span style={{ marginLeft: "auto", ...S.badge }}>Ready</span>
          </div>

          {/* Target detection */}
          <div style={{ marginBottom: 20 }}>
            <label style={S.label}>Target Column Detection</label>
            <div style={{ display: "flex", gap: 8 }}>
              {["auto_detect", "user_specified"].map(mode => (
                <button
                  key={mode}
                  onClick={() => setTargetMode(mode)}
                  style={{
                    flex: 1, padding: "10px",
                    border: `2px solid ${targetMode === mode ? "var(--brand)" : "#e0e0e0"}`,
                    borderRadius: 8, cursor: "pointer",
                    background: targetMode === mode ? "var(--brand-bg)" : "white",
                    color: targetMode === mode ? "var(--brand)" : "#666",
                    fontWeight: targetMode === mode ? 600 : 400,
                    fontSize: 13,
                  }}
                >
                  {mode === "auto_detect" ? "🤖 Auto Detect" : "✏️ I'll Specify"}
                </button>
              ))}
            </div>
          </div>

          {targetMode === "user_specified" && (
            <div style={{ marginBottom: 20 }}>
              <label style={S.label}>Target Column Name</label>
              <input
                style={S.input}
                placeholder="e.g. price, churn, species"
                value={targetColumn}
                onChange={e => setTargetColumn(e.target.value)}
              />
            </div>
          )}

          {/* Problem type */}
          <div style={{ marginBottom: 20 }}>
            <label style={S.label}>Problem Type (optional — AI will detect if left blank)</label>
            <select
              style={S.select}
              value={problemType}
              onChange={e => setProblemType(e.target.value)}
            >
              <option value="">Auto Detect</option>
              <option value="classification">Classification</option>
              <option value="regression">Regression</option>
              <option value="clustering">Clustering</option>
              <option value="anomaly_detection">Anomaly Detection</option>
            </select>
          </div>

          <div style={S.divider} />

          {/* Output formats */}
          <div style={{ marginBottom: 20 }}>
            <label style={S.label}>Output Formats</label>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {[
                { key: "csv", label: "Cleaned CSV files", desc: "Train / Val / Test splits", icon: "📊" },
                { key: "python_script", label: "Python preprocessing script", desc: "Complete runnable .py file", icon: "🐍" },
                { key: "sklearn_pipeline", label: "Serialized sklearn Pipeline", desc: "pipeline.pkl — load with joblib", icon: "⚙️" },
              ].map(({ key, label, desc, icon }) => (
                <label
                  key={key}
                  style={{
                    display: "flex", alignItems: "center", gap: 12,
                    padding: "12px 16px",
                    border: `1.5px solid ${outputFormats[key as keyof typeof outputFormats] ? "var(--brand)" : "#e0e0e0"}`,
                    borderRadius: 8, cursor: "pointer",
                    background: outputFormats[key as keyof typeof outputFormats] ? "var(--brand-bg)" : "white",
                  }}
                >
                  <input
                    type="checkbox"
                    checked={outputFormats[key as keyof typeof outputFormats]}
                    onChange={e => setOutputFormats(prev => ({ ...prev, [key]: e.target.checked }))}
                    style={{ width: 16, height: 16, accentColor: "var(--brand)" }}
                  />
                  <span style={{ fontSize: 20 }}>{icon}</span>
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 13 }}>{label}</div>
                    <div style={{ fontSize: 12, color: "#888" }}>{desc}</div>
                  </div>
                </label>
              ))}
            </div>
          </div>

          <div style={S.divider} />

          {/* Human in loop */}
          <div style={{ marginBottom: 24 }}>
            <label style={{
              display: "flex", alignItems: "center",
              justifyContent: "space-between", cursor: "pointer",
            }}>
              <div>
                <div style={{ fontWeight: 600, fontSize: 14 }}>Human-in-loop Review</div>
                <div style={{ fontSize: 12, color: "#888", marginTop: 2 }}>
                  Pause at key steps for you to confirm decisions
                </div>
              </div>
              <div
                onClick={() => setHumanInLoop(!humanInLoop)}
                style={{
                  width: 48, height: 26,
                  background: humanInLoop ? "var(--brand)" : "#ddd",
                  borderRadius: 13, position: "relative",
                  cursor: "pointer", transition: "background 0.2s",
                }}
              >
                <div style={{
                  width: 20, height: 20,
                  background: "white", borderRadius: "50%",
                  position: "absolute", top: 3,
                  left: humanInLoop ? 25 : 3,
                  transition: "left 0.2s",
                  boxShadow: "0 1px 4px rgba(0,0,0,0.2)",
                }} />
              </div>
            </label>
          </div>

          {error && (
            <div style={{
              marginBottom: 16, padding: "10px 14px",
              background: "#fff2f2", border: "1px solid #ffcccc",
              borderRadius: 8, color: "#c0392b", fontSize: 13,
            }}>
              {error}
            </div>
          )}

          <div style={{ display: "flex", gap: 10 }}>
            <button
              onClick={() => setStep("upload")}
              style={{ ...S.btnOutline, flex: "0 0 auto" }}
            >
              ← Back
            </button>
            <button
              onClick={handleConfigure}
              disabled={loading}
              style={{ ...S.btn, marginTop: 0, opacity: loading ? 0.6 : 1 }}
            >
              {loading ? "Starting..." : "🚀 Start Pipeline"}
            </button>
          </div>
        </div>
      </div>
    );
  }

  // ── STEP: Progress ───────────────────────────────────────

  if (step === "progress") {
    const agents = [
      "schema_agent",
      "cleaning_agent",
      "feature_engineering_agent",
      "feature_selection_agent",
      "preprocessing_agent",
      "output_agent",
      "quality_auditor_agent",
    ];

    const currentAgent = status?.current_agent;
    const currentIdx = currentAgent ? agents.indexOf(currentAgent) : -1;
    const progress = status?.progress_pct || 0;

    return (
      <div style={S.container}>
        <div style={{ marginBottom: 24 }}>
          <div style={S.title}>Pipeline Running</div>
          <div style={S.subtitle}>
            AI agents are preparing your dataset — this takes 2-5 minutes
          </div>
        </div>

        <div className="card">
          {/* Progress bar */}
          <div style={{ marginBottom: 24 }}>
            <div style={{
              display: "flex", justifyContent: "space-between",
              marginBottom: 8, fontSize: 13,
            }}>
              <span style={{ fontWeight: 600, color: "var(--brand)" }}>
                {currentAgent ? AGENT_LABELS[currentAgent] || currentAgent : "Starting..."}
              </span>
              <span style={{ color: "#888" }}>{progress}%</span>
            </div>
            <div style={{ height: 8, background: "#f0f0f0", borderRadius: 4, overflow: "hidden" }}>
              <div style={{
                height: "100%",
                width: `${progress}%`,
                background: "linear-gradient(90deg, var(--brand), var(--brand-light))",
                borderRadius: 4,
                transition: "width 0.5s ease",
              }} />
            </div>
          </div>

          {/* Agent steps */}
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {agents.map((agent, idx) => {
              const done = currentIdx > idx || status?.status === "complete";
              const active = currentIdx === idx;
              return (
                <div
                  key={agent}
                  style={{
                    display: "flex", alignItems: "center", gap: 12,
                    padding: "10px 14px", borderRadius: 8,
                    background: active ? "var(--brand-bg)" : done ? "#f0fff4" : "#fafafa",
                    border: `1px solid ${active ? "var(--brand)" : done ? "#b7ebc8" : "#eee"}`,
                    transition: "all 0.3s",
                  }}
                >
                  <span style={{ fontSize: 18, flexShrink: 0 }}>
                    {done ? "✅" : active ? "⏳" : "⬜"}
                  </span>
                  <span style={{
                    fontSize: 13,
                    fontWeight: active ? 600 : done ? 500 : 400,
                    color: active ? "var(--brand)" : done ? "#27ae60" : "#999",
                  }}>
                    {AGENT_LABELS[agent]}
                  </span>
                  {active && (
                    <span style={{
                      marginLeft: "auto", fontSize: 11,
                      color: "var(--brand)", fontWeight: 600,
                    }}>
                      Running...
                    </span>
                  )}
                </div>
              );
            })}
          </div>

          {status?.error && (
            <div style={{
              marginTop: 16, padding: "12px 16px",
              background: "#fff2f2", border: "1px solid #ffcccc",
              borderRadius: 8, color: "#c0392b", fontSize: 13,
            }}>
              ❌ Error: {status.error}
            </div>
          )}

          <div style={{
            marginTop: 20, padding: "10px 16px",
            background: "#f8f7ff", borderRadius: 8,
            fontSize: 12, color: "#888", textAlign: "center",
          }}>
            Job ID: <code style={{ color: "var(--brand)" }}>{jobId}</code>
            {" · "}Polling every 3 seconds
          </div>
        </div>
      </div>
    );
  }

  // ── STEP: Results ────────────────────────────────────────

  if (step === "results" && results) {
    const summary = results.summary as Record<string, unknown>;
    const decisionLog = results.decision_log as Array<Record<string, string>>;
    const downloadUrls = results.download_urls;
    const outputPaths = results.output_paths;

    const downloadFiles = [
      { key: "csv_train", label: "Train CSV", icon: "📊", ext: "train_cleaned.csv" },
      { key: "csv_val", label: "Validation CSV", icon: "📊", ext: "val_cleaned.csv" },
      { key: "csv_test", label: "Test CSV", icon: "📊", ext: "test_cleaned.csv" },
      { key: "python_script", label: "Python Script", icon: "🐍", ext: "preprocessing_pipeline.py" },
      { key: "sklearn_pipeline", label: "sklearn Pipeline", icon: "⚙️", ext: "pipeline.pkl" },
    ];

    return (
      <div style={S.container}>
        <div style={{ marginBottom: 24, display: "flex", alignItems: "center", gap: 12 }}>
          <div>
            <div style={S.title}>✅ Pipeline Complete</div>
            <div style={S.subtitle}>Your dataset is ML-ready</div>
          </div>
          <button
            onClick={() => {
              setStep("upload");
              setFile(null);
              setJobId(null);
              setStatus(null);
              setResults(null);
              setError(null);
            }}
            style={{ ...S.btnOutline, marginLeft: "auto" }}
          >
            Start New →
          </button>
        </div>

        {/* Summary cards */}
        <div style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
          gap: 12, marginBottom: 20,
        }}>
          {[
            { label: "Target Column", value: String(summary.target_column || "—"), icon: "🎯" },
            { label: "Problem Type", value: String(summary.problem_type || "—"), icon: "🧠" },
            { label: "Quality Score", value: `${summary.quality_score}/100`, icon: "⭐" },
            { label: "Final Shape", value: Array.isArray(summary.final_shape) ? summary.final_shape.join(" × ") : "—", icon: "📐" },
            { label: "Scaler Used", value: String(summary.scaler_used || "—"), icon: "⚖️" },
            { label: "Audit", value: summary.audit_passed ? "PASSED" : "FAILED", icon: summary.audit_passed ? "✅" : "❌" },
          ].map(card => (
            <div key={card.label} className="card" style={{ padding: "1rem" }}>
              <div style={{ fontSize: 22, marginBottom: 4 }}>{card.icon}</div>
              <div style={{ fontSize: 11, color: "#888", marginBottom: 4 }}>{card.label}</div>
              <div style={{ fontWeight: 700, fontSize: 14, color: "var(--brand)" }}>{card.value}</div>
            </div>
          ))}
        </div>

        {/* Selected features */}
        {Array.isArray(summary.selected_features) && summary.selected_features.length > 0 && (
          <div className="card" style={{ marginBottom: 16 }}>
            <div style={{ fontWeight: 600, fontSize: 15, marginBottom: 12 }}>
              🎯 Selected Features ({(summary.selected_features as string[]).length})
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              {(summary.selected_features as string[]).map((f: string) => (
                <span key={f} style={S.badge}>{f}</span>
              ))}
            </div>
          </div>
        )}

        {/* Downloads */}
        <div className="card" style={{ marginBottom: 16 }}>
          <div style={{ fontWeight: 600, fontSize: 15, marginBottom: 12 }}>
            📥 Download Outputs
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {downloadFiles.map(({ key, label, icon, ext }) => {
              const url = downloadUrls[key];
              if (!url && !outputPaths[key]) return null;
              return (
                <button
                  key={key}
                  onClick={() => handleDownload(url || `/api/v1/download/${jobId}/${ext}`, ext)}
                  style={{
                    display: "flex", alignItems: "center", gap: 12,
                    padding: "12px 16px",
                    border: "1.5px solid #e0e0e0", borderRadius: 8,
                    cursor: "pointer", background: "white",
                    textAlign: "left", transition: "all 0.15s",
                  }}
                  onMouseEnter={e => (e.currentTarget.style.borderColor = "var(--brand)")}
                  onMouseLeave={e => (e.currentTarget.style.borderColor = "#e0e0e0")}
                >
                  <span style={{ fontSize: 20 }}>{icon}</span>
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 13 }}>{label}</div>
                    <div style={{ fontSize: 11, color: "#888" }}>{ext}</div>
                  </div>
                  <span style={{ marginLeft: "auto", fontSize: 18 }}>⬇️</span>
                </button>
              );
            })}

            {/* EDA Report — view + download */}
            <div style={{
              display: "flex", gap: 8,
              padding: "12px 16px",
              border: "1.5px solid #e0e0e0", borderRadius: 8,
              background: "white",
            }}>
              <span style={{ fontSize: 20 }}>📋</span>
              <div style={{ flex: 1 }}>
                <div style={{ fontWeight: 600, fontSize: 13 }}>EDA Report</div>
                <div style={{ fontSize: 11, color: "#888" }}>eda_report.html</div>
              </div>
              <button
                onClick={handleViewEDA}
                style={{
                  padding: "6px 14px", borderRadius: 6,
                  border: "1.5px solid var(--brand)",
                  background: "var(--brand-bg)", color: "var(--brand)",
                  cursor: "pointer", fontSize: 12, fontWeight: 600,
                }}
              >
                View ↗
              </button>
              <button
                onClick={() => handleDownload(
                  `/api/v1/download/${jobId}/eda_report.html`,
                  "eda_report.html"
                )}
                style={{
                  padding: "6px 14px", borderRadius: 6,
                  border: "1.5px solid #e0e0e0",
                  background: "white", color: "#444",
                  cursor: "pointer", fontSize: 12, fontWeight: 600,
                }}
              >
                ⬇️
              </button>
            </div>
          </div>
        </div>

        {/* Decision log */}
        {decisionLog && decisionLog.length > 0 && (
          <div className="card">
            <div style={{ fontWeight: 600, fontSize: 15, marginBottom: 12 }}>
              📋 Decision Log ({decisionLog.length} decisions)
            </div>
            <div style={{
              maxHeight: 320, overflowY: "auto",
              display: "flex", flexDirection: "column", gap: 6,
            }}>
              {decisionLog.map((entry, idx) => (
                <div
                  key={idx}
                  style={{
                    padding: "10px 14px",
                    background: "#fafafa", borderRadius: 8,
                    border: "1px solid #f0f0f0",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
                    <span style={{
                      ...S.badge,
                      fontSize: 11,
                      background: "#f0f0ff",
                    }}>
                      {entry.step}
                    </span>
                    {entry.column && (
                      <code style={{ fontSize: 11, color: "#666" }}>{entry.column}</code>
                    )}
                  </div>
                  <div style={{ fontSize: 13, fontWeight: 500, color: "#1a1a2e" }}>
                    {entry.action}
                  </div>
                  {entry.reason && (
                    <div style={{ fontSize: 12, color: "#888", marginTop: 2 }}>
                      {String(entry.reason).slice(0, 120)}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    );
  }

  return null;
}