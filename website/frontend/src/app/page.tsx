import Link from "next/link";

export default function LandingPage() {
  return (
    <main>
      <header className="landing-header">
        <div className="container nav">
          <div className="brand">
            <span className="brand-mark">◈</span>
            <span className="brand-name">Autonomous Data Analyst</span>
          </div>
          <Link href="/dashboard" className="btn btn-primary">
            Open Dashboard
          </Link>
        </div>
      </header>

      <section className="hero">
        <div className="container">
          <span className="hero-eyebrow">Self-Healing Agentic AI</span>
          <h1 className="hero-title">
            Turn raw datasets into
            <br />
            <span className="gradient">actionable insights</span>
          </h1>
          <p className="hero-sub">
            Upload CSV or Excel data and let a pipeline of autonomous agents clean it,
            explore it, visualize it, detect anomalies, forecast trends and generate a
            report — recovering from its own failures along the way.
          </p>
          <div className="hero-actions">
            <Link href="/dashboard" className="btn btn-primary" style={{ fontSize: 16, padding: "13px 24px" }}>
              Get started
            </Link>
            <a href="#features" className="btn btn-secondary" style={{ fontSize: 16, padding: "13px 24px" }}>
              How it works
            </a>
          </div>
        </div>
      </section>

      <section id="features" className="container features">
        <h2 className="section-title">A complete analysis pipeline</h2>
        <div className="grid grid-3 feature-grid">
          {FEATURES.map((f) => (
            <div className="card feature-card" key={f.title}>
              <div className="feature-icon">{f.icon}</div>
              <h3>{f.title}</h3>
              <p className="muted">{f.text}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="container how">
        <h2 className="section-title">Self-healing by design</h2>
        <div className="card how-card">
          <ol className="how-steps">
            <li>
              <strong>Detect</strong>
              <span>Each agent captures failures instead of crashing the pipeline.</span>
            </li>
            <li>
              <strong>Retrieve</strong>
              <span>Relevant resolution context is fetched from a FAISS-backed knowledge base.</span>
            </li>
            <li>
              <strong>Correct</strong>
              <span>A safe, predefined fix is proposed — optionally refined by an LLM.</span>
            </li>
            <li>
              <strong>Validate</strong>
              <span>The correction is validated and retried a bounded number of times.</span>
            </li>
          </ol>
          <p className="muted small" style={{ marginTop: 16 }}>
            Generated code is never executed. Corrections use an audited set of predefined,
            validated operations, and the original dataset is always preserved.
          </p>
        </div>
      </section>

      <footer className="landing-footer">
        <div className="container">
          <span>Autonomous Data Analyst — Self-Healing Agentic AI</span>
          <span className="muted">Next.js · FastAPI · LangChain · FAISS</span>
        </div>
      </footer>
    </main>
  );
}

const FEATURES = [
  {
    icon: "🧹",
    title: "Intelligent cleaning",
    text: "Detects missing values, duplicates and type issues while preserving your original file.",
  },
  {
    icon: "📊",
    title: "Exploratory analysis",
    text: "Descriptive statistics, distributions, correlations and plain-language insights.",
  },
  {
    icon: "📈",
    title: "Interactive charts",
    text: "Plotly visualizations built from your actual data — histograms, bars, scatter and heatmaps.",
  },
  {
    icon: "🚨",
    title: "Anomaly detection",
    text: "Adaptive outlier detection with an explanation of the chosen method.",
  },
  {
    icon: "🔮",
    title: "Forecasting",
    text: "Trend forecasting that only runs when a suitable time series exists.",
  },
  {
    icon: "📄",
    title: "Downloadable reports",
    text: "A polished PDF report and CSV summaries of every finding.",
  },
];
