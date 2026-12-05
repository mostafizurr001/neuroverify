import React, { useState, useEffect, useCallback } from 'react'
import {
  Activity, Search, AlertTriangle, CheckCircle2, HelpCircle,
  BookOpen, Network, Gauge, Layers, Repeat, FlaskConical, Play,
} from 'lucide-react'

const API = ''  // vite proxies /api -> flask

/* Signal metadata: label, icon, one-line description of what it measures. */
const SIGNAL_META = {
  nli:          { label: 'Grounded NLI',      icon: BookOpen, desc: 'Claim vs. retrieved evidence: contradiction / entailment.' },
  graph:        { label: 'Entity Graph',      icon: Network,  desc: 'Subject–relation–object triples over evidence.' },
  kb:           { label: 'Knowledge Base',    icon: Layers,   desc: 'Curated facts and known-false patterns.' },
  consistency:  { label: 'Self-Consistency',  icon: Repeat,   desc: 'Agreement across independent model samples (LLM only).' },
  token_uncert: { label: 'Token Uncertainty', icon: Gauge,    desc: 'Per-token log-probability surprisal (LLM w/ logprobs).' },
}
const SIGNAL_ORDER = ['nli', 'graph', 'kb', 'consistency', 'token_uncert']

const SAMPLES = [
  'Albert Einstein invented the telephone in 1876.',
  'The capital of Australia is Canberra.',
  'Buzz Aldrin was the first person to walk on the Moon.',
  'The Mona Lisa was painted by Leonardo da Vinci.',
]

export default function App() {
  const [health, setHealth] = useState(null)
  const [claim, setClaim] = useState('')
  const [mode, setMode] = useState('verify_claim')
  const [sensitivity, setSensitivity] = useState('balanced')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [bench, setBench] = useState(null)
  const [benchLoading, setBenchLoading] = useState(false)

  useEffect(() => {
    fetch(`${API}/api/health`)
      .then(r => r.json()).then(setHealth)
      .catch(() => setHealth({ api: 'offline' }))
  }, [])

  const analyze = useCallback(async (text) => {
    const q = (text ?? claim).trim()
    if (!q) return
    setLoading(true); setError(null); setResult(null)
    try {
      const r = await fetch(`${API}/api/analyze`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, mode, sensitivity }),
      })
      const data = await r.json()
      if (data.error) throw new Error(data.error)
      setResult(data)
    } catch (e) {
      setError(e.message || 'Request failed. Is the API server running?')
    } finally {
      setLoading(false)
    }
  }, [claim, mode, sensitivity])

  const runBenchmark = useCallback(async () => {
    setBenchLoading(true); setBench(null)
    try {
      const r = await fetch(`${API}/api/benchmark/run`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sensitivity }),
      })
      setBench(await r.json())
    } catch (e) {
      setBench({ error: e.message })
    } finally {
      setBenchLoading(false)
    }
  }, [sensitivity])

  const isSim = health && (health.backend === 'simulator' || !health.api_connected)

  return (
    <div className="wrap">
      <header className="masthead">
        <div className="masthead-top">
          <div className="eyebrow">Grounded hallucination detection · v{health?.version || '5.0'}</div>
          {health && (
            <div className="status-chip">
              <span className={`dot ${health.api === 'offline' ? '' : isSim ? 'sim' : 'live'}`} />
              {health.api === 'offline' ? 'API offline'
                : isSim ? 'Simulator (no API key)'
                : `${health.backend} · ${health.model}`}
            </div>
          )}
        </div>
        <h1 className="title">Neuro<em>Verify</em></h1>
        <p className="subtitle">
          Every verdict is traced to a real check against retrieved evidence and real
          model outputs. When a signal can't be computed, the ledger says so — it is
          never filled with a fabricated number.
        </p>
      </header>

      <section className="console">
        <label className="field-label" htmlFor="claim">Claim to verify</label>
        <textarea
          id="claim" className="claim-input"
          placeholder="e.g. Alexander Graham Bell invented the telephone in 1876."
          value={claim}
          onChange={e => setClaim(e.target.value)}
          onKeyDown={e => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) analyze() }}
        />
        <div className="controls">
          <div className="control-group">
            <span className="field-label">Mode</span>
            <div className="seg">
              <button className={mode === 'verify_claim' ? 'on' : ''} onClick={() => setMode('verify_claim')}>verify claim</button>
              <button className={mode === 'generate' ? 'on' : ''} onClick={() => setMode('generate')}>generate + check</button>
            </div>
          </div>
          <div className="control-group">
            <span className="field-label">Sensitivity</span>
            <div className="seg">
              {['low', 'balanced', 'high'].map(s => (
                <button key={s} className={sensitivity === s ? 'on' : ''} onClick={() => setSensitivity(s)}>{s}</button>
              ))}
            </div>
          </div>
          <button className="run-btn" onClick={() => analyze()} disabled={loading || !claim.trim()}>
            <Search size={16} /> {loading ? 'Analyzing…' : 'Analyze'}
          </button>
        </div>
        <div className="samples">
          <span>try:</span>
          {SAMPLES.map(s => (
            <button key={s} className="chip" onClick={() => { setClaim(s); analyze(s) }}>{s}</button>
          ))}
        </div>
        {loading && <div className="loading-note"><span className="spin" /> Retrieving evidence and running signals…</div>}
        {error && <div className="err">⚠ {error}</div>}
      </section>

      {result && <Results result={result} />}

      <section className="benchmark">
        <h2>Honest benchmark</h2>
        <p className="note">
          Runs the detector over a labeled evaluation set and computes accuracy, AUROC,
          F1, precision and recall from predictions versus ground truth. Baselines are
          real, reproducible reference points — not literature estimates or invented rivals.
        </p>
        <button className="bench-btn" onClick={runBenchmark} disabled={benchLoading}>
          <FlaskConical size={14} style={{ verticalAlign: '-2px', marginRight: 6 }} />
          {benchLoading ? 'Running…' : 'Run benchmark'}
        </button>
        {bench && !bench.error && <BenchTable bench={bench} />}
        {bench?.error && <div className="err">⚠ {bench.error}</div>}
      </section>

      <footer className="foot">
        <b>What changed from v4.</b> The synthetic “EEG / N400 / P600” layer computed
        pseudo-signals from word hashes and measured nothing; it has been removed and
        replaced by real token-logprob uncertainty. The self-referential benchmark that
        derived its own score has been replaced by this labeled evaluation. Detection now
        combines grounded evidence checking, an entity graph, a curated KB, self-consistency
        sampling, and token uncertainty — with unavailable signals dropped, never faked.
      </footer>
    </div>
  )
}

function Results({ result }) {
  const hal = result.is_hallucinated
  const d = result.detection.overall
  const fusion = result.detection.fusion
  const nli = result.nli.primary
  const wiki = result.wikipedia
  const scores = fusion.signal_scores || {}
  const avail = result.signals_available || {}

  return (
    <section className="results">
      <div className="verdict-card">
        <div className={`verdict-band ${hal ? 'hal' : 'fac'}`}>
          <div className={`verdict-word ${hal ? 'hal' : 'fac'}`}>
            {hal ? <AlertTriangle size={30} /> : <CheckCircle2 size={30} />}
            {hal ? 'Likely hallucinated' : 'Supported by evidence'}
          </div>
          <div className="verdict-sub">
            fusion: {fusion.method} · dominant signal: {fusion.dominant_signal} · {result.processing_time_ms}ms
          </div>
        </div>

        <div className="score-row">
          <div className="score-item">
            <div className="score-num">{d.hal_score}<small>%</small></div>
            <div className="score-lbl">Hallucination score</div>
            <div className="meter"><i style={{ width: `${d.hal_score}%`, background: hal ? 'var(--verdict-hal)' : 'var(--verdict-fac)' }} /></div>
          </div>
          <div className="score-item">
            <div className="score-num">{d.confidence}<small>%</small></div>
            <div className="score-lbl">Evidence confidence</div>
            <div className="meter"><i style={{ width: `${d.confidence}%`, background: 'var(--copper)' }} /></div>
          </div>
        </div>

        <div className="section">
          <h3><BookOpen size={13} /> Grounded verdict — {nli.stance}</h3>
          <p className="rationale">{nli.rationale}</p>
          {nli.conflicts?.length > 0 && (
            <ul className="conflict-list">
              {nli.conflicts.map((c, i) => <li key={i}>{c}</li>)}
            </ul>
          )}
          {nli.stance === 'supported' && nli.supports?.length > 0 && (
            <ul className="conflict-list support-list">
              {nli.supports.map((c, i) => <li key={i}>{c}</li>)}
            </ul>
          )}
        </div>

        {mode_has_response(result) && (
          <div className="section">
            <h3><Activity size={13} /> Model response</h3>
            <p className="response-text">{result.response}</p>
          </div>
        )}

        <div className="section">
          <h3><Search size={13} /> Retrieved evidence</h3>
          {wiki.article_count > 0 ? (
            <>
              <div className="entity-tags">
                {wiki.articles_found.map(a => <b key={a}>{a}</b>)}
              </div>
              {Object.entries(wiki.articles || {}).slice(0, 3).map(([k, v]) => (
                <div className="evidence-block" key={k}>
                  <span className="src">Wikipedia · {k}</span>{v}
                </div>
              ))}
            </>
          ) : (
            <div className="evidence-block">
              No external article retrieved for this claim. In this environment the
              detector fell back to the curated knowledge base and graph checks; the
              ledger reflects which signals were actually available.
            </div>
          )}
        </div>
      </div>

      {/* SIGNATURE: signal ledger */}
      <aside className="ledger">
        <h3>Signal ledger</h3>
        <p className="lede">Each detector declares whether it could run on this claim. Hatched bars mean “no data” — not zero risk.</p>
        {SIGNAL_ORDER.map(key => {
          const meta = SIGNAL_META[key]
          const Icon = meta.icon
          const isOn = !!avail[key]
          const sc = scores[key]
          const isDom = fusion.dominant_signal === key
          return (
            <div className="signal-row" key={key}>
              <div className="signal-head">
                <span className={`signal-name ${isDom ? 'dominant' : ''}`}>
                  <Icon size={14} /> {meta.label}
                </span>
                <span className={`avail-tag ${isOn ? 'on' : 'off'}`}>{isOn ? 'active' : 'no data'}</span>
              </div>
              <div className={`signal-bar ${isOn ? '' : 'off'}`}>
                <i style={{ width: isOn ? `${Math.round((sc ?? 0) * 100)}%` : '100%' }} />
              </div>
              <div className="signal-meta">
                {isOn
                  ? `score ${sc?.toFixed?.(2) ?? sc}${isDom ? ' · dominant' : ''} — ${meta.desc}`
                  : `unavailable — ${meta.desc}`}
              </div>
            </div>
          )
        })}
      </aside>
    </section>
  )
}

function mode_has_response(result) {
  return result.mode === 'generate' && result.response &&
    result.response !== result.query
}

function BenchTable({ bench }) {
  const cols = [
    ['accuracy', 'Acc'], ['auroc', 'AUROC'], ['auprc', 'AUPRC'], ['f1', 'F1'],
    ['precision', 'Prec'], ['recall', 'Rec'], ['mcc', 'MCC'], ['ece', 'ECE'],
  ]
  return (
    <>
      <table className="bench">
        <thead>
          <tr>
            <th>Method</th>
            {cols.map(([, l]) => <th key={l}>{l}</th>)}
          </tr>
        </thead>
        <tbody>
          {bench.results.map(row => (
            <tr key={row.method} className={row.method === 'NeuroVerify' ? 'us' : ''}>
              <td>{row.method}</td>
              {cols.map(([k]) => <td key={k}>{row[k]}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note" style={{ marginTop: 12 }}>
        n = {bench.n_samples} · evidence: {bench.evidence_source} · sensitivity: {bench.sensitivity}. {bench.note}
      </p>
    </>
  )
}
