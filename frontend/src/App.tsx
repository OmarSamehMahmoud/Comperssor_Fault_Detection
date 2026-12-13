import { useCallback, useEffect, useState } from "react";
import type { FormEvent } from "react";

type Asset = {
  id: string;
  name: string;
  compressor_family: string;
  manufacturer?: string | null;
  model?: string | null;
  location?: string | null;
  operating_status: string;
};

type EventItem = {
  id: string;
  asset_id?: string | null;
  title: string;
  description: string;
  severity: string;
  status: string;
  created_at: string;
};

const statusLabel: Record<string, string> = {
  open: "Open",
  acknowledged: "Acknowledged",
  investigating: "Investigating",
  resolved: "Resolved",
};

function App() {
  const [assets, setAssets] = useState<Asset[]>([]);
  const [events, setEvents] = useState<EventItem[]>([]);
  const [apiOnline, setApiOnline] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [showAssetForm, setShowAssetForm] = useState(false);
  const [assetName, setAssetName] = useState("");
  const [family, setFamily] = useState("reciprocating");
  const [location, setLocation] = useState("");

  const refresh = useCallback(async () => {
    setError("");
    try {
      const [healthResponse, assetsResponse, eventsResponse] = await Promise.all([
        fetch("/api/v1/health"),
        fetch("/api/v1/assets"),
        fetch("/api/v1/events?limit=100"),
      ]);
      if (!healthResponse.ok || !assetsResponse.ok || !eventsResponse.ok) {
        throw new Error("The API returned an error. Check that the backend is running.");
      }
      const [health, assetData, eventData] = await Promise.all([
        healthResponse.json(),
        assetsResponse.json(),
        eventsResponse.json(),
      ]);
      setApiOnline(health.status === "ok");
      setAssets(assetData.items);
      setEvents(eventData.items);
    } catch (cause) {
      setApiOnline(false);
      setError(cause instanceof Error ? cause.message : "Could not connect to the local API.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  async function addAsset(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    try {
      const response = await fetch("/api/v1/assets", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: assetName,
          compressor_family: family,
          location: location || null,
        }),
      });
      if (!response.ok) {
        const detail = await response.json();
        throw new Error(detail.detail || "Could not create compressor asset.");
      }
      setAssetName("");
      setLocation("");
      setShowAssetForm(false);
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not create asset.");
    }
  }

  async function changeEventStatus(item: EventItem, nextStatus: string) {
    try {
      const response = await fetch(`/api/v1/events/${item.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: nextStatus }),
      });
      if (!response.ok) throw new Error("Could not update event status.");
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not update event.");
    }
  }

  const openEvents = events.filter((item) => item.status !== "resolved").length;
  const criticalEvents = events.filter(
    (item) => item.severity === "critical" && item.status !== "resolved",
  ).length;
  const activeAssets = assets.filter((item) => item.operating_status === "active").length;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">CI</div>
          <div><strong>COMPRESSOR</strong><span>ACOUSTIC INTELLIGENCE</span></div>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <nav>
          <a className="nav-item selected" href="#overview"><span>◫</span> Fleet overview</a>
          <a className="nav-item" href="#assets"><span>▦</span> Compressor assets</a>
          <a className="nav-item" href="#events"><span>◉</span> Event inbox</a>
          <a className="nav-item muted" href="#analysis"><span>⌁</span> Acoustic analysis</a>
          <a className="nav-item muted" href="#models"><span>✳</span> AI workbench</a>
        </nav>
        <div className="sidebar-bottom">
          <div className="local-card"><span className="local-dot" /> LOCAL MODE <small>Data stays on this machine</small></div>
          <div className="version">PLATFORM PREVIEW · 0.1.0</div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div><span className="eyebrow">MONITORING / OVERVIEW</span><h1>Fleet overview</h1></div>
          <div className="topbar-right">
            <span className={`connection ${apiOnline ? "online" : "offline"}`}>
              <i /> {apiOnline ? "Backend connected" : "Backend offline"}
            </span>
            <button className="icon-button" onClick={() => void refresh()} aria-label="Refresh data">↻</button>
          </div>
        </header>

        {error && <div className="error-banner" role="alert">{error}</div>}

        <section className="welcome-row" id="overview">
          <div><h2>Industrial acoustic monitoring</h2><p>Track compressor assets, review acoustic events, and manage investigations.</p></div>
          <span className="local-pill">● ON-PREMISE</span>
        </section>

        <section className="metrics-grid" aria-label="Fleet summary">
          <article className="metric-card"><span className="metric-label">REGISTERED ASSETS</span><strong>{loading ? "—" : assets.length}</strong><small>All compressor families</small></article>
          <article className="metric-card"><span className="metric-label">ACTIVE ASSETS</span><strong>{loading ? "—" : activeAssets}</strong><small>Marked operational</small></article>
          <article className="metric-card"><span className="metric-label">OPEN EVENTS</span><strong>{loading ? "—" : openEvents}</strong><small>Awaiting resolution</small></article>
          <article className="metric-card"><span className="metric-label">CRITICAL EVENTS</span><strong className="critical-number">{loading ? "—" : criticalEvents}</strong><small>Require priority review</small></article>
        </section>

        <section className="content-grid">
          <article className="panel assets-panel" id="assets">
            <div className="panel-heading">
              <div><span className="eyebrow">EQUIPMENT REGISTER</span><h3>Compressor assets</h3></div>
              <button className="primary-button" onClick={() => setShowAssetForm((value) => !value)}>＋ Add asset</button>
            </div>

            {showAssetForm && (
              <form className="asset-form" onSubmit={addAsset}>
                <label>Asset name<input required value={assetName} onChange={(event) => setAssetName(event.target.value)} placeholder="e.g. Compressor Line 01" /></label>
                <label>Compressor family<select value={family} onChange={(event) => setFamily(event.target.value)}>
                  <option value="reciprocating">Reciprocating / piston</option>
                  <option value="rotary_screw">Rotary screw</option>
                  <option value="scroll">Scroll</option>
                  <option value="centrifugal">Centrifugal</option>
                  <option value="rotary_vane">Rotary vane</option>
                  <option value="diaphragm">Diaphragm</option>
                  <option value="axial">Axial</option>
                  <option value="other">Other / configurable</option>
                </select></label>
                <label>Location<input value={location} onChange={(event) => setLocation(event.target.value)} placeholder="Factory / production line" /></label>
                <div className="form-actions"><button type="button" className="secondary-button" onClick={() => setShowAssetForm(false)}>Cancel</button><button className="primary-button" type="submit">Save asset</button></div>
              </form>
            )}

            {loading ? <div className="empty-state">Loading equipment register…</div> : assets.length === 0 ? (
              <div className="empty-state"><div className="empty-icon">▦</div><strong>No compressor assets yet</strong><span>Add your first compressor to start building the fleet register.</span></div>
            ) : (
              <div className="table-wrap"><table><thead><tr><th>ASSET</th><th>FAMILY</th><th>LOCATION</th><th>STATUS</th></tr></thead><tbody>
                {assets.map((asset) => <tr key={asset.id}><td><strong>{asset.name}</strong><small>{asset.manufacturer || "Manufacturer not set"}{asset.model ? ` · ${asset.model}` : ""}</small></td><td>{asset.compressor_family.replaceAll("_", " ")}</td><td>{asset.location || "—"}</td><td><span className={`status-tag ${asset.operating_status}`}>{asset.operating_status}</span></td></tr>)}
              </tbody></table></div>
            )}
          </article>

          <article className="panel events-panel" id="events">
            <div className="panel-heading"><div><span className="eyebrow">OPERATOR WORKFLOW</span><h3>Recent events</h3></div><span className="count-badge">{events.length}</span></div>
            {loading ? <div className="empty-state">Loading event inbox…</div> : events.length === 0 ? (
              <div className="empty-state"><div className="empty-icon">◉</div><strong>No events recorded</strong><span>New investigation events will appear here.</span></div>
            ) : (
              <div className="event-list">{events.slice(0, 8).map((item) => (
                <div className="event-row" key={item.id}>
                  <div className={`severity-mark ${item.severity}`} />
                  <div className="event-copy"><strong>{item.title}</strong><p>{item.description || "No additional details"}</p><small>{new Date(item.created_at).toLocaleString()}</small></div>
                  <div className="event-actions"><span className={`status-tag ${item.status}`}>{statusLabel[item.status] || item.status}</span>
                    {item.status !== "resolved" && <select aria-label={`Update status for ${item.title}`} value={item.status} onChange={(event) => void changeEventStatus(item, event.target.value)}>
                      <option value="open">Open</option><option value="acknowledged">Acknowledge</option><option value="investigating">Investigating</option><option value="resolved">Resolve</option>
                    </select>}
                  </div>
                </div>
              ))}</div>
            )}
          </article>
        </section>

        <section className="notice-panel" id="analysis">
          <div className="notice-icon">⌁</div>
          <div><strong>Acoustic analysis is in foundation mode</strong><p>Recordings can be inspected and acoustic features are stored. Automated anomaly alerts and named fault diagnosis remain disabled until compressor-family models are trained and independently validated.</p></div>
          <span className="research-tag">MODEL VALIDATION PENDING</span>
        </section>
        <footer>LOCAL-FIRST INDUSTRIAL AI <span>·</span> UNIVERSAL COMPRESSOR ACOUSTIC INTELLIGENCE</footer>
      </main>
    </div>
  );
}

export default App;
