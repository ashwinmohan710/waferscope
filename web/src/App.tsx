import { useCallback, useEffect, useRef, useState } from "react";
import { call, Detail, Inspection, Overview, pattern } from "./api";
import WaferMap from "./WaferMap";

export default function App() {
  const [overview, setOverview] = useState<Overview | null>(null);
  const [mode, setMode] = useState<"batch" | "queue">("batch");
  const [batch, setBatch] = useState(1);
  const [strip, setStrip] = useState<Inspection[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [detail, setDetail] = useState<Detail | null>(null);
  const [looking, setLooking] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState("");
  const [size, setSize] = useState(() => fit());
  const active = useRef<HTMLButtonElement>(null);

  const fail = useCallback((e: Error) => {
    setError(e.message);
    setPlaying(false);
  }, []);

  const refresh = useCallback(() => {
    call<Overview>("/api/overview").then(setOverview).catch(fail);
  }, [fail]);

  useEffect(() => {
    refresh();
    const resize = () => setSize(fit());
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, [refresh]);

  useEffect(() => {
    let live = true;
    call<Inspection[]>(mode === "batch" ? `/api/batch/${batch}` : "/api/queue")
      .then((rows) => {
        if (!live) return;
        setStrip(rows);
        const interesting = rows.find((r) => r.predicted !== "none") ?? rows[0];
        setSelected(interesting ? interesting.id : null);
        if (!interesting) setDetail(null);
      })
      .catch((e) => live && fail(e));
    return () => {
      live = false;
    };
  }, [mode, batch, fail]);

  useEffect(() => {
    if (selected === null) return;
    let live = true;
    call<Detail>(`/api/wafer/${selected}`)
      .then((d) => {
        if (live) {
          setDetail(d);
          setError("");
        }
      })
      .catch((e) => live && fail(e));
    active.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
    return () => {
      live = false;
    };
  }, [selected, fail]);

  const step = useCallback(
    (by: number) => {
      const at = strip.findIndex((w) => w.id === selected);
      const next = strip[at + by];
      if (next) setSelected(next.id);
      else if (mode === "batch" && by > 0 && overview && batch < overview.batches) setBatch(batch + 1);
      else setPlaying(false);
    },
    [strip, selected, mode, batch, overview],
  );

  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(() => step(1), 900);
    return () => clearTimeout(timer);
  }, [playing, step]);

  async function decide(label: string) {
    if (!detail) return;
    try {
      const saved = await call<Inspection>(`/api/wafer/${detail.id}/review`, { label });
      setDetail({ ...detail, reviewed_as: saved.reviewed_as });
      setStrip((rows) => rows.map((r) => (r.id === detail.id ? { ...r, reviewed_as: saved.reviewed_as } : r)));
      refresh();
    } catch (e) {
      fail(e as Error);
    }
  }

  const open = (next: "batch" | "queue") => {
    setPlaying(false);
    setMode(next);
  };

  return (
    <>
      <header>
        <h1>
          Wafer<span>Scope</span>
        </h1>
        {overview && (
          <dl>
            <div>
              <dt>Wafers inspected</dt>
              <dd>{overview.wafers.toLocaleString()}</dd>
            </div>
            <div>
              <dt>Average yield</dt>
              <dd>{(overview.yield * 100).toFixed(1)}%</dd>
            </div>
            <div>
              <dt>Waiting for review</dt>
              <dd className="hot">{overview.waiting.toLocaleString()}</dd>
            </div>
            <div>
              <dt>Reviewed</dt>
              <dd>{overview.reviewed}</dd>
            </div>
          </dl>
        )}
        <nav>
          <button className={mode === "batch" ? "on" : ""} onClick={() => open("batch")}>
            Line
          </button>
          <button className={mode === "queue" ? "on" : ""} onClick={() => open("queue")}>
            Review queue
          </button>
        </nav>
      </header>
      {error && <p className="error">{error}</p>}
      <main>
        <section className="stage">
          {detail ? (
            <>
              <WaferMap rows={detail.rows} cols={detail.cols} dies={detail.dies} heat={looking ? detail.heat : undefined} size={size} glow />
              <div className="controls">
                <button onClick={() => step(-1)}>Previous</button>
                <button className="play" onClick={() => setPlaying(!playing)}>
                  {playing ? "Pause line" : "Run line"}
                </button>
                <button onClick={() => step(1)}>Next</button>
                <label>
                  <input type="checkbox" checked={looking} onChange={(e) => setLooking(e.target.checked)} /> Show which failures
                  mattered
                </label>
              </div>
            </>
          ) : (
            <p className="quiet">{mode === "queue" ? "The review queue is empty." : "Loading wafers..."}</p>
          )}
        </section>
        {detail && overview && (
          <aside>
            <p className="quiet">
              Wafer {detail.id + 1}, batch {detail.batch}
            </p>
            <h2 className={detail.predicted === "none" ? "" : "hot"}>{pattern(detail.predicted)}</h2>
            <p className={detail.needs_review ? "flag" : "ok"}>
              {detail.needs_review ? "Model is unsure. Needs a person." : "Passed to the log automatically."}
            </p>
            <ul className="scores">
              {detail.scores.map((s) => (
                <li key={s.name}>
                  <span>{pattern(s.name)}</span>
                  <i>
                    <b style={{ width: `${s.p * 100}%` }} />
                  </i>
                  <em>{(s.p * 100).toFixed(1)}%</em>
                </li>
              ))}
            </ul>
            <div className="numbers">
              <span>Yield</span>
              <b>{(detail.yield * 100).toFixed(1)}%</b>
              <span>Failed dies</span>
              <b>{detail.failed}</b>
              <span>Failure clusters</span>
              <b>{detail.clusters}</b>
              <span>Largest cluster</span>
              <b>{detail.largest_cluster} dies</b>
            </div>
            <h3>Your call</h3>
            <div className="choices">
              {overview.classes.map((c) => (
                <button key={c} className={detail.reviewed_as === c ? "on" : ""} onClick={() => decide(c)}>
                  {pattern(c)}
                </button>
              ))}
            </div>
            {detail.reviewed_as && (
              <p className="quiet">
                Saved. The dataset engineers labelled this one <b>{pattern(detail.dataset_label)}</b>.
              </p>
            )}
          </aside>
        )}
        <footer>
          <div className="stripHead">
            {mode === "batch" ? (
              <>
                <button disabled={batch <= 1} onClick={() => setBatch(batch - 1)}>
                  Earlier
                </button>
                <span>
                  Batch {batch} of {overview?.batches ?? "..."}
                </span>
                <button disabled={!overview || batch >= overview.batches} onClick={() => setBatch(batch + 1)}>
                  Later
                </button>
              </>
            ) : (
              <>
                <span>Least certain first</span>
                <button onClick={() => call<Inspection[]>("/api/queue").then((rows) => { setStrip(rows); setSelected(rows[0]?.id ?? null); }).catch(fail)}>
                  Refresh queue
                </button>
              </>
            )}
          </div>
          <div className="strip">
            {strip.map((w) => (
              <button
                key={w.id}
                ref={w.id === selected ? active : undefined}
                className={`${w.id === selected ? "on" : ""} ${w.needs_review && !w.reviewed_as ? "flagged" : ""}`}
                onClick={() => setSelected(w.id)}
              >
                <WaferMap rows={w.rows} cols={w.cols} dies={w.dies} size={76} />
                <span>{pattern(w.predicted)}</span>
              </button>
            ))}
          </div>
        </footer>
      </main>
    </>
  );
}

function fit() {
  return Math.max(280, Math.min(window.innerWidth - 40, window.innerHeight - 330, 640));
}
