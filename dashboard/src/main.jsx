import React, { useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity, ArrowDownRight, ArrowDownToLine, ArrowRight, ArrowUpRight, BarChart3, CarFront,
  Check, ChevronRight, CircleHelp, Clock3, FileText, GitBranch, LayoutDashboard, Map as MapIcon,
  Menu, Radio, Route, ShieldCheck, SlidersHorizontal, TrafficCone, X, Zap,
} from 'lucide-react'
import { Benchmarks, Evidence, Outcomes, ScenarioTable } from './Analysis'
import TrafficMap from './TrafficMap'
import { asset, clock, fmt, loadProject, loadReplay, replayEvents, scenarios, strategies } from './data'
import './styles.css'

const navigation = {
  overview: { title: 'Overview', heading: 'Traffic overview', icon: LayoutDashboard, subtitle: 'Explore the Islamabad simulation and see how each strategy changes traffic.' },
  scenarios: { title: 'Scenario lab', heading: 'Scenario lab', icon: MapIcon, subtitle: 'Compare fixed signals, dynamic routing and adaptive control under the same demand.' },
  benchmarks: { title: 'Benchmarks', heading: 'Performance benchmarks', icon: BarChart3, subtitle: 'Compare the sequential, OpenMP, CUDA and MPI implementations across workloads.' },
  evidence: { title: 'Run evidence', heading: 'Run evidence', icon: ShieldCheck, subtitle: 'Inspect the saved correctness checks, hardware and source provenance.' },
}

const eventStyles = {
  closure: { icon: TrafficCone, color: 'rose', label: 'Road closure' },
  reopened: { icon: Check, color: 'green', label: 'Road reopened' },
  reroute: { icon: Route, color: 'violet', label: 'Vehicle rerouted' },
  no_path: { icon: Route, color: 'amber', label: 'No valid alternative' },
  signals: { icon: SlidersHorizontal, color: 'blue', label: 'Signal plans updated' },
}

function pageFromHash() {
  const page = window.location.hash.slice(1)
  return Object.hasOwn(navigation, page) ? page : 'overview'
}

function Sidebar({ page, open, setOpen, hardware }) {
  return <>
    {open && <button className="mobile-overlay" aria-label="Close navigation" onClick={() => setOpen(false)} />}
    <aside className={`sidebar ${open ? 'sidebar-open' : ''}`}>
      <a className="brand" href="#overview" onClick={() => setOpen(false)}>
        <span className="brand-mark"><Route size={24} strokeWidth={2.35} /></span>
        <div><strong>CityFlow</strong><small>Traffic Intelligence</small></div>
      </a>
      <nav aria-label="Workspace" className="sidebar-nav">
        <p>WORKSPACE</p>
        {Object.entries(navigation).map(([key, { title, icon: Icon }]) =>
          <a href={`#${key}`} key={key} aria-current={page === key ? 'page' : undefined}
            className={page === key ? 'nav-item active' : 'nav-item'} onClick={() => setOpen(false)}>
            <Icon size={18} /><span>{title}</span>{page === key && <ChevronRight size={15} className="nav-chevron" />}
          </a>
        )}
        <p className="resource-label">RESOURCES</p>
        <a className="nav-item" href={asset('report.html')} target="_blank" rel="noreferrer"><FileText size={18} /><span>Project report</span><ArrowUpRight size={14} className="nav-chevron" /></a>
        <a className="nav-item" href={asset('presentation.html')} target="_blank" rel="noreferrer"><CircleHelp size={18} /><span>Viva slides</span><ArrowUpRight size={14} className="nav-chevron" /></a>
      </nav>
      <div className="sidebar-end">
        <div className="runtime-card"><span className="runtime-icon"><Activity size={16} /></span>
          <div><strong>Kaggle run</strong><span>{hardware?.profile === 'full' ? 'Full profile' : (hardware?.profile || 'Loading export')}</span></div>
          <i className="status-dot" />
        </div>
        <div className="workspace-owner"><span className="avatar">AA</span><div><strong>Muhammad Zeyyan</strong><small>Project workspace</small></div></div>
      </div>
    </aside>
  </>
}

function Stat({ label, value, unit, icon: Icon, color, children }) {
  return <article className="stat">
    <div className="stat-head"><span>{label}</span><i className={`tint ${color}`}><Icon size={17} /></i></div>
    <div className="stat-value">{value}{unit && <small>{unit}</small>}</div>
    <div className="stat-foot">{children}</div>
  </article>
}

function OverviewStats({ data, result }) {
  const baseline = data.summaries.find(row => row.scenario === result.scenario && row.strategy === 'fixed_original')
  const completed = result.completed - baseline.completed
  const wait = Number(baseline.mean_wait_s_per_released) - result.mean_wait_s_per_released
  const best = Math.max(...data.benchmark.filter(row => row.implementation !== 'sequential').map(row => Number(row.speedup)))
  return <div className="stat-grid">
    <Stat label="Completed trips" value={fmt(result.completed)} icon={CarFront} color="green">
      {completed ? <span className={completed > 0 ? 'trend good' : 'trend neutral'}>{completed > 0 ? <ArrowUpRight size={13} /> : <ArrowDownRight size={13} />}{completed > 0 ? '+' : '−'}{fmt(Math.abs(completed))}</span> : null}
      <span>{completed ? 'vs. fixed routes' : `of ${fmt(result.released)} released`}</span>
    </Stat>
    <Stat label="Mean wait" value={fmt(result.mean_wait_s_per_released, 1)} unit="s" icon={Clock3} color="blue">
      {wait ? <span className={wait > 0 ? 'trend good' : 'trend neutral'}>{wait > 0 ? <ArrowDownRight size={13} /> : <ArrowUpRight size={13} />}{wait > 0 ? '−' : '+'}{fmt(Math.abs(wait), 1)} s</span> : null}
      <span>{wait ? 'vs. fixed routes' : 'per released vehicle'}</span>
    </Stat>
    <Stat label="Reroute decisions" value={fmt(result.reroutes)} icon={GitBranch} color="violet">
      <span>{fmt(result.no_path_decisions)} requests without an alternative</span>
    </Stat>
    <Stat label="Peak compute speedup" value={fmt(best, 2)} unit="×" icon={Zap} color="amber">
      <a href="#benchmarks">View benchmarks <ArrowRight size={13} /></a>
    </Stat>
  </div>
}

function describeEvent(event, network) {
  if (event.road !== undefined) return `Road ${network.edges[event.road].id}`
  if (event.type === 'signals') return `${event.count} junctions received timing plans`
  if (event.type === 'reroute') return `Vehicle ${event.vehicle} · ${event.new_path.length} segments in detour`
  return `Vehicle ${event.vehicle} · route request`
}

function ActivityLog({ events, activeTick, network, onSelect, selected, signalUpdates, signalNode, setSignalNode }) {
  const [filter, setFilter] = useState('all')
  const [mode, setMode] = useState('events')
  const list = useRef(null)
  const anchor = useRef(null)
  const filtered = useMemo(() => events.filter(event => filter === 'all' ||
    (filter === 'roads' ? ['closure', 'reopened'].includes(event.type) :
      filter === 'routes' ? ['reroute', 'no_path'].includes(event.type) : event.type === 'signals')), [events, filter])
  const nearest = filtered.findIndex(event => event.tick >= activeTick)
  const current = nearest >= 0 ? nearest : filtered.length - 1
  const latestTick = signalUpdates.findLast(event => event.tick <= activeTick)?.tick
  const plans = latestTick === undefined ? [] : signalUpdates.filter(event => event.tick === latestTick)
    .sort((a, b) => Math.abs(b.green_phase_0 - b.green_phase_1) - Math.abs(a.green_phase_0 - a.green_phase_1))
  useEffect(() => {
    if (mode === 'events' && list.current && anchor.current) list.current.scrollTop = anchor.current.offsetTop
  }, [current, filter, mode])
  return <section className="panel activity-panel">
    <header className="panel-heading"><div><h2>{mode === 'events' ? 'Activity log' : 'Signal timings'}</h2>
      <p>{mode === 'events' ? 'Closures, detours and signal updates' : 'Green time at each signalized junction'}</p></div>
      <span className="tint green">{mode === 'events' ? <Radio size={17} /> : <SlidersHorizontal size={17} />}</span></header>
    <div className="activity-tabs" aria-label="Replay inspector">
      <button aria-pressed={mode === 'events'} onClick={() => { setMode('events'); setSignalNode(null) }}>Events</button>
      <button aria-pressed={mode === 'signals'} onClick={() => setMode('signals')}>Signals</button>
    </div>
    {mode === 'events' ? <>
    <div className="activity-controls">
      <select aria-label="Filter replay events" value={filter} onChange={event => setFilter(event.target.value)}>
        <option value="all">All events</option><option value="roads">Road changes</option>
        <option value="routes">Route decisions</option><option value="signals">Signal updates</option>
      </select>
      <span>{fmt(filtered.length)} events</span>
    </div>
    <div className="event-list" aria-label="Replay events" ref={list}>
      {filtered.map((event, itemIndex) => {
        const item = eventStyles[event.type]
        const Icon = item.icon
        return <button className={`event-row ${event === selected ? 'current' : ''}`}
          key={`${event.type}/${event.tick}/${event.road ?? event.vehicle ?? ''}/${itemIndex}`}
          ref={itemIndex === current ? anchor : null}
          onClick={() => onSelect(event)} aria-pressed={event === selected}>
          <i className={`tint ${item.color}`}><Icon size={15} /></i>
          <div><strong>{item.label}</strong><small>{describeEvent(event, network)}</small></div>
          <time>{clock(event.tick)}</time>
        </button>
      })}
      {!filtered.length && <div className="empty-state">No matching events in this replay.</div>}
    </div></> : <>
      <div className="activity-controls"><span>{plans.length ? `${plans.length} junctions` : 'Fixed timing'}</span>
        <span>{plans.length ? `Updated at ${clock(latestTick)}` : `At ${clock(activeTick)}`}</span></div>
      <div className="event-list" aria-label="Junction timings">
        {plans.length ? plans.map(plan => <button key={plan.node}
          className={`event-row signal-row ${signalNode === plan.node ? 'current' : ''}`}
          aria-pressed={signalNode === plan.node}
          onClick={() => setSignalNode(signalNode === plan.node ? null : plan.node)}>
          <div><strong>Junction {network.nodes[plan.node].id}</strong>
            <small>{plan.green_phase_0 * 2} s directional group 1 · {plan.green_phase_1 * 2} s group 2</small></div>
          <span className="signal-split" title="Green time split"><i style={{ width: `${plan.green_phase_0 / (plan.green_phase_0 + plan.green_phase_1) * 100}%` }} /></span>
        </button>) : <div className="empty-state">The default plan gives both directional groups 24 seconds of green time.</div>}
      </div>
    </>}
    <div className="activity-footer"><span className="status-dot" /> Synced to the replay timeline</div>
  </section>
}

function ReplayWorkspace({ data, scenario, strategy }) {
  const [replay, setReplay] = useState(null)
  const [index, setIndex] = useState(0)
  const [road, setRoad] = useState(null)
  const [event, setEvent] = useState(null)
  const [signalNode, setSignalNode] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => {
    let active = true
    loadReplay(scenario, strategy).then(result => {
      if (!active) return
      const closure = result.trace.findIndex(frame => frame.closed.length)
      setIndex(closure >= 0 ? closure : Math.floor(result.trace.length / 4))
      setReplay(result)
    }).catch(reason => { if (active) setError(reason.message) })
    return () => { active = false }
  }, [scenario, strategy])
  const events = useMemo(() => replay ? replayEvents(replay) : [], [replay])
  if (error) return <div className="empty-state" role="alert">{error}</div>
  if (!replay) return <div className="panel empty-state replay-loading" role="status">Loading replay…</div>

  function changeFrame(frameIndex) {
    setIndex(frameIndex)
    setEvent(null)
  }

  function selectEvent(item) {
    const match = replay.trace.findIndex(frame => frame.tick >= item.tick)
    setIndex(match >= 0 ? match : replay.trace.length - 1)
    setEvent(item)
    setRoad(item.road ?? null)
  }

  return <div className="view-stack">
    <OverviewStats data={data} result={replay.summary} />
    <div className="replay-grid">
      <TrafficMap network={data.network} replay={replay} index={index} setIndex={changeFrame}
        selectedRoute={event?.type === 'reroute' ? event : null} selectedRoad={road} setSelectedRoad={setRoad}
        selectedSignal={signalNode} />
      <ActivityLog events={events} activeTick={replay.trace[index].tick} network={data.network}
        selected={event} onSelect={selectEvent} signalUpdates={replay.signals}
        signalNode={signalNode} setSignalNode={setSignalNode} />
    </div>
    <Outcomes summaries={data.summaries} scenario={scenario} strategy={strategy} />
  </div>
}

function App() {
  const [page, setPage] = useState(pageFromHash)
  const [mobileNav, setMobileNav] = useState(false)
  const [scenario, setScenario] = useState('closure')
  const [strategy, setStrategy] = useState('adaptive_reroute')
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    function onHashChange() { setPage(pageFromHash()); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  useEffect(() => {
    loadProject().then(setData).catch(reason => setError(reason.message))
  }, [])

  const current = navigation[page]
  function openScenario(value) {
    setScenario(value)
    window.location.hash = 'overview'
  }

  return <div className="app-shell">
    <Sidebar page={page} open={mobileNav} setOpen={setMobileNav} hardware={data?.hardware} />
    <div className="app-body">
      <header className="topbar">
        <div className="breadcrumbs">
          <button className="icon-button mobile-menu" aria-label="Open navigation" onClick={() => setMobileNav(!mobileNav)}><Menu size={21} /></button>
          <span>Workspace</span><ChevronRight size={14} /><strong>{current.title}</strong>
        </div>
        <div className="topbar-actions">
          <span className="data-label"><i className="status-dot" /> Kaggle export</span>
          <a className="button compact top-download" href={asset('benchmarks/benchmark_summary.csv')} download
            aria-label="Download benchmarks"><ArrowDownToLine size={15} /> <span>Download benchmarks</span></a>
        </div>
      </header>
      <main>
        <div className="page-heading">
          <div><h1>{current.heading}</h1><p>{current.subtitle}</p></div>
          {page === 'overview' && <div className="scope-controls">
            <label><span>Scenario</span><select aria-label="Scenario" value={scenario} onChange={event => setScenario(event.target.value)}>
              {Object.entries(scenarios).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
            </select></label>
            <label><span>Strategy</span><select aria-label="Strategy" value={strategy} onChange={event => setStrategy(event.target.value)}>
              {Object.entries(strategies).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
            </select></label>
          </div>}
        </div>
        {error && <div className="panel empty-state" role="alert"><X size={16} /> {error}</div>}
        {!data && !error && <div className="panel empty-state" role="status">Loading the verified Kaggle export…</div>}
        {data && page === 'overview' && <ReplayWorkspace key={`${scenario}/${strategy}`} data={data} scenario={scenario} strategy={strategy} />}
        {data && page === 'scenarios' && <div className="view-stack">
          <Outcomes summaries={data.summaries} strategy={strategy} full onScenarioChange={openScenario} />
          <ScenarioTable summaries={data.summaries} />
        </div>}
        {data && page === 'benchmarks' && <Benchmarks benchmark={data.benchmark} trials={data.trials} ranks={data.ranks} />}
        {data && page === 'evidence' && <Evidence hardware={data.hardware} provenance={data.provenance} checks={data.checks} />}
      </main>
    </div>
  </div>
}

createRoot(document.getElementById('root')).render(<App />)
