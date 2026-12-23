import React, { useMemo, useState } from 'react'
import { ArrowDownToLine, ArrowUpRight, Check, ChevronRight, Cpu, GitBranch, Layers3, ShieldCheck, Zap } from 'lucide-react'
import { asset, fmt, modules, scenarios, strategies } from './data'

export function Download({ file, children }) {
  return <a className="button compact" href={asset(file)} download><ArrowDownToLine size={15} />{children}</a>
}

const strategyColors = { adaptive_reroute: '#159875', fixed_reroute: '#627fe0', fixed_original: '#9ca9be' }
const metrics = {
  completed: { label: 'Completed trips', unit: '', digits: 0 },
  mean_wait_s_per_released: { label: 'Mean wait', unit: ' s', digits: 1 },
  reroutes: { label: 'Reroutes', unit: '', digits: 0 },
}

export function Outcomes({ summaries, scenario, strategy, full = false, onScenarioChange }) {
  const [metric, setMetric] = useState('completed')
  const visible = full ? Object.keys(scenarios) : [scenario]
  const max = Math.max(...summaries.filter(row => visible.includes(row.scenario)).map(row => Number(row[metric])), 1)
  return <section className="panel outcomes-panel">
    <header className="panel-heading">
      <div><h2>Strategy comparison</h2><p>{full ? 'Three strategies under each traffic condition' : `Compare outcomes for ${scenarios[scenario].toLowerCase()}`}</p></div>
      <label className="select-inline"><span className="sr-only">Outcome metric</span><select value={metric} onChange={event => setMetric(event.target.value)}>
        {Object.entries(metrics).map(([key, item]) => <option value={key} key={key}>{item.label}</option>)}
      </select></label>
    </header>
    <div className={full ? 'outcome-grid' : 'outcomes'}>
      {visible.map(key => <div className="outcome-group" key={key}>
        {full && <button className="text-button outcome-title" onClick={() => onScenarioChange(key)}>{scenarios[key]} <ArrowUpRight size={14} /></button>}
        {Object.entries(strategies).map(([id, name]) => {
          const row = summaries.find(item => item.scenario === key && item.strategy === id)
          return <div className={`outcome-row ${id === strategy ? 'selected-outcome' : ''}`} key={id}>
            <span>{name}</span>
            <div className="bar-track"><i style={{ width: `${Number(row[metric]) / max * 100}%`, background: strategyColors[id] }} /></div>
            <strong>{fmt(row[metric], metrics[metric].digits)}{metrics[metric].unit}</strong>
          </div>
        })}
      </div>)}
    </div>
  </section>
}

export function ScenarioTable({ summaries }) {
  return <section className="panel">
    <header className="panel-heading"><div><h2>Scenario outcomes</h2><p>End-of-run results from the Kaggle simulation</p></div>
      <Download file="traffic/summary.csv">Traffic CSV</Download>
    </header>
    <div className="table-wrap"><table>
      <thead><tr><th>Scenario</th><th>Strategy</th><th>Released</th><th>Completed</th><th>Mean wait</th><th>Reroutes</th></tr></thead>
      <tbody>{summaries.map(row => <tr key={`${row.scenario}/${row.strategy}`}>
        <td>{scenarios[row.scenario]}</td><td>{strategies[row.strategy]}</td><td>{fmt(row.released)}</td>
        <td><strong>{fmt(row.completed)}</strong></td><td>{fmt(row.mean_wait_s_per_released, 1)} s</td><td>{fmt(row.reroutes)}</td>
      </tr>)}</tbody>
    </table></div>
  </section>
}

const benchmarkKey = row => [row.module, row.implementation, row.workload, row.workers, row.tuning].join('/')
const metricOptions = { speedup: 'Speedup', median_ms: 'Median runtime', throughput_per_s: 'Throughput' }
const benchmarkValue = (metric, value) => metric === 'speedup' ? `${fmt(value, 2)}×`
  : metric === 'median_ms' ? `${fmt(value, 3)} ms` : `${fmt(value)}/s`

function configuration(row) {
  if (row.implementation === 'sequential') return 'Sequential'
  if (row.module === 'signals') return `CUDA · ${row.tuning.replace('/', ' / ')}`
  if (row.module === 'routing') return `MPI · ${row.workers} ${row.workers === '1' ? 'rank' : 'ranks'}`
  return `OpenMP · ${row.workers} ${row.workers === '1' ? 'thread' : 'threads'} · ${row.tuning}`
}

export function Benchmarks({ benchmark, trials, ranks }) {
  const [module, setModule] = useState('signals')
  const [workload, setWorkload] = useState('')
  const [metric, setMetric] = useState('speedup')
  const [selection, setSelection] = useState(null)
  const available = benchmark.filter(row => row.module === module)
  const sizes = [...new Set(available.map(row => row.workload))]
  const currentSize = workload || sizes.at(-1)
  const rows = available.filter(row => row.workload === currentSize)
  const best = [...rows].filter(row => row.implementation !== 'sequential').sort((a, b) => Number(b.speedup) - Number(a.speedup))[0]
  const selected = rows.find(row => benchmarkKey(row) === selection) || best || rows[0]
  const anchor = rows.find(row => row.implementation === 'sequential')
  const raw = useMemo(() => trials.filter(row => benchmarkKey(row) === benchmarkKey(selected)), [trials, selected])
  const max = Math.max(...rows.map(row => Number(row[metric])), 1e-6)
  const relatedRanks = module === 'routing' && selected.implementation === 'MPI'
    ? ranks.filter(row => row.workload === currentSize && row.ranks === selected.workers) : []
  return <div className="view-stack">
    <div className="tabs" aria-label="Benchmark modules">
      {Object.entries(modules).map(([key, item]) => <button key={key} className={module === key ? 'tab active' : 'tab'}
        aria-pressed={module === key} onClick={() => { setModule(key); setWorkload(''); setSelection(null) }}>
        {key === 'signals' ? <Zap size={16} /> : key === 'routing' ? <GitBranch size={16} /> : <Cpu size={16} />}
        {item.name}<span>{item.label}</span>
      </button>)}
    </div>
    <div className="benchmark-grid">
      <section className="panel benchmark-chart">
        <header className="panel-heading"><div><h2>{modules[module].label}</h2><p>Select a configuration to inspect its five trials</p></div>
          <div className="inline-controls">
            <select aria-label="Workload" value={currentSize} onChange={event => { setWorkload(event.target.value); setSelection(null) }}>
              {sizes.map(size => <option key={size} value={size}>{fmt(size)} {modules[module].unit}</option>)}
            </select>
            <select aria-label="Benchmark metric" value={metric} onChange={event => setMetric(event.target.value)}>
              {Object.entries(metricOptions).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
            </select>
          </div>
        </header>
        <div className="benchmark-bars">
          {rows.map(row => <button key={benchmarkKey(row)} className={`benchmark-bar ${row === selected ? 'chosen' : ''}`}
            aria-pressed={row === selected} onClick={() => setSelection(benchmarkKey(row))}>
            <span>{configuration(row)}</span><div className="bar-track"><i style={{
              width: `${Number(row[metric]) / max * 100}%`,
              background: row === anchor ? '#a7b2c4' : modules[module].color,
            }} /></div><strong>{benchmarkValue(metric, row[metric])}</strong>
          </button>)}
        </div>
      </section>
      <section className="panel trials-card">
        <header className="panel-heading"><div><h2>Trial inspector</h2><p>{configuration(selected)}</p></div><Layers3 size={18} /></header>
        <div className="trial-median"><strong>{fmt(selected.median_ms, 3)} <small>ms</small></strong>
          <span>Median runtime · {fmt(selected.speedup, 2)}× sequential</span></div>
        <div className="trial-list">{raw.map(row => <div key={row.trial}><span>Trial {row.trial}</span><strong>{fmt(row.total_ms, 3)} ms</strong></div>)}</div>
        {[
          ['Kernel', 'median_kernel_ms'], ['Data transfer', 'median_transfer_ms'],
          ['MPI communication', 'median_communication_ms'], ['Snapshot broadcast', 'snapshot_broadcast_ms'],
        ].filter(([, key]) => selected[key] !== '').map(([name, key]) =>
          <div className="trial-extra" key={key}><span>{name}</span><strong>{fmt(selected[key], 3)} ms</strong></div>
        )}
      </section>
    </div>
    <section className="panel">
      <header className="panel-heading"><div><h2>{modules[module].name} configurations</h2><p>Median of five measured trials after warm-up</p></div>
        <div className="inline-controls"><Download file="benchmarks/benchmark_summary.csv">Summary CSV</Download><Download file="benchmarks/timing_trials.csv">Raw trials</Download></div>
      </header>
      <div className="table-wrap"><table>
        <thead><tr><th>Configuration</th><th>Workload</th><th>Median runtime</th><th>Speedup</th><th>Throughput</th></tr></thead>
        <tbody>{available.map(row => <tr key={benchmarkKey(row)} className={row === selected ? 'selected-table-row' : ''}>
          <td><button className="table-button" onClick={() => { setWorkload(row.workload); setSelection(benchmarkKey(row)) }}>{configuration(row)}<ChevronRight size={14} /></button></td>
          <td>{fmt(row.workload)}</td><td>{benchmarkValue('median_ms', row.median_ms)}</td><td>{benchmarkValue('speedup', row.speedup)}</td>
          <td>{benchmarkValue('throughput_per_s', row.throughput_per_s)}</td>
        </tr>)}</tbody>
      </table></div>
    </section>
    {!!relatedRanks.length && <section className="panel">
      <header className="panel-heading"><div><h2>MPI rank workload</h2><p>Last measured trial · single host</p></div>
        <Download file="benchmarks/mpi_rank_load.csv">Rank CSV</Download></header>
      <div className="table-wrap"><table><thead><tr><th>Rank</th><th>Requests assigned</th><th>Compute time</th></tr></thead>
        <tbody>{relatedRanks.map(rank => <tr key={rank.rank}><td>{rank.rank}</td><td>{fmt(rank.requests)}</td><td>{fmt(rank.last_trial_compute_ms, 3)} ms</td></tr>)}</tbody>
      </table></div>
    </section>}
  </div>
}

export function Evidence({ hardware, checks, provenance }) {
  const details = [
    ['Dataset', hardware.dataset], ['Run profile', hardware.profile], ['CPU', hardware.cpu],
    ['Available CPU workers', hardware.usable_cpus], ['GPU inventory', hardware.gpus?.join(' · ')],
    ['MPI launcher', hardware.mpi], ['MPI hosts', hardware.mpi_hosts], ['Compiler', hardware.compiler],
    ['Python', hardware.python], ['SUMO build', provenance.sumo_version],
    ['Source SHA-256', hardware.embedded_source_sha256],
  ]
  return <div className="view-stack">
    <section className="panel"><header className="panel-heading"><div><h2>Correctness checks</h2><p>Saved preflight results for the full Kaggle run</p></div><ShieldCheck size={20} /></header>
      <div className="check-grid">{checks.map(check => <article key={check.check}><span className="check-icon"><Check size={16} /></span>
        <div><h3>{check.check}</h3><p>{check.detail}</p></div><span className="pill success">{check.status}</span>
      </article>)}</div>
    </section>
    <section className="panel"><header className="panel-heading"><div><h2>Run environment</h2><p>Hardware, toolchain and dataset provenance</p></div>
      <Download file="manifest.json">Manifest</Download></header>
      <dl className="detail-grid">{details.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value ?? '—'}</dd></div>)}</dl>
    </section>
  </div>
}
