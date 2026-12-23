export const scenarios = { closure: 'Road closure', peak: 'Peak traffic', normal: 'Normal traffic' }
export const strategies = {
  adaptive_reroute: 'Adaptive + rerouting',
  fixed_reroute: 'Fixed + rerouting',
  fixed_original: 'Fixed + original routes',
}
export const modules = {
  signals: { name: 'CUDA', label: 'Signal scoring', unit: 'candidates', color: '#128467' },
  routing: { name: 'MPI', label: 'Route planning', unit: 'requests', color: '#4168d6' },
  simulation: { name: 'OpenMP', label: 'Traffic simulation', unit: 'vehicles', color: '#8265cb' },
}

export const fmt = (value, digits = 0) => Number(value).toLocaleString('en-US', {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
})
export const clock = tick => `${String(Math.floor(tick * 2 / 60)).padStart(2, '0')}:${String(tick * 2 % 60).padStart(2, '0')}`
export const asset = name => `${import.meta.env.BASE_URL}results/${name}`
const cache = new Map()

async function request(name, parse) {
  if (!cache.has(name)) {
    const job = fetch(asset(name)).then(response => {
      if (!response.ok) throw new Error(`Could not load ${name} (${response.status})`)
      return parse(response)
    }).catch(error => { cache.delete(name); throw error })
    cache.set(name, job)
  }
  return cache.get(name)
}

export const json = name => request(name, response => response.json())

function parseCsv(text) {
  const records = []
  let record = [], field = '', quoted = false
  for (let index = 0; index < text.length; index++) {
    const character = text[index]
    if (character === '"') {
      if (quoted && text[index + 1] === '"') {
        field += '"'
        index++
      } else {
        quoted = !quoted
      }
    } else if (!quoted && (character === ',' || character === '\n')) {
      record.push(field)
      field = ''
      if (character === '\n') {
        records.push(record)
        record = []
      }
    } else if (character !== '\r' || quoted) field += character
  }
  if (field.length || record.length) records.push([...record, field])
  const [keys, ...rows] = records
  return rows.map(row => Object.fromEntries(keys.map((key, index) => [key, row[index] ?? ''])))
}

export const csv = name => request(name, response => response.text().then(parseCsv))

export async function loadProject() {
  const [network, provenance, hardware, checks, summaries, benchmark, trials, ranks] = await Promise.all([
    json('traffic/network.json'), json('traffic/provenance.json'), json('hardware.json'), json('correctness.json'),
    csv('traffic/summary.csv'), csv('benchmarks/benchmark_summary.csv'), csv('benchmarks/timing_trials.csv'),
    csv('benchmarks/mpi_rank_load.csv'),
  ])
  return { network, provenance, hardware, checks, summaries, benchmark, trials, ranks }
}

export const loadReplay = (scenario, strategy) => json(`traffic/${scenario}__${strategy}.json`)

export function replayEvents(replay) {
  let previous = new Set()
  const events = []
  for (const frame of replay.trace) {
    const current = new Set(frame.closed)
    for (const road of current) {
      if (!previous.has(road)) events.push({ type: 'closure', tick: frame.tick, road })
    }
    for (const road of previous) {
      if (!current.has(road)) events.push({ type: 'reopened', tick: frame.tick, road })
    }
    previous = current
  }
  for (const route of replay.routes) {
    events.push({ ...route, type: route.status === 'rerouted' ? 'reroute' : 'no_path' })
  }
  const updates = new Map()
  for (const plan of replay.signals) {
    const count = updates.get(plan.tick) || 0
    updates.set(plan.tick, count + 1)
  }
  for (const [tick, count] of updates) events.push({ type: 'signals', tick, count })
  return events.sort((a, b) => a.tick - b.tick)
}
