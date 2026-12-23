import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const app = fileURLToPath(new URL('..', import.meta.url))
const source = resolve(process.env.CITYFLOW_RESULTS_DIR || join(app, '..', 'CityFlow_Results'))
const destination = join(app, 'public', 'results')
const manifest = JSON.parse(await readFile(join(source, 'manifest.json'), 'utf8'))
const files = [
  'hardware.json', 'correctness.json', 'dashboard.html', 'report.html', 'presentation.html',
  'traffic/network.json', 'traffic/provenance.json', 'traffic/summary.csv',
  'benchmarks/benchmark_summary.csv', 'benchmarks/timing_trials.csv', 'benchmarks/mpi_rank_load.csv',
  ...['normal', 'peak', 'closure'].flatMap(scenario =>
    ['fixed_original', 'fixed_reroute', 'adaptive_reroute'].map(strategy => `traffic/${scenario}__${strategy}.json`)),
]

// Verify the entire set before publishing any member to the dashboard.
const buffers = await Promise.all(files.map(async name => {
  const content = await readFile(join(source, name))
  const digest = createHash('sha256').update(content).digest('hex')
  if (digest !== manifest.sha256[name]) throw new Error(`Results checksum mismatch: ${name}`)
  return content
}))
for (const [index, name] of files.entries()) {
  const path = join(destination, name)
  await mkdir(dirname(path), { recursive: true })
  await writeFile(path, buffers[index])
}
await copyFile(join(source, 'manifest.json'), join(destination, 'manifest.json'))
console.log(`Loaded ${files.length} verified files from ${source}`)
