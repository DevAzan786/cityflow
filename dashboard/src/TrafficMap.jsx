import React, { useEffect, useMemo, useRef, useState } from 'react'
import { ChevronFirst, ChevronLast, Crosshair, Layers3, Minus, Navigation, Pause, Play, Plus } from 'lucide-react'
import { clock, fmt } from './data'

const initialLayers = { vehicles: true, queues: true, signals: true, route: true }
const colors = { road: '#56666f', lane: '#303f4a', queue: '#f6b55d', vehicle: '#6ceac2', signal: '#82aafa', closure: '#ff6c76', route: '#bb9bf6' }
const fit = { zoom: 1, x: 0, y: 0 }

function roadIndex(network) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity
  const roads = network.edges.map(road => {
    const segments = road.shape.slice(1).map(([x, y], index) => {
      const [a, b] = road.shape[index]
      return Math.hypot(x - a, y - b)
    })
    for (const [x, y] of road.shape) {
      minX = Math.min(minX, x); maxX = Math.max(maxX, x)
      minY = Math.min(minY, y); maxY = Math.max(maxY, y)
    }
    return { ...road, segments, length: segments.reduce((sum, length) => sum + length, 0) }
  })
  return { roads, minX, minY, maxX, maxY }
}

function vehiclePoint(road, cell) {
  let remaining = road.length * ((cell + 0.5) / road.slots)
  for (const [index, length] of road.segments.entries()) {
    if (length > 0 && remaining <= length) {
      const [x, y] = road.shape[index]
      const [a, b] = road.shape[index + 1]
      const fraction = remaining / length
      return [x + (a - x) * fraction, y + (b - y) * fraction]
    }
    remaining -= length
  }
  return road.shape.at(-1)
}

function segmentDistance(px, py, x, y, a, b) {
  const length = (a - x) ** 2 + (b - y) ** 2
  const t = length ? Math.max(0, Math.min(1, ((px - x) * (a - x) + (py - y) * (b - y)) / length)) : 0
  return Math.hypot(px - x - (a - x) * t, py - y - (b - y) * t)
}

export default function TrafficMap({ network, replay, index, setIndex, selectedRoute, selectedRoad, setSelectedRoad, selectedSignal }) {
  const canvas = useRef(null)
  const transform = useRef(null)
  const pointer = useRef(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  const [view, setView] = useState(fit)
  const [layers, setLayers] = useState(initialLayers)
  const [layerMenu, setLayerMenu] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const geography = useMemo(() => roadIndex(network), [network])
  const frame = replay.trace[index]
  const last = replay.trace.length - 1
  const routeAtFrame = replay.routes.find(route => route.tick === frame.tick && route.status === 'rerouted')
  const route = selectedRoute || routeAtFrame

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setSize({ width, height })
    })
    observer.observe(canvas.current)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    if (!playing) return
    if (index >= last) {
      setPlaying(false)
      return
    }
    const timeout = setTimeout(() => setIndex(index + 1), 650 / speed)
    return () => clearTimeout(timeout)
  }, [playing, index, last, speed, setIndex])

  useEffect(() => {
    const { width, height } = size
    if (!width || !height) return
    const { roads, minX, minY, maxX, maxY } = geography
    const surface = canvas.current
    const ratio = window.devicePixelRatio || 1
    surface.width = width * ratio
    surface.height = height * ratio
    const ctx = surface.getContext('2d')
    ctx.scale(ratio, ratio)
    const scale = Math.min((width - 45) / (maxX - minX), (height - 30) / (maxY - minY)) * view.zoom * 1.16
    const project = ([x, y]) => [
      (x - (minX + maxX) / 2) * scale + width / 2 + view.x,
      ((minY + maxY) / 2 - y) * scale + height / 2 + view.y + 6,
    ]
    transform.current = project
    ctx.lineJoin = 'round'
    ctx.lineCap = 'round'
    const drawRoads = (indices, color, weight) => {
      ctx.strokeStyle = color
      ctx.lineWidth = weight
      ctx.beginPath()
      for (const road of indices) {
        const points = road.shape
        ctx.moveTo(...project(points[0]))
        for (const point of points.slice(1)) ctx.lineTo(...project(point))
      }
      ctx.stroke()
    }
    drawRoads(roads, colors.lane, 0.65)
    drawRoads(roads.filter(road => road.slots >= 3), colors.road, 1)
    if (layers.queues) {
      drawRoads(roads.filter((_, i) => frame.queues[i] === 1), '#aa8052', 1.8)
      drawRoads(roads.filter((_, i) => frame.queues[i] >= 2), colors.queue, 2.3)
    }
    if (layers.route && route?.new_path?.length) {
      drawRoads(route.new_path.map(i => roads[i]), '#55436d', 5.5)
      drawRoads(route.new_path.map(i => roads[i]), colors.route, 2.4)
    }
    if (selectedRoad !== null) drawRoads([roads[selectedRoad]], '#f4faff', 3.5)
    drawRoads(frame.closed.map(i => roads[i]), '#6d384b', 7)
    drawRoads(frame.closed.map(i => roads[i]), colors.closure, 3)
    if (layers.signals) {
      ctx.fillStyle = colors.signal
      for (const node of network.nodes) {
        if (!node.signal) continue
        const [x, y] = project([node.x, node.y])
        ctx.fillRect(x - 1.4, y - 1.4, 2.8, 2.8)
      }
    }
    if (layers.vehicles) {
      ctx.fillStyle = colors.vehicle
      ctx.beginPath()
      for (const [, edge, cell] of frame.vehicles) {
        const [x, y] = project(vehiclePoint(roads[edge], cell))
        ctx.moveTo(x + 1.8, y)
        ctx.arc(x, y, 1.8, 0, Math.PI * 2)
      }
      ctx.fill()
    }
    if (selectedSignal !== null) {
      const { x, y } = network.nodes[selectedSignal]
      const [px, py] = project([x, y])
      ctx.strokeStyle = '#a6d4ff'
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.arc(px, py, 8, 0, Math.PI * 2)
      ctx.stroke()
    }
  }, [size, geography, network, frame, route, layers, view, selectedRoad, selectedSignal])

  function zoom(amount) {
    setView(current => ({ ...current, zoom: Math.max(0.65, Math.min(6, current.zoom * amount)) }))
  }

  function handlePointerDown(event) {
    canvas.current.setPointerCapture(event.pointerId)
    pointer.current = { x: event.clientX, y: event.clientY, view, moved: false }
  }

  function handlePointerMove(event) {
    if (!pointer.current) return
    const { x, y, view: origin } = pointer.current
    const dx = event.clientX - x, dy = event.clientY - y
    if (Math.hypot(dx, dy) > 4) pointer.current.moved = true
    if (pointer.current.moved) setView({ ...origin, x: origin.x + dx, y: origin.y + dy })
  }

  function handlePointerUp(event) {
    const click = pointer.current && !pointer.current.moved
    pointer.current = null
    if (!click || !transform.current) return
    const rect = canvas.current.getBoundingClientRect()
    const x = event.clientX - rect.left, y = event.clientY - rect.top
    let distance = 8, hit = null
    const project = transform.current
    geography.roads.forEach((road, roadId) => {
      let [a, b] = project(road.shape[0])
      for (const point of road.shape.slice(1)) {
        const [c, d] = project(point)
        const next = segmentDistance(x, y, a, b, c, d)
        if (next < distance) { distance = next; hit = roadId }
        a = c; b = d
      }
    })
    setSelectedRoad(hit)
  }

  function togglePlay() {
    if (!playing && index === last) setIndex(0)
    setPlaying(!playing)
  }

  return <section className="panel map-panel">
    <header className="panel-heading">
      <div><h2>Network replay</h2><p>Islamabad road network</p></div>
      <div className="layer-control">
        <button className="button compact" onClick={() => setLayerMenu(!layerMenu)} aria-expanded={layerMenu}><Layers3 size={16} /> Layers</button>
        {layerMenu && <div className="layer-menu">{Object.entries(layers).map(([name, checked]) =>
          <label key={name}><input type="checkbox" checked={checked} onChange={event => setLayers({ ...layers, [name]: event.target.checked })} />{name === 'route' ? 'Detour' : name}</label>
        )}</div>}
      </div>
    </header>
    <div className="map-stage">
      <canvas aria-label="Islamabad traffic map. Drag to pan and click a road to inspect it." ref={canvas}
        onPointerDown={handlePointerDown} onPointerMove={handlePointerMove} onPointerUp={handlePointerUp}
        onPointerCancel={() => { pointer.current = null }} />
      <div className="map-label"><Navigation size={13} /> ISLAMABAD, PK</div>
      <div className="zoom-controls">
        <button onClick={() => zoom(1.25)} aria-label="Zoom in" title="Zoom in"><Plus size={17} /></button>
        <button onClick={() => zoom(0.8)} aria-label="Zoom out" title="Zoom out"><Minus size={17} /></button>
        <button onClick={() => setView(fit)} aria-label="Reset map view" title="Reset map view"><Crosshair size={17} /></button>
      </div>
      <div className="map-legend">
        {['vehicle', 'queue', 'closure', 'route', 'signal'].map((kind, i) => <span key={kind}>
          <i style={{ background: colors[kind] }} />{['Vehicle', 'Queue', 'Closure', 'Detour', 'Signal'][i]}
        </span>)}
      </div>
      <a className="map-credit" href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">© OpenStreetMap</a>
    </div>
    <div className="replay-controls">
      <button className="icon-button step" aria-label="Previous frame" disabled={!index} onClick={() => setIndex(index - 1)}><ChevronFirst size={17} /></button>
      <button className="play-button" aria-label={playing ? 'Pause replay' : 'Play replay'} onClick={togglePlay}>{playing ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" />}</button>
      <button className="icon-button step" aria-label="Next frame" disabled={index === last} onClick={() => setIndex(index + 1)}><ChevronLast size={17} /></button>
      <output className="time-readout">{clock(frame.tick)} <span>/ {clock(replay.trace[last].tick)}</span></output>
      <input className="timeline" aria-label="Replay timeline" type="range" min="0" max={last} value={index}
        style={{ '--range': `${index / Math.max(1, last) * 100}%` }} onChange={event => setIndex(Number(event.target.value))} />
      <select aria-label="Playback speed" value={speed} onChange={event => setSpeed(Number(event.target.value))}>
        {[0.5, 1, 2, 4].map(rate => <option key={rate} value={rate}>{rate}×</option>)}
      </select>
    </div>
    <div className="map-status">
      <span><i className="status-dot" />{fmt(frame.active)} on network</span>
      <span>{fmt(frame.completed)} completed</span>
      <span>{frame.closed.length} closed {frame.closed.length === 1 ? 'road' : 'roads'}</span>
      {selectedRoad !== null && <span className="road-status">Road {network.edges[selectedRoad].id} · {frame.load[selectedRoad]} vehicles · {frame.queues[selectedRoad]} queued</span>}
    </div>
  </section>
}
