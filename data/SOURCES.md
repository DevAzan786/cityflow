# Data sources

## Islamabad

The bundled extract uses OpenStreetMap coordinates `west=73.055, south=33.713, east=73.088, north=33.736`. The original map extract, generated SUMO network and generated route XML files are gzip-compressed in `islamabad/`. The notebook embeds the prepared JSON graph and demand files for replay. The `provenance.json` file records the extract digest, bounds, SUMO version, seed, scenario sizes and closed edge ID.

Road geometry and network data © OpenStreetMap contributors, made available under the Open Data Commons Open Database License (ODbL) 1.0. Preserve this attribution and the license information when redistributing derived road data. [OpenStreetMap copyright](https://www.openstreetmap.org/copyright) · [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)

Passenger vehicle demand comes from Eclipse SUMO `randomTrips.py`. The peak and closure runs share that generated demand. [Eclipse SUMO documentation](https://eclipse.dev/sumo/docs/)

Regenerate from the exact bundled extract with the SUMO version in the provenance file. Use a separate output directory to compare regenerated files with the originals.

```sh
python -m pip install eclipse-sumo==1.29.0
python scripts/prepare_sumo_scenario.py --osm data/islamabad/islamabad.osm.xml.gz --output build/regenerated-islamabad
```

SUMO XML headers may contain the generation time and scratch paths. The road and trip JSON is the runtime input.

## Synthetic grid

`tiny/` is a seeded five-by-five network created by `cityflow.scenario.grid_fixture`. The benchmark suite generates larger seeded grids independently of the map demo. The small grid works with all run profiles.
