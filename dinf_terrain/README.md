# D∞ Terrain Workbench 0.3.0 development build

Install this ZIP in QGIS 3.44 and open **Processing Toolbox → D∞ Terrain Workbench → Paper methods → Native D∞ flow direction and contributing area**.

Extract `examples/spillway.asc` and its matching `.prj` file to a folder. Load the raster, leave **Fill depressions** enabled, and choose a new output folder. The centre pixel rises from 1 to 4 metres. The right-side outlet at row 3, column 5 receives 9,000 m² including its own cell.

The native tool accepts a local north-up, single-band DEM in a projected CRS with metre units, with elevations in metres and at most 2,000,000 cells. It outputs conditioned elevation (m), direction (radians counterclockwise from east), physical slope (m/m), and contributing area (m²). It uses Priority-Flood when requested. Equal-elevation routing uses a shortest-step path to an outlet and retains a zero physical slope. Clipped edges and cells next to NoData terminate flow. Contributing area counts only area supplied by the input grid.

The existing TauDEM-backed tool remains available as a separate Processing entry for the TauDEM specific catchment area and edge-contamination workflow. The native output uses planar square metres. Flat routing and boundaries can give different downstream results.

See the [source repository](https://github.com/Duixiansheng/dinf-terrain-qgis) for verification and method details.
