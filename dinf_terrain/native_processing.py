"""Processing algorithm for independent D-infinity terrain routing."""

import math
from pathlib import Path
import tempfile

import numpy as np
from osgeo import gdal
from qgis.core import (
    QgsProcessingAlgorithm, QgsProcessingException, QgsProcessingOutputRasterLayer,
    QgsProcessingParameterBoolean, QgsProcessingParameterFolderDestination,
    QgsProcessingParameterRasterLayer,
)

from .dem_quality import affine, area_m2, open_raster, out_grid, pixels
from .dinf_native import conditioned_flow, contributing_area
from .network import check_cancel
from .routing_tools import write


class NativeDInfinity(QgsProcessingAlgorithm):
    LIMIT = 2_000_000
    OUTPUTS = (
        ("FILLED", "Conditioned DEM", "conditioned_dem_m.tif", "m"),
        ("ANGLE", "D∞ direction", "native_dinf_angle_rad.tif", "rad"),
        ("SLOPE", "D∞ slope", "native_dinf_slope_ratio.tif", "m/m"),
        ("AREA", "In-domain contributing area", "native_dinf_area_m2.tif", "m2"),
    )

    def name(self):
        return "native_flow_and_area"

    def displayName(self):
        return "Native D∞ flow direction and contributing area"

    def group(self):
        return "Paper methods"

    def groupId(self):
        return "paper_methods"

    def shortHelpString(self):
        return (
            "Calculate D∞ direction and slope without TauDEM. Use a north-up, single-band DEM "
            "in a projected metre CRS, with elevations in metres. Optional Priority-Flood fills "
            "depressions. Flat cells with an outlet drain along equal-elevation steps with zero "
            "physical slope. Boundary and NoData-adjacent cells terminate flow. Area is total "
            "planar area in m² contributed from inside the grid. No edge-contamination correction "
            "is applied. This in-memory tool supports at most 2,000,000 cells."
        )

    def createInstance(self):
        return type(self)()

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer("DEM", "Local DEM with elevations in metres"))
        self.addParameter(QgsProcessingParameterBoolean("FILL", "Fill depressions", defaultValue=True))
        self.addParameter(QgsProcessingParameterFolderDestination("FOLDER", "New output folder"))
        for key, label, _, _ in self.OUTPUTS:
            self.addOutput(QgsProcessingOutputRasterLayer(key, label))

    def processAlgorithm(self, parameters, context, feedback):
        source = open_raster(self.parameterAsRasterLayer(parameters, "DEM", context))
        transform = affine(source)
        if (area_m2(source) is None or not transform or not all(map(math.isfinite, transform))
                or transform[2] or transform[4] or transform[1] <= 0 or transform[5] >= 0):
            raise QgsProcessingException("Use a north-up DEM in a projected CRS with metre units.")
        width, height = source.RasterXSize, source.RasterYSize
        if min(width, height) < 3 or width * height > self.LIMIT:
            raise QgsProcessingException("Use at least 3 × 3 and no more than 2,000,000 cells.")
        dest = Path(self.parameterAsString(parameters, "FOLDER", context)).absolute()
        if dest.exists():
            raise QgsProcessingException("Choose a new output folder.")
        check_cancel(feedback)
        window = (0, 0, width, height)
        elevations, valid, _, _ = pixels(source.GetRasterBand(1), window)
        if not np.any(valid):
            raise QgsProcessingException("The input has no valid elevations.")
        dx, dy = transform[1], -transform[5]
        dem = np.where(valid, elevations, np.nan)
        feedback.pushInfo("Conditioning elevation and calculating flow direction")
        try:
            filled, direction, slope, ranks = conditioned_flow(
                dem, dx, dy, fill=self.parameterAsBool(parameters, "FILL", context)
            )
            check_cancel(feedback)
            feedback.setProgress(50)
            feedback.pushInfo("Accumulating contributing area from inside the DEM")
            area = contributing_area(filled, direction, dx, dy, flat_rank=ranks)
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc
        check_cancel(feedback)
        feedback.setProgress(80)

        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".dinf-native-", dir=dest.parent) as temp:
            staging = Path(temp) / "outputs"
            staging.mkdir()
            for (key, label, filename, unit), array in zip(self.OUTPUTS, (filled, direction, slope, area)):
                check_cancel(feedback)
                output = out_grid(staging / filename, source, gdal.GDT_Float64, np.nan)
                band = output.GetRasterBand(1)
                band.SetUnitType(unit)
                band.SetDescription(label)
                write(band, array, window)
                output.FlushCache()
                band = output = None
            check_cancel(feedback)
            try:
                staging.rename(dest)
            except OSError as exc:
                raise QgsProcessingException(f"Could not publish output folder: {exc}") from exc
        feedback.setProgress(100)
        return {"FOLDER": str(dest), **{key: str(dest / filename) for key, _, filename, _ in self.OUTPUTS}}
