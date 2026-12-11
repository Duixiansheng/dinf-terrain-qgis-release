"""Processing provider for native and TauDEM-backed terrain analysis."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import math

from osgeo import gdal, osr
from qgis.core import (
    QgsApplication, QgsProcessingAlgorithm, QgsProcessingException,
    QgsProcessingParameterBoolean, QgsProcessingParameterFolderDestination,
    QgsProcessingParameterRasterLayer, QgsProcessingParameterString,
    QgsProcessingOutputRasterLayer, QgsProcessingOutputFolder, QgsProcessingProvider,
)


def check_dem(path):
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None or ds.RasterCount != 1 or min(ds.RasterXSize, ds.RasterYSize) < 3:
        raise QgsProcessingException("Use one DEM band with at least 3 × 3 pixels.")
    g = ds.GetGeoTransform(can_return_null=True)
    if (not g or not all(map(math.isfinite, g)) or g[2] or g[4] or g[1] <= 0
            or g[5] >= 0 or not math.isclose(g[1], -g[5], rel_tol=1e-9)):
        raise QgsProcessingException("Use a north-up DEM with square pixels; reproject or align it first.")
    sr = ds.GetSpatialRef()
    if sr is None or not sr.IsProjected() or not math.isclose(sr.GetLinearUnits(), 1.0):
        raise QgsProcessingException("Use a projected CRS in metres. DEM elevations must also be in metres.")
    return ds, sr, g


def executable(folder, name):
    if not folder.is_absolute():
        raise QgsProcessingException("TauDEM executable folder must be an absolute path.")
    candidate = folder / (name + (".exe" if os.name == "nt" else ""))
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise QgsProcessingException(f"Required TauDEM executable is unavailable: {candidate.name}")
    return candidate


def run(args, scratch, feedback, timeout=1800):
    with tempfile.TemporaryFile() as logfile:
        try:
            with subprocess.Popen([str(a) for a in args], cwd=scratch, stdin=subprocess.DEVNULL,
                                  stdout=logfile, stderr=subprocess.STDOUT, shell=False) as proc:
                deadline = time.monotonic() + timeout
                while proc.poll() is None:
                    if feedback.isCanceled() or time.monotonic() >= deadline:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        raise QgsProcessingException("TauDEM canceled or exceeded its 30-minute stage limit.")
                    time.sleep(0.08)
                if proc.returncode:
                    logfile.seek(max(0, logfile.tell() - 6000))
                    msg = logfile.read().decode("utf-8", "replace")
                    raise QgsProcessingException(f"{args[0].name} exited {proc.returncode}: {msg}")
        except OSError as exc:
            raise QgsProcessingException(f"Could not start TauDEM: {exc}") from exc


class DInfinity(QgsProcessingAlgorithm):
    def name(self):
        return "flow_and_area"

    def displayName(self):
        return "D∞ flow direction and contributing area (Tarboton, 1997)"

    def group(self):
        return "Paper methods"

    def groupId(self):
        return "paper_methods"

    def shortHelpString(self):
        return ("Runs TauDEM PitRemove (optional), DinfFlowDir and AreaDinf. "
                "Input is a square-cell north-up GeoTIFF, horizontal and vertical units in metres. "
                "Output angle: radians anticlockwise from east; slope: m/m; specific catchment area: metres. "
                "Edge contamination is checked by default. Output folder must be new or empty.")

    def createInstance(self):
        return DInfinity()

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer("DEM", "DEM (local GeoTIFF, metres)"))
        self.addParameter(QgsProcessingParameterString("BIN", "Absolute folder containing the TauDEM executables"))
        self.addParameter(QgsProcessingParameterBoolean("FILL", "Fill depressions before routing", defaultValue=True))
        self.addParameter(QgsProcessingParameterBoolean("EDGES", "Check edge contamination", defaultValue=True))
        self.addParameter(QgsProcessingParameterFolderDestination("FOLDER", "New or empty output folder"))
        for k, n in (("ANGLE", "D∞ angle"), ("SLOPE", "D∞ slope"), ("AREA", "Specific catchment area")):
            self.addOutput(QgsProcessingOutputRasterLayer(k, n))

    def processAlgorithm(self, parameters, context, feedback):
        layer = self.parameterAsRasterLayer(parameters, "DEM", context)
        path = Path(layer.source()) if layer else None
        if path is None or not path.is_file() or path.suffix.lower() not in (".tif", ".tiff"):
            raise QgsProcessingException("Select a local GeoTIFF DEM, not a virtual or web layer.")
        ds, sr, geo = check_dem(path)
        size = ds.RasterXSize, ds.RasterYSize
        del ds
        dest = Path(self.parameterAsString(parameters, "FOLDER", context)).absolute()
        if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
            raise QgsProcessingException("Output folder must be new or empty; existing files will not be overwritten.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        bindir = Path(self.parameterAsString(parameters, "BIN", context))
        fill = self.parameterAsBool(parameters, "FILL", context)
        direction, area = (executable(bindir, n) for n in ("dinfflowdir", "areadinf"))
        pit = executable(bindir, "pitremove") if fill else None
        names = {"ANGLE": "dinf_angle_rad.tif", "SLOPE": "dinf_slope_ratio.tif", "AREA": "dinf_specific_area_m.tif"}
        with tempfile.TemporaryDirectory(prefix=".dinf-", dir=dest.parent) as tmp:
            root = Path(tmp)
            # Stage only one-band elevation pixels, CRS, affine and NoData in a local ASCII filename.
            dem = root / "dem.tif"
            staged = gdal.Translate(str(dem), str(path))
            if staged is None:
                raise QgsProcessingException("DEM could not be staged.")
            del staged
            angle, slope, sca = [root / names[n] for n in ("ANGLE", "SLOPE", "AREA")]
            filled = root / "filled.tif"
            if pit:
                feedback.pushInfo("TauDEM PitRemove")
                run([pit, "-z", dem, "-fel", filled], root, feedback)
            feedback.setProgress(28)
            feedback.pushInfo("TauDEM DinfFlowDir")
            run([direction, "-fel", filled if pit else dem, "-ang", angle, "-slp", slope], root, feedback)
            feedback.setProgress(60)
            feedback.pushInfo("TauDEM AreaDinf")
            args = [area, "-ang", angle, "-sca", sca]
            if not self.parameterAsBool(parameters, "EDGES", context):
                args += ["-nc"]
            run(args, root, feedback)
            for p in (angle, slope, sca):
                image, image_sr, transform = check_dem(p)
                if ((image.RasterXSize, image.RasterYSize) != size
                        or not image_sr.IsSame(sr)
                        or not all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8)
                                   for a, b in zip(transform, geo))):
                    raise QgsProcessingException(f"TauDEM returned a misaligned raster: {p.name}")
            if feedback.isCanceled():
                raise QgsProcessingException("Canceled before output publication.")
            ready = root / "verified"
            ready.mkdir()
            for p in (angle, slope, sca):
                shutil.move(p, ready / p.name)
            try:
                ready.rename(dest)
            except OSError as exc:
                raise QgsProcessingException(f"Could not publish results without overwriting files: {exc}") from exc
        feedback.setProgress(100)
        return {"FOLDER": str(dest), **{k: str(dest / n) for k, n in names.items()}}


class DinfProvider(QgsProcessingProvider):
    def id(self):
        return "dinfterrain"

    def name(self):
        return "D∞ Terrain Workbench"

    def loadAlgorithms(self):
        self.addAlgorithm(DInfinity())
        from .native_processing import NativeDInfinity
        self.addAlgorithm(NativeDInfinity())
        from .dem_quality import DemAudit, FillReport, NormalizeNoData
        from .routing_tools import ConvertDirection, ReceiverFractions, CatchmentUnits
        from .spatial_views import Arrows, EdgeCompare, Profile
        from .network import DownInfluence, ExpectedDistance, LongestUpstream, SnapOutlets, UpFraction, WeightedAccum
        from .summary_tools import BasinSummary, ChannelMask, StreamHeads, Wetness
        from .batch import Batch
        for algorithm in (DemAudit, FillReport, NormalizeNoData,
                          ConvertDirection, ReceiverFractions, CatchmentUnits,
                          EdgeCompare, Profile, Arrows, SnapOutlets, UpFraction, DownInfluence,
                          LongestUpstream, ExpectedDistance, WeightedAccum, ChannelMask, Wetness,
                          StreamHeads, BasinSummary, Batch):
            self.addAlgorithm(algorithm())


class DinfPlugin:
    def __init__(self, iface):
        self.provider = DinfProvider()

    def initGui(self):
        QgsApplication.processingRegistry().addProvider(self.provider)

    def unload(self):
        QgsApplication.processingRegistry().removeProvider(self.provider)
