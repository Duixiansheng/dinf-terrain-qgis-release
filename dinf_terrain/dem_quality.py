"""Out-of-core DEM inspection, NoData normalization and fill differencing."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from osgeo import gdal
from qgis.core import (
    QgsProcessingAlgorithm, QgsProcessingException, QgsProcessingOutputNumber,
    QgsProcessingParameterFileDestination, QgsProcessingParameterNumber,
    QgsProcessingParameterRasterDestination, QgsProcessingParameterRasterLayer,
)


def open_raster(layer):
    if not layer or not Path(layer.source()).is_file():
        raise QgsProcessingException("Choose a local raster file.")
    ds = gdal.Open(layer.source(), gdal.GA_ReadOnly)
    if ds is None or ds.RasterCount != 1 or gdal.DataTypeIsComplex(ds.GetRasterBand(1).DataType):
        raise QgsProcessingException("A single real-valued raster band is required.")
    return ds


def mask_name(band):
    flags = band.GetMaskFlags()
    topics = [(gdal.GMF_ALL_VALID, "all_valid"), (gdal.GMF_NODATA, "nodata"),
              (gdal.GMF_PER_DATASET, "per_dataset"), (gdal.GMF_ALPHA, "alpha")]
    return "|".join(label for flag, label in topics if flags & flag) or "explicit_per_band"


def affine(ds):
    return ds.GetGeoTransform(can_return_null=True)


def area_m2(ds):
    g = affine(ds)
    sr = ds.GetSpatialRef()
    if not g or sr is None or not sr.IsProjected() or not math.isclose(sr.GetLinearUnits(), 1, rel_tol=1e-10):
        return None
    a = abs(g[1] * g[5] - g[2] * g[4])
    return a if math.isfinite(a) and a > 0 else None


def windows(ds, feedback):
    nx, ny = ds.RasterXSize, ds.RasterYSize
    for y in range(0, ny, 512):
        for x in range(0, nx, 512):
            if feedback.isCanceled():
                raise QgsProcessingException("Canceled before publishing outputs.")
            yield x, y, min(512, nx-x), min(512, ny-y)
        feedback.setProgress(90 * min(1, (y+512)/ny))


def pixels(band, win):
    raw = band.ReadAsArray(*win)
    if raw is None:
        raise QgsProcessingException("Could not read source pixels.")
    finite = np.isfinite(raw)
    sentinel = band.GetNoDataValue()
    mask = band.GetMaskBand().ReadAsArray(*win)
    if mask is None:
        raise QgsProcessingException("Could not read the source mask.")
    valid = finite & (mask != 0)
    if sentinel is not None and math.isfinite(sentinel):
        valid &= raw != sentinel
    scale = band.GetScale()
    offset = band.GetOffset()
    with np.errstate(over="ignore", invalid="ignore"):
        physical = raw.astype(np.float64) * (1 if scale is None else scale) + (0 if offset is None else offset)
    conversion_bad = valid & ~np.isfinite(physical)
    valid &= ~conversion_bad
    return physical, valid, int((~finite).sum()), int(conversion_bad.sum())


@contextmanager
def destination(path, suffix):
    target = Path(path).absolute()
    if target.exists() or not target.name.lower().endswith(suffix):
        raise QgsProcessingException(f"Choose a new {suffix} file; existing files are not overwritten.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".dinf-prep-") as tmp:
        temp = Path(tmp) / target.name
        yield temp
        try:
            os.link(temp, target)
        except OSError as err:
            raise QgsProcessingException(f"Cannot publish output without overwriting: {err}") from err


def out_grid(temp, ds, typ, sentinel):
    result = gdal.GetDriverByName("GTiff").Create(
        str(temp), ds.RasterXSize, ds.RasterYSize, 1, typ,
        options=["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER"])
    if result is None:
        raise QgsProcessingException("Could not create output GeoTIFF.")
    if affine(ds) is not None:
        result.SetGeoTransform(affine(ds))
    if ds.GetSpatialRef() is not None:
        result.SetSpatialRef(ds.GetSpatialRef())
    result.GetRasterBand(1).SetNoDataValue(sentinel)
    return result


class Prep(QgsProcessingAlgorithm):
    def group(self):
        return "DEM preparation and quality"

    def groupId(self):
        return "dem_preparation"

    def createInstance(self):
        return type(self)()

    def add_raster(self, key, label):
        self.addParameter(QgsProcessingParameterRasterLayer(key, label))

    def load(self, params, key, ctx):
        return open_raster(self.parameterAsRasterLayer(params, key, ctx))


class DemAudit(Prep):
    def name(self):
        return "dem_audit"

    def displayName(self):
        return "DEM quality audit"

    def shortHelpString(self):
        return "Report valid pixels, raw NoData/masks, scaling, physical elevation range and grid constraints without modifying the DEM."

    def initAlgorithm(self, config=None):
        self.add_raster("DEM", "DEM to inspect")
        self.addParameter(QgsProcessingParameterFileDestination("REPORT", "Audit report (JSON)", "JSON (*.json)"))

    def processAlgorithm(self, parameters, context, feedback):
        ds = self.load(parameters, "DEM", context)
        b, g, sr = ds.GetRasterBand(1), affine(ds), ds.GetSpatialRef()
        v = raw_nonfinite = scaled_nonfinite = 0
        low, high = math.inf, -math.inf
        for win in windows(ds, feedback):
            a, good, nonfinite, bad_scale = pixels(b, win)
            n = int(good.sum())
            v += n
            raw_nonfinite += nonfinite
            scaled_nonfinite += bad_scale
            if n:
                z = a[good]
                low, high = min(low, float(z.min())), max(high, float(z.max()))
        nd=b.GetNoDataValue()
        if nd is not None and not math.isfinite(nd):
            nd = str(nd)
        total = ds.RasterXSize * ds.RasterYSize
        north_up = bool(g and not (g[2] or g[4]) and g[1]>0 and g[5]<0)
        square = bool(north_up and math.isclose(g[1], -g[5], rel_tol=1e-9))
        issues=[]
        if not square:
            issues.append("reproject/align to a north-up square grid")
        if area_m2(ds) is None:
            issues.append("projected metre CRS required for metre-area calculations")
        if mask_name(b) not in {"all_valid", "nodata"} or raw_nonfinite or scaled_nonfinite:
            issues.append("normalize mask and non-finite cells")
        if (b.GetScale() not in (None, 1.0) or b.GetOffset() not in (None, 0.0)):
            issues.append("bake elevation scale/offset into values")
        if not v:
            issues.append("no valid cells")
        unit=b.GetUnitType() or None
        if not unit:
            issues.append("vertical unit is not encoded; confirm metres")
        out={"width":ds.RasterXSize,"height":ds.RasterYSize,"dtype":gdal.GetDataTypeName(b.DataType),
             "crs_authority": f"{sr.GetAuthorityName(None)}:{sr.GetAuthorityCode(None)}" if sr and sr.GetAuthorityCode(None) else None,
             "geotransform":g,"north_up":north_up,"square_cells":square,"cell_area_m2":area_m2(ds),
             "elevation_unit":unit,"nodata":nd,"mask":mask_name(b),"scale":b.GetScale(),"offset":b.GetOffset(),
             "valid":v,"invalid":total-v,"valid_fraction":v/total,"raw_nonfinite":raw_nonfinite,
             "scaled_nonfinite":scaled_nonfinite,"elevation_min":low if v else None,"elevation_max":high if v else None,
             "issues":issues}
        path=self.parameterAsFileOutput(parameters,"REPORT",context)
        with destination(path,".json") as tmp:
            tmp.write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
        feedback.setProgress(100)
        return {"REPORT": path}


class NormalizeNoData(Prep):
    def name(self):
        return "normalize_nodata"

    def displayName(self):
        return "Normalize DEM NoData and bake elevation scaling"

    def shortHelpString(self):
        return "Write a Float32 GeoTIFF with its mask, original NoData and non-finite cells collapsed into a finite sentinel. Applies scale/offset, never changes the CRS or units."

    def initAlgorithm(self, config=None):
        self.add_raster("DEM", "Original DEM")
        self.addParameter(QgsProcessingParameterNumber("SENTINEL", "Output NoData sentinel",
                          QgsProcessingParameterNumber.Double, -9999))
        self.addParameter(QgsProcessingParameterRasterDestination("NORMALIZED", "New normalized GeoTIFF"))
        self.addOutput(QgsProcessingOutputNumber("VALID", "Valid cells written"))

    def processAlgorithm(self, parameters, context, feedback):
        ds=self.load(parameters,"DEM",context)
        b=ds.GetRasterBand(1)
        raw_nd = self.parameterAsDouble(parameters,"SENTINEL",context)
        if not math.isfinite(raw_nd) or abs(raw_nd) > np.finfo(np.float32).max:
            raise QgsProcessingException("NoData sentinel must be finite as Float32.")
        nd=float(np.float32(raw_nd))
        path=self.parameterAsOutputLayer(parameters,"NORMALIZED",context)
        count=0
        with destination(path,".tif") as tmp:
            result = out_grid(tmp,ds,gdal.GDT_Float32,nd)
            ob=result.GetRasterBand(1)
            if b.GetUnitType():
                ob.SetUnitType(b.GetUnitType())
            try:
                for win in windows(ds,feedback):
                    v, good, _, overflow = pixels(b,win)
                    if overflow or np.any(np.abs(v[good])>np.finfo(np.float32).max):
                        raise QgsProcessingException("Scaled elevation cannot be represented in Float32.")
                    z=np.full(v.shape,nd,dtype=np.float32)
                    z[good]=v[good].astype(np.float32)
                    if (z[good]==nd).any():
                        raise QgsProcessingException("NoData sentinel collides with a valid Float32 elevation.")
                    if ob.WriteArray(z,win[0],win[1])!=gdal.CE_None:
                        raise QgsProcessingException("Could not write normalized GeoTIFF.")
                    count+=int(good.sum())
                if not count:
                    raise QgsProcessingException("Input does not contain valid elevations.")
                result.FlushCache()
            finally:
                ob=None
                result=None
        feedback.setProgress(100)
        return {"NORMALIZED":path,"VALID":count}


class FillReport(Prep):
    def name(self):
        return "fill_report"

    def displayName(self):
        return "Depression filling depth and volume report"

    def shortHelpString(self):
        return "Compare co-registered original and pit-filled DEMs in metres. Outputs depth. Coverage differences are rejected; the change tolerance is used to exclude negligible changes."

    def initAlgorithm(self, config=None):
        self.add_raster("ORIGINAL", "Original DEM (metres)")
        self.add_raster("FILLED", "Pit-filled DEM (metres)")
        self.addParameter(QgsProcessingParameterNumber("TOL", "Elevation tolerance (m)",
                          QgsProcessingParameterNumber.Double, 1e-6, minValue=0))
        self.addParameter(QgsProcessingParameterRasterDestination("DEPTH","New fill-depth GeoTIFF"))
        for k,n in (("COUNT","Affected cells"),("AREA_M2","Affected area (m²)"),("VOLUME_M3","Fill volume (m³)"),
                    ("MAX_M","Maximum fill depth (m)"),("FRACTION","Fraction of valid cells affected")):
            self.addOutput(QgsProcessingOutputNumber(k,n))

    def processAlgorithm(self, parameters, context, feedback):
        ds, filled=(self.load(parameters,k,context) for k in ("ORIGINAL","FILLED"))
        s0,s1=ds.GetSpatialRef(),filled.GetSpatialRef()
        g0,g1=affine(ds),affine(filled)
        size=lambda d:(d.RasterXSize,d.RasterYSize)
        if (not s0 or not s1 or not s0.IsSame(s1) or not g0 or not g1
                or any(not math.isclose(a,b,abs_tol=1e-8,rel_tol=0) for a,b in zip(g0,g1))
                or size(ds)!=size(filled)):
            raise QgsProcessingException("Original and filled DEMs must have the same CRS, affine and dimensions.")
        ca=area_m2(ds)
        bands=[d.GetRasterBand(1) for d in (ds,filled)]
        allowed={"","m","meter","meters","metre","metres"}
        if ca is None or any((b.GetUnitType() or "").strip().lower() not in allowed for b in bands):
            raise QgsProcessingException("Volume requires horizontal and vertical units of metres.")
        tol=self.parameterAsDouble(parameters,"TOL",context)
        if not math.isfinite(tol) or tol<0:
            raise QgsProcessingException("Tolerance must be finite and nonnegative.")
        path=self.parameterAsOutputLayer(parameters,"DEPTH",context)
        valid_total=count=0
        depth_max=0.
        sums=[]
        with destination(path,".tif") as tmp:
            result=out_grid(tmp,ds,gdal.GDT_Float64,-9999)
            ob=result.GetRasterBand(1)
            ob.SetUnitType("m")
            try:
                for win in windows(ds,feedback):
                    a, ma, _, ba=pixels(bands[0],win)
                    f, mf, _, bf=pixels(bands[1],win)
                    if ba or bf or not np.array_equal(ma,mf):
                        raise QgsProcessingException("The valid-cell masks of the two DEMs must agree.")
                    dz=f[ma]-a[ma]
                    if not np.isfinite(dz).all() or (dz < -tol).any():
                        raise QgsProcessingException("Filled raster lowers cells beyond tolerance or has invalid differences.")
                    selected=dz>tol
                    keep=dz[selected]
                    valid_total+=int(ma.sum())
                    count+=int(selected.sum())
                    if keep.size:
                        depth_max=max(depth_max,float(keep.max()))
                        sums.append(float(keep.sum(dtype=np.float64)))
                    z=np.full(a.shape,-9999.,dtype=np.float64)
                    z[ma]=np.where(selected,dz,0)
                    if ob.WriteArray(z,win[0],win[1])!=gdal.CE_None:
                        raise QgsProcessingException("Could not write fill depths.")
                if not valid_total:
                    raise QgsProcessingException("No valid elevations.")
                volume=math.fsum(sums)*ca
                if not math.isfinite(volume):
                    raise QgsProcessingException("Fill volume overflow.")
                result.FlushCache()
            finally:
                ob=None
                result=None
        feedback.setProgress(100)
        return {"DEPTH":path,"COUNT":count,"AREA_M2":count*ca,"VOLUME_M3":volume,
                "MAX_M":depth_max,"FRACTION":count/valid_total}
