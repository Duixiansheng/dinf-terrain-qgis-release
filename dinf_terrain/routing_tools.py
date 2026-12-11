"""Postprocess unweighted TauDEM outputs without modifying originals."""
import math
import numpy as np
from osgeo import gdal
from qgis.core import (
    QgsProcessingException, QgsProcessingParameterEnum, QgsProcessingOutputNumber,
    QgsProcessingParameterRasterDestination,
)
from .dem_quality import Prep, affine, area_m2, destination, pixels, windows, out_grid

TAU = 2*math.pi
STEP = math.pi/4
RAD_LIMIT_TOL = 3e-7  # Float32 can round 2pi slightly above the Float64 endpoint.
NODATA = -9999.
CONVENTIONS = ("Radians counterclockwise from east", "Degrees counterclockwise from east",
               "Azimuth degrees clockwise from grid north")
NEIGHBORS = ((1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1),(0,1),(1,1))


def angles_to_math(values, mode):
    limit = TAU if mode == 0 else 360.
    tol = RAD_LIMIT_TOL if mode == 0 else 0.
    if (values < 0).any() or (values > limit + tol).any():
        raise QgsProcessingException("Valid flow angles fall outside the stated input convention.")
    a = np.where(abs(values-limit) <= tol, 0., values)
    if mode == 0:
        snapped = np.rint(a / STEP) * STEP
        a = np.where(np.abs(a-snapped) <= RAD_LIMIT_TOL, snapped, a)
    if mode == 1:
        a = np.radians(a)
    if mode == 2:
        a = np.radians(90. - a)
    return np.remainder(a,TAU)


def get_window(band, win):
    a, good, _, bad = pixels(band,win)
    if bad:
        raise QgsProcessingException("Scaled raster values overflow.")
    return a,good


def write(band,z,win):
    if band.WriteArray(z,win[0],win[1])!=gdal.CE_None:
        raise QgsProcessingException("GDAL could not write the result window.")


def metre_square(ds):
    g = affine(ds)
    if (area_m2(ds) is None or g is None or g[2] or g[4] or g[1] <= 0 or g[5]>=0
            or not math.isclose(g[1],-g[5],rel_tol=1e-9)):
        raise QgsProcessingException("Use a north-up square-cell raster projected in metres.")
    return g[1]


class Post(Prep):
    def group(self):
        return "Routing diagnostics and results"

    def groupId(self):
        return "routing_results"

    def add_dest(self,k,n):
        self.addParameter(QgsProcessingParameterRasterDestination(k,n))


class ConvertDirection(Post):
    def name(self):
        return "convert_direction"

    def displayName(self):
        return "Convert flow direction convention"

    def shortHelpString(self):
        return "Convert TauDEM mathematical radians/degrees and clockwise grid-north azimuths. Preserves masks. Grid north is not corrected to geodetic true north."

    def initAlgorithm(self, config=None):
        self.add_raster("ANGLE","Flow-direction raster")
        self.addParameter(QgsProcessingParameterEnum("INPUT_MODE","Input convention",list(CONVENTIONS)))
        self.addParameter(QgsProcessingParameterEnum("OUTPUT_MODE","Output convention",list(CONVENTIONS),defaultValue=2))
        self.add_dest("OUTPUT","Converted angle (new GeoTIFF)")

    def processAlgorithm(self, params, ctx, feedback):
        ds = self.load(params,"ANGLE",ctx)
        src = ds.GetRasterBand(1)
        im = self.parameterAsEnum(params,"INPUT_MODE",ctx)
        om = self.parameterAsEnum(params,"OUTPUT_MODE",ctx)
        path = self.parameterAsOutputLayer(params,"OUTPUT",ctx)
        with destination(path,".tif") as tmp:
            out=out_grid(tmp,ds,gdal.GDT_Float64,NODATA)
            ob=out.GetRasterBand(1)
            ob.SetUnitType("rad" if om==0 else "degree")
            ob.SetDescription(CONVENTIONS[om])
            try:
                for win in windows(ds,feedback):
                    vals,good=get_window(src,win)
                    a=angles_to_math(vals[good],im)
                    if om==1:
                        a=np.remainder(np.degrees(a),360.)
                    if om==2:
                        a=np.remainder(90.-np.degrees(a),360.)
                    z=np.full(vals.shape,NODATA)
                    z[good]=a
                    write(ob,z,win)
                out.FlushCache()
            finally:
                ob=out=None
        feedback.setProgress(100)
        return {"OUTPUT":path}


class ReceiverFractions(Post):
    def name(self):
        return "receiver_fractions"

    def displayName(self):
        return "Map D∞ receivers and split fractions"

    def shortHelpString(self):
        return ("Eight bands store fractions to E, NE, N, NW, W, SW, S, SE neighbours. A ninth band stores the fraction leaving the raster. "
                "Eight-neighbour fractions sum to one; the ninth band is a subset, not additional flow. "
                "Cells without a direction are masked, but can still receive flow. Uses the paper's angular split, not a TauDEM accumulation mask.")

    def initAlgorithm(self,config=None):
        self.add_raster("ANGLE","D∞ radians, counterclockwise from east")
        self.add_dest("OUTPUT","Receiver fractions (nine-band GeoTIFF)")
        for k,n in (("SOURCES","Valid source cells"),("SPLIT","Cells routing to two receivers"),("EDGE","Cells routing across the raster boundary")):
            self.addOutput(QgsProcessingOutputNumber(k,n))

    def processAlgorithm(self, params, ctx, feedback):
        ds=self.load(params,"ANGLE",ctx)
        metre_square(ds)
        src=ds.GetRasterBand(1)
        nx,ny=ds.RasterXSize,ds.RasterYSize
        path=self.parameterAsOutputLayer(params,"OUTPUT",ctx)
        sc=split=edge=0
        names=["E","NE","N","NW","W","SW","S","SE","OUTSIDE_GRID"]
        with destination(path,".tif") as tmp:
            out=gdal.GetDriverByName("GTiff").Create(str(tmp),nx,ny,9,gdal.GDT_Float32,
                            options=["COMPRESS=DEFLATE","TILED=YES","BIGTIFF=IF_SAFER"])
            if out is None:
                raise QgsProcessingException("Cannot create output GeoTIFF.")
            out.SetGeoTransform(affine(ds))
            out.SetSpatialRef(ds.GetSpatialRef())
            bands=[out.GetRasterBand(i+1) for i in range(9)]
            try:
                for b,n in zip(bands,names):
                    b.SetNoDataValue(NODATA)
                    b.SetDescription(n)
                    b.SetUnitType("fraction")
                for win in windows(ds,feedback):
                    x,y,w,h=win
                    vals,good=get_window(src,win)
                    a=angles_to_math(vals[good],0)
                    bins=a/STEP
                    nearest=np.rint(bins)
                    bins=np.where(np.abs(bins-nearest)*STEP <= RAD_LIMIT_TOL, nearest, bins)
                    floor=np.floor(bins).astype(np.int64)
                    hi_weight=bins-floor
                    lo=floor%8
                    hi=(lo+1)%8
                    cols,rows=np.meshgrid(np.arange(x,x+w),np.arange(y,y+h))
                    cols,rows=cols[good],rows[good]
                    outside=np.zeros(a.shape)
                    for i,(dx,dy) in enumerate(NEIGHBORS):
                        weight=np.where(lo==i,1-hi_weight,np.where(hi==i,hi_weight,0.))
                        outside += np.where((cols+dx<0)|(cols+dx>=nx)|(rows+dy<0)|(rows+dy>=ny),weight,0.)
                        z=np.full(vals.shape,NODATA,dtype=np.float32)
                        z[good]=weight
                        write(bands[i],z,win)
                    z=np.full(vals.shape,NODATA,dtype=np.float32)
                    z[good]=outside
                    write(bands[8],z,win)
                    sc+=int(a.size)
                    split+=int((hi_weight>0).sum())
                    edge+=int((outside>0).sum())
                if not sc:
                    raise QgsProcessingException("No valid directions to route.")
                out.FlushCache()
            finally:
                b=None
                bands.clear()
                out=None
        feedback.setProgress(100)
        return {"OUTPUT":path,"SOURCES":sc,"SPLIT":split,"EDGE":edge}


SCA_MODES=("Specific catchment area (m)","Contributing area (m²)","Equivalent contributing cells")


class CatchmentUnits(Post):
    def name(self):
        return "catchment_units"

    def displayName(self):
        return "Convert unweighted contributing area units"

    def shortHelpString(self):
        return ("Convert UNWEIGHTED TauDEM specific area, total m², or fractional cell equivalents. "
                "Uses width as effective contour length; no rounding. Inputs with rainfall/other weights are not convertible by this tool.")

    def initAlgorithm(self,config=None):
        self.add_raster("AREA","Unweighted catchment raster")
        self.addParameter(QgsProcessingParameterEnum("INPUT_MODE","Input units",list(SCA_MODES)))
        self.addParameter(QgsProcessingParameterEnum("OUTPUT_MODE","Output units",list(SCA_MODES),defaultValue=1))
        self.add_dest("OUTPUT","Converted catchment raster (new GeoTIFF)")

    def processAlgorithm(self,params,ctx,feedback):
        ds=self.load(params,"AREA",ctx)
        width=metre_square(ds)
        src=ds.GetRasterBand(1)
        im=self.parameterAsEnum(params,"INPUT_MODE",ctx)
        om=self.parameterAsEnum(params,"OUTPUT_MODE",ctx)
        path=self.parameterAsOutputLayer(params,"OUTPUT",ctx)
        factors=[width,width*width,1.]
        if not math.isfinite(factors[1]) or factors[1]==0:
            raise QgsProcessingException("Invalid cell area.")
        ratio=factors[om]/factors[im]
        with destination(path,".tif") as tmp:
            out=out_grid(tmp,ds,gdal.GDT_Float64,NODATA)
            ob=out.GetRasterBand(1)
            ob.SetDescription(SCA_MODES[om])
            ob.SetUnitType(["m","m2","cell"][om])
            try:
                for win in windows(ds,feedback):
                    a,good=get_window(src,win)
                    if (a[good]<0).any():
                        raise QgsProcessingException("Valid contributing-area cells cannot be negative.")
                    with np.errstate(over="ignore",invalid="ignore"):
                        v=a[good]*ratio
                    if not np.isfinite(v).all():
                        raise QgsProcessingException("Contributing-area conversion overflow.")
                    z=np.full(a.shape,NODATA)
                    z[good]=v
                    write(ob,z,win)
                out.FlushCache()
            finally:
                ob=out=None
        feedback.setProgress(100)
        return {"OUTPUT":path}
