"""Stream mapping and zonal reporting downstream of the D-infinity core."""
import math

from osgeo import gdal, ogr
import numpy as np
from qgis.core import (
    QgsFeatureRequest, QgsGeometry, QgsPointXY, QgsProcessing, QgsProcessingException,
    QgsProcessingOutputNumber, QgsProcessingParameterEnum, QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFeatureSource, QgsProcessingParameterNumber, QgsWkbTypes,
)
from .dem_quality import affine, area_m2
from .network import Graph, check_cancel, new_grid, read_grid, same_grid
from .routing_tools import Post
from .spatial_views import feature, fields, qcrs


class ChannelMask(Post):
    def name(self): return "channel_mask"
    def displayName(self): return "Delineate potential channels by contributing area"
    def shortHelpString(self): return "Inclusive threshold for an unweighted contributing-area raster. Use the input raster's units consistently. Result: 1 potential channel, 0 background, 255 NoData."
    def initAlgorithm(self,config=None):
        self.add_raster("AREA","Unweighted contributing area")
        self.addParameter(QgsProcessingParameterEnum("UNITS","Area units",["Specific area (m)","Contributing area (m²)","Cell equivalents"]))
        self.addParameter(QgsProcessingParameterNumber("THRESHOLD","Channel threshold in selected units",QgsProcessingParameterNumber.Double,100,minValue=0))
        self.add_dest("OUTPUT","Potential channels (new GeoTIFF)")
        self.addOutput(QgsProcessingOutputNumber("COUNT","Channel cells"))

    def processAlgorithm(self,p,c,f):
        ds=self.load(p,"AREA",c)
        vals,good=read_grid(ds)
        declared=(ds.GetRasterBand(1).GetUnitType() or "").strip()
        expected=["m","m2","cell"][self.parameterAsEnum(p,"UNITS",c)]
        if declared in {"m","m2","cell"} and declared!=expected:
            raise QgsProcessingException("Selected units conflict with the raster's unit metadata.")
        th=self.parameterAsDouble(p,"THRESHOLD",c)
        if not math.isfinite(th) or th<0 or (vals[good]<0).any():
            raise QgsProcessingException("Threshold and valid contributing areas must be nonnegative.")
        channels=vals>=th
        path=self.parameterAsOutputLayer(p,"OUTPUT",c)
        new_grid(path,ds,channels,good,"",f"Potential channels; threshold {th:g} {expected}",f,gdal.GDT_Byte,255)
        return {"OUTPUT":path,"COUNT":int((channels&good).sum())}


class Wetness(Post):
    def name(self): return "wetness_index"
    def displayName(self): return "Topographic wetness diagnostic"
    def shortHelpString(self): return "Compute ln(specific catchment area / max(slope ratio, slope floor)). Nonpositive areas, NoData, and invalid slope values are masked. The result is an index, not soil moisture."
    def initAlgorithm(self,config=None):
        self.add_raster("AREA","Specific catchment area (m)")
        self.add_raster("SLOPE","Slope rise/run (m/m, not degrees)")
        self.addParameter(QgsProcessingParameterNumber("FLOOR","Minimum slope ratio",QgsProcessingParameterNumber.Double,0.001,minValue=1e-12))
        self.add_dest("OUTPUT","Wetness index (new GeoTIFF)")

    def processAlgorithm(self,p,c,f):
        ds,s=(self.load(p,k,c) for k in ("AREA","SLOPE"))
        same_grid(ds,s)
        a,ma=read_grid(ds)
        b,mb=read_grid(s)
        floor=self.parameterAsDouble(p,"FLOOR",c)
        if not math.isfinite(floor) or floor<=0:
            raise QgsProcessingException("Slope floor must be finite and positive.")
        if (ds.GetRasterBand(1).GetUnitType() or "") in {"m2","cell"}:
            raise QgsProcessingException("Input must be specific catchment area in metres.")
        if (s.GetRasterBand(1).GetUnitType() or "").lower() in {"degree","degrees","rad","radian","%"}:
            raise QgsProcessingException("Input slope must be a ratio in metres per metre, not degrees, radians or percent.")
        use=ma&mb&(a>0)&(b>=0)
        if not use.any():
            raise QgsProcessingException("No usable area/slope pairs.")
        result=np.zeros(a.shape)
        result[use]=np.log(a[use])-np.log(np.maximum(b[use],floor))
        path=self.parameterAsOutputLayer(p,"OUTPUT",c)
        new_grid(path,ds,result,use,"","Topographic wetness index (natural log)",f)
        return {"OUTPUT":path}


class StreamHeads(Post):
    def name(self): return "stream_heads"
    def displayName(self): return "Extract potential channel heads"
    def shortHelpString(self): return "A head is a selected channel cell with no positive-fraction incoming link from another selected channel cell on the valid-angle graph."
    def initAlgorithm(self,config=None):
        self.add_raster("ANGLE","D∞ direction")
        self.add_raster("CHANNEL","Same-grid 0/1 channel mask")
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Head points",QgsProcessing.TypeVectorPoint))
        self.addOutput(QgsProcessingOutputNumber("COUNT","Channel heads"))

    def processAlgorithm(self,p,c,f):
        d,cl=(self.load(p,k,c) for k in ("ANGLE","CHANNEL"))
        same_grid(d,cl)
        a,m=read_grid(cl)
        if not np.isin(a[m],[0,1]).all():
            raise QgsProcessingException("Channel mask values must be 0 or 1.")
        g=Graph(d,f)
        selected=(a==1)&m
        if (selected&~g.mask).any():
            raise QgsProcessingException("Channel cells marked 1 must have valid directions.")
        selected=selected.ravel()
        active=np.flatnonzero(selected)
        receivers=g.dest[active].ravel()
        downstream=receivers[receivers>=0]
        entry=np.bincount(downstream,minlength=g.size)
        heads=active[entry[active]==0]
        flds=fields((("row","Int"),("col","Int")))
        sink,dest=self.parameterAsSink(p,"OUTPUT",c,flds,QgsWkbTypes.Point,qcrs(d))
        if sink is None:
            raise QgsProcessingException("Could not create output sink.")
        for h in heads.tolist():
            check_cancel(f)
            row,col=divmod(h,g.nx)
            x,y=gdal.ApplyGeoTransform(affine(d),col+0.5,row+0.5)
            feature(sink,flds,QgsGeometry.fromPointXY(QgsPointXY(x,y)),[row,col])
        sink.finalize()
        f.setProgress(100)
        return {"OUTPUT":dest,"COUNT":int(heads.size)}


class BasinSummary(Post):
    def name(self): return "basin_summary"
    def displayName(self): return "Summarize raster values by basin polygon"
    def shortHelpString(self): return "Rasterize cell-centre membership independently for each polygon, so overlaps count in both. Returns selected/valid pixel counts, valid area, coverage, mean and maximum."
    def initAlgorithm(self,config=None):
        self.add_raster("RASTER","Raster to summarize")
        self.addParameter(QgsProcessingParameterFeatureSource("BASINS","Basin polygons",[QgsProcessing.TypeVectorPolygon]))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Basin statistics with original shapes",QgsProcessing.TypeVectorPolygon))
        self.addOutput(QgsProcessingOutputNumber("COUNT","Summarized basins"))

    def processAlgorithm(self,p,c,f):
        d=self.load(p,"RASTER",c)
        ca=area_m2(d)
        crs=qcrs(d)
        a,m=read_grid(d)
        src=self.parameterAsSource(p,"BASINS",c)
        if src is None or not src.sourceCrs().isValid():
            raise QgsProcessingException("Supply polygons with a valid CRS.")
        flds=fields((("basin_id","LongLong"),("cells","Int"),("valid","Int"),("valid_m2","Double"),
                     ("coverage","Double"),("mean","Double"),("maximum","Double")))
        sink,dest=self.parameterAsSink(p,"OUTPUT",c,flds,QgsWkbTypes.MultiPolygon,crs)
        if sink is None:
            raise QgsProcessingException("Could not create basin sink.")
        mem=gdal.GetDriverByName("MEM").Create("",d.RasterXSize,d.RasterYSize,1,gdal.GDT_Byte)
        mem.SetGeoTransform(affine(d))
        mem.SetSpatialRef(d.GetSpatialRef())
        b=mem.GetRasterBand(1)
        count=0
        for feat in src.getFeatures(QgsFeatureRequest().setDestinationCrs(crs,c.transformContext())):
            check_cancel(f)
            g=feat.geometry()
            if g.isEmpty() or not g.isGeosValid() or QgsWkbTypes.isCurvedType(g.wkbType()):
                raise QgsProcessingException("Use nonempty valid linear polygons.")
            if (count+1)*a.size>30_000_000:
                raise QgsProcessingException("Too many basin × raster cells. Clip the raster or process fewer basins at once.")
            gp=QgsGeometry(g)
            if not gp.isMultipart() and not gp.convertToMultiType():
                raise QgsProcessingException("Could not convert basin to multipolygon.")
            ods=ogr.GetDriverByName("Memory").CreateDataSource("")
            ol=ods.CreateLayer("basin",d.GetSpatialRef(),ogr.wkbMultiPolygon)
            of=ogr.Feature(ol.GetLayerDefn())
            of.SetGeometry(ogr.CreateGeometryFromWkb(bytes(gp.asWkb())))
            if ol.CreateFeature(of)!=ogr.OGRERR_NONE:
                raise QgsProcessingException("Could not stage polygon.")
            b.Fill(0)
            if gdal.RasterizeLayer(mem,[1],ol,burn_values=[1])!=gdal.CE_None:
                raise QgsProcessingException("Could not rasterize basin.")
            keep=b.ReadAsArray()!=0
            n=int(keep.sum())
            values=a[keep&m]
            k=values.size
            feature(sink,flds,gp,[feat.id(),n,k,k*ca,k/n if n else None,
                                float(values.mean()) if k else None,float(values.max()) if k else None])
            count+=1
            of=ol=ods=None
        b=mem=None
        sink.finalize()
        f.setProgress(100)
        return {"OUTPUT":dest,"COUNT":count}
