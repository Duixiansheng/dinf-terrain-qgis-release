"""Compare edge behavior and export georeferenced diagnostic profiles and arrows."""
from functools import lru_cache
import math

import numpy as np
from osgeo import gdal
from qgis.PyQt.QtCore import QMetaType
from qgis.core import (
    QgsCoordinateReferenceSystem, QgsFeature, QgsFeatureRequest, QgsFeatureSink, QgsField, QgsFields,
    QgsGeometry, QgsPointXY, QgsProcessing, QgsProcessingException, QgsProcessingOutputNumber,
    QgsProcessingParameterFeatureSink, QgsProcessingParameterFeatureSource, QgsProcessingParameterNumber,
    QgsWkbTypes,
)
from .dem_quality import affine, area_m2, destination, out_grid, windows
from .routing_tools import Post, angles_to_math, get_window, metre_square, write


def aligned(a,b):
    ga,gb=affine(a),affine(b)
    sr1,sr2=a.GetSpatialRef(),b.GetSpatialRef()
    return bool(sr1 and sr2 and sr1.IsSame(sr2) and ga and gb and
                (a.RasterXSize,a.RasterYSize)==(b.RasterXSize,b.RasterYSize) and
                all(math.isclose(i,j,abs_tol=1e-8,rel_tol=0) for i,j in zip(ga,gb)))


class EdgeCompare(Post):
    def name(self):
        return "edge_compare"

    def displayName(self):
        return "Compare TauDEM edge contamination coverage"

    def shortHelpString(self):
        return ("Compare two specific catchment area outputs from the same input, with edge checking on and off. "
                "Class 0 is NoData in both, 1 retained in both, 2 masked only by edge checking. "
                "Rejects checked-only cells or differences in shared cell values outside tolerance.")

    def initAlgorithm(self, config=None):
        self.add_raster("CHECKED","Area with edge checking on")
        self.add_raster("UNCHECKED","Area with edge checking off")
        self.addParameter(QgsProcessingParameterNumber("TOL","Shared-cell tolerance (m)",
                          QgsProcessingParameterNumber.Double,1e-6,minValue=0))
        self.add_dest("OUTPUT","Edge-coverage classes (new GeoTIFF)")
        for k,n in (("RETAINED","Cells retained"),("EXCLUDED","Cells masked by edge checking"),
                    ("NEITHER","Cells masked in both"),("EXCLUDED_SHARE","Masked share of unchecked coverage")):
            self.addOutput(QgsProcessingOutputNumber(k,n))

    def processAlgorithm(self,p,c,feedback):
        a,b=(self.load(p,k,c) for k in ("CHECKED","UNCHECKED"))
        if not aligned(a,b):
            raise QgsProcessingException("The paired rasters must have matching grid, dimensions and CRS.")
        metre_square(a)
        tol=self.parameterAsDouble(p,"TOL",c)
        if not math.isfinite(tol) or tol<0:
            raise QgsProcessingException("Tolerance must be finite and nonnegative.")
        src1,src2=a.GetRasterBand(1),b.GetRasterBand(1)
        path=self.parameterAsOutputLayer(p,"OUTPUT",c)
        kept=removed=neither=0
        with destination(path,".tif") as tmp:
            out=out_grid(tmp,a,gdal.GDT_Byte,255)
            ob=out.GetRasterBand(1)
            ob.SetDescription("0: NoData in both; 1: retained; 2: edge excluded")
            try:
                for win in windows(a,feedback):
                    x,mx=get_window(src1,win)
                    y,my=get_window(src2,win)
                    if np.any(mx&~my):
                        raise QgsProcessingException("Checked-only cells found; use paired edge-on and edge-off outputs in this order.")
                    common=mx&my
                    if (np.abs(x[common]-y[common])>tol).any():
                        raise QgsProcessingException("Common valid cells disagree; runs differ by more than edge masking.")
                    lose=my&~mx
                    z=np.zeros(mx.shape,np.uint8)
                    z[common]=1
                    z[lose]=2
                    write(ob,z,win)
                    kept+=int(common.sum())
                    removed+=int(lose.sum())
                    neither+=int((~my).sum())
                if not kept+removed:
                    raise QgsProcessingException("No unchecked valid area cells.")
                out.FlushCache()
            finally:
                ob=out=None
        feedback.setProgress(100)
        return {"OUTPUT":path,"RETAINED":kept,"EXCLUDED":removed,"NEITHER":neither,"EXCLUDED_SHARE":removed/(kept+removed)}


def qcrs(ds):
    if area_m2(ds) is None:
        raise QgsProcessingException("Use a raster projected in metres.")
    crs=QgsCoordinateReferenceSystem()
    if not crs.createFromWkt(ds.GetSpatialRef().ExportToWkt()):
        raise QgsProcessingException("Could not read raster coordinate reference system.")
    return crs


def fields(columns):
    result=QgsFields()
    for name,kind in columns:
        result.append(QgsField(name,getattr(QMetaType.Type,kind)))
    return result


def feature(sink,flds,geom,attributes):
    f=QgsFeature(flds)
    f.setGeometry(geom)
    f.setAttributes(attributes)
    if not sink.addFeature(f,QgsFeatureSink.FastInsert):
        raise QgsProcessingException("Could not write output feature.")


class Profile(Post):
    def name(self):
        return "line_profile"

    def displayName(self):
        return "Sample catchment values along lines"

    def shortHelpString(self):
        return ("Sampling starts at zero for each line part and includes the end. Distance is planar in the raster's metre CRS. "
                "Nearest cell, not interpolation. Points outside the raster and points in NoData cells remain in the profile with distinct status.")

    def initAlgorithm(self,config=None):
        self.add_raster("RASTER","Single-band raster")
        self.addParameter(QgsProcessingParameterFeatureSource("LINES","Profile lines",[QgsProcessing.TypeVectorLine]))
        self.addParameter(QgsProcessingParameterNumber("STEP","Sample spacing (m)",
                          QgsProcessingParameterNumber.Double,10,minValue=0.001))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Profile sample points",QgsProcessing.TypeVectorPoint))
        self.addOutput(QgsProcessingOutputNumber("COUNT","Profile samples"))

    def processAlgorithm(self,p,c,feedback):
        ds=self.load(p,"RASTER",c)
        crs=qcrs(ds)
        src=self.parameterAsSource(p,"LINES",c)
        if src is None or not src.sourceCrs().isValid():
            raise QgsProcessingException("Supply lines with a valid CRS.")
        step=self.parameterAsDouble(p,"STEP",c)
        if not math.isfinite(step) or step<=0:
            raise QgsProcessingException("Spacing must be finite and positive.")
        inv=gdal.InvGeoTransform(affine(ds))
        if inv is None:
            raise QgsProcessingException("Inverse affine transform is unavailable.")
        band=ds.GetRasterBand(1)
        nx,ny=ds.RasterXSize,ds.RasterYSize
        @lru_cache(maxsize=16)
        def block(x,y):
            return get_window(band,(x,y,min(128,nx-x),min(128,ny-y)))
        flds=fields((("line_id","LongLong"),("part","Int"),("distance_m","Double"),("value","Double"),("status","QString")))
        request=QgsFeatureRequest().setDestinationCrs(crs,c.transformContext())
        allparts=[]
        count_total=0
        for f in src.getFeatures(request):
            if feedback.isCanceled():
                raise QgsProcessingException("Canceled.")
            g=f.geometry()
            if g.isNull() or g.isEmpty():
                continue
            if QgsWkbTypes.isCurvedType(g.wkbType()):
                raise QgsProcessingException("Convert curved lines to ordinary polylines first.")
            for n,points in enumerate(g.asMultiPolyline() if g.isMultipart() else [g.asPolyline()],1):
                if len(points)<2:
                    continue
                part=QgsGeometry.fromPolylineXY(points)
                length=part.length()
                if not math.isfinite(length) or length<=0:
                    continue
                n_regular=int(math.floor(length/step))
                exact=n_regular>0 and math.isclose(n_regular*step,length,rel_tol=0,abs_tol=min(1e-8,step*1e-6))
                count_total+=n_regular+1+(not exact)
                if count_total>250000:
                    raise QgsProcessingException("Profile exceeds 250,000 samples. Increase spacing or select fewer lines.")
                allparts.append((f.id(),n,part,length,n_regular,exact))
        if not allparts:
            raise QgsProcessingException("No nonempty lines with positive length.")
        sink, dest=self.parameterAsSink(p,"OUTPUT",c,flds,QgsWkbTypes.Point,crs)
        if sink is None:
            raise QgsProcessingException("Could not create profile sink.")
        count=0
        for fid,n,g,length,regular,exact in allparts:
            for i in range(regular+1+(not exact)):
                if feedback.isCanceled():
                    raise QgsProcessingException("Canceled during profile export.")
                distance=length if i==regular+(not exact) else i*step
                geom=g.interpolate(distance)
                if geom.isNull() or geom.isEmpty():
                    raise QgsProcessingException("Line sampling failed to interpolate.")
                pt=geom.asPoint()
                px,py=gdal.ApplyGeoTransform(inv,pt.x(),pt.y())
                col,row=math.floor(px),math.floor(py)
                v=None
                status="outside"
                if 0<=col<nx and 0<=row<ny:
                    bx,by=col//128*128,row//128*128
                    z,valid=block(bx,by)
                    if valid[row-by,col-bx]:
                        v=float(z[row-by,col-bx])
                        status="valid"
                    else:
                        status="nodata"
                feature(sink,flds,geom,[fid,n,distance,v,status])
                count+=1
                if count%256==0:
                    feedback.setProgress(100*count/count_total)
        sink.finalize()
        feedback.setProgress(100)
        return {"OUTPUT":dest,"COUNT":count}


class Arrows(Post):
    def name(self):
        return "flow_arrows"

    def displayName(self):
        return "Export flow direction arrows"

    def shortHelpString(self):
        return "Make arrow line geometries from valid sampled D∞ cells. Stride is in rows/columns, length is in projected metres, and heads point downstream."

    def initAlgorithm(self,config=None):
        self.add_raster("ANGLE","D∞ radians counterclockwise from east")
        self.addParameter(QgsProcessingParameterNumber("STRIDE","Sample every N rows and columns",
                          QgsProcessingParameterNumber.Integer,5,minValue=1))
        self.addParameter(QgsProcessingParameterNumber("LENGTH","Arrow length (m)",
                          QgsProcessingParameterNumber.Double,8,minValue=0.001))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Directional arrow lines",QgsProcessing.TypeVectorLine))
        self.addOutput(QgsProcessingOutputNumber("COUNT","Arrows"))

    def processAlgorithm(self,p,c,feedback):
        ds=self.load(p,"ANGLE",c)
        metre_square(ds)
        crs=qcrs(ds)
        g=affine(ds)
        stride=self.parameterAsInt(p,"STRIDE",c)
        length=self.parameterAsDouble(p,"LENGTH",c)
        if stride<1 or not math.isfinite(length) or length<=0:
            raise QgsProcessingException("Provide positive stride and length.")
        nx,ny=ds.RasterXSize,ds.RasterYSize
        if ((nx-1)//stride+1)*((ny-1)//stride+1)>200000:
            raise QgsProcessingException("Increase stride: potential output exceeds 200,000 arrows.")
        flds=fields((("row","Int"),("col","Int"),("angle_rad","Double"),("length_m","Double")))
        sink,dest=self.parameterAsSink(p,"OUTPUT",c,flds,QgsWkbTypes.MultiLineString,crs)
        if sink is None:
            raise QgsProcessingException("Could not create arrow sink.")
        count=0
        band=ds.GetRasterBand(1)
        for win in windows(ds,feedback):
            x0,y0,w,h=win
            x,y=np.meshgrid(np.arange(x0,x0+w),np.arange(y0,y0+h))
            if not ((x%stride==0)&(y%stride==0)).any():
                continue
            v,valid=get_window(band,win)
            use=valid&(x%stride==0)&(y%stride==0)
            t=angles_to_math(v[use],0)
            for col,row,a in zip(x[use].tolist(),y[use].tolist(),t.tolist()):
                if feedback.isCanceled():
                    raise QgsProcessingException("Canceled during arrow export.")
                cx,cy=gdal.ApplyGeoTransform(g,col+0.5,row+0.5)
                tx,ty=cx+length*math.cos(a),cy+length*math.sin(a)
                left=QgsPointXY(tx-0.3*length*math.cos(a-0.55),ty-0.3*length*math.sin(a-0.55))
                right=QgsPointXY(tx-0.3*length*math.cos(a+0.55),ty-0.3*length*math.sin(a+0.55))
                tip=QgsPointXY(tx,ty)
                geom=QgsGeometry.fromMultiPolylineXY([[QgsPointXY(cx,cy),tip],[left,tip,right]])
                feature(sink,flds,geom,[row,col,a,length])
                count+=1
        sink.finalize()
        feedback.setProgress(100)
        return {"OUTPUT":dest,"COUNT":count}
