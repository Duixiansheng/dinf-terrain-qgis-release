"""D-infinity diagnostics computed on the directed valid-angle grid."""
from collections import deque
import math

from osgeo import gdal
import numpy as np
from qgis.core import (
    QgsFeatureRequest, QgsGeometry, QgsPointXY, QgsProcessing, QgsProcessingException,
    QgsProcessingOutputNumber, QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFeatureSource, QgsProcessingParameterNumber, QgsProcessingParameterPoint,
    QgsWkbTypes,
)
from .dem_quality import affine, destination, out_grid
from .routing_tools import Post, STEP, RAD_LIMIT_TOL, NEIGHBORS, angles_to_math, get_window, metre_square, write
from .spatial_views import aligned, feature, fields, qcrs

LIMIT=1_000_000
ND=-9999.


def check_cancel(feedback):
    if feedback.isCanceled():
        raise QgsProcessingException("Canceled.")


def read_grid(ds):
    nx,ny=ds.RasterXSize,ds.RasterYSize
    if nx*ny>LIMIT:
        raise QgsProcessingException(f"This in-memory analysis accepts at most {LIMIT:,} cells. Clip to a study area first.")
    return get_window(ds.GetRasterBand(1),(0,0,nx,ny))


def same_grid(a,b):
    if not aligned(a,b):
        raise QgsProcessingException("Grid, dimensions and CRS must match.")


def new_grid(path,ds,vals,domain,unit,description,feedback,typ=gdal.GDT_Float64,nd=ND):
    if not np.isfinite(vals[domain]).all():
        raise QgsProcessingException("Non-finite result; check your inputs for overflow.")
    check_cancel(feedback)
    with destination(path,".tif") as tmp:
        g=out_grid(tmp,ds,typ,nd)
        b=g.GetRasterBand(1)
        b.SetUnitType(unit)
        b.SetDescription(description)
        data=np.where(domain,vals,nd)
        write(b,data,(0,0,ds.RasterXSize,ds.RasterYSize))
        g.FlushCache()
        b=g=None
        check_cancel(feedback)
    feedback.setProgress(100)


class Graph:
    def __init__(self, ds, feedback):
        self.ds=ds
        self.width=metre_square(ds)
        a,good=read_grid(ds)
        self.mask=good
        self.ny,self.nx=good.shape
        self.size=good.size
        self.sources=np.flatnonzero(good)
        if not len(self.sources):
            raise QgsProcessingException("No valid angle cells.")
        theta=angles_to_math(a[good],0)
        sector=theta/STEP
        base=np.floor(sector).astype(int)
        hi=sector-base
        offsets=np.array(NEIGHBORS)
        self.dest=np.full((self.size,2),-1,dtype=np.int32)
        self.weights=np.zeros((self.size,2))
        self.lengths=np.zeros((self.size,2))
        ys,xs=np.divmod(self.sources,self.nx)
        for limb,(octant,w) in enumerate(((base%8,1-hi),((base+1)%8,hi))):
            dx,dy=offsets[octant].T
            xx,yy=xs+dx,ys+dy
            ok=(xx>=0)&(xx<self.nx)&(yy>=0)&(yy<self.ny)&(w>0)
            i=np.flatnonzero(ok)
            i=i[good[yy[i],xx[i]]]
            src=self.sources[i]
            self.dest[src,limb]=yy[i]*self.nx+xx[i]
            self.weights[src,limb]=w[i]
            self.lengths[src,limb]=self.width*np.hypot(dx[i],dy[i])
        indegree=np.bincount(self.dest[self.dest>=0],minlength=self.size)
        order=deque(int(i) for i in self.sources[indegree[self.sources]==0])
        self.order=[]
        while order:
            u=order.popleft()
            self.order.append(u)
            if len(self.order)%4096==0:
                check_cancel(feedback)
            for target in self.dest[u]:
                if target>=0:
                    indegree[target]-=1
                    if indegree[target]==0:
                        order.append(int(target))
        if len(self.order)!=len(self.sources):
            raise QgsProcessingException("Flow network contains a cycle; use a conditioned D∞ direction grid.")
        feedback.setProgress(45)

    def links(self, u):
        for v,w,d in zip(self.dest[u],self.weights[u],self.lengths[u]):
            if v>=0:
                yield v,w,d

    def cell(self, pt):
        inv=gdal.InvGeoTransform(affine(self.ds))
        x,y=gdal.ApplyGeoTransform(inv,pt.x(),pt.y())
        ix,iy=math.floor(x),math.floor(y)
        if not (0<=ix<self.nx and 0<=iy<self.ny and self.mask[iy,ix]):
            raise QgsProcessingException("Marker must fall in a valid flow-direction cell.")
        return iy*self.nx+ix


class GraphTool(Post):
    def initAlgorithm(self,config=None):
        self.add_raster("ANGLE","D∞ angle raster (east-counterclockwise radians)")
        self.parameters()
        self.add_dest("OUTPUT","Result (new GeoTIFF)")

    def parameters(self):
        pass

    def compute(self,g,p,c,f):
        raise NotImplementedError

    def processAlgorithm(self,p,c,f):
        ds=self.load(p,"ANGLE",c)
        g=Graph(ds,f)
        vals=self.compute(g,p,c,f)
        path=self.parameterAsOutputLayer(p,"OUTPUT",c)
        new_grid(path,ds,vals.reshape(g.mask.shape),g.mask,self.unit,self.displayName(),f)
        return {"OUTPUT":path}

    def point(self,key,g,p,c):
        return g.cell(self.parameterAsPoint(p,key,c,qcrs(g.ds)))


class UpFraction(GraphTool):
    unit="fraction"
    def name(self): return "upslope_fraction"
    def displayName(self): return "Fraction of each cell reaching an outlet"
    def shortHelpString(self): return "Trace upstream from one valid outlet. A flow branch leaving the valid-angle grid is lost without renormalization. Outlet = 1."
    def parameters(self): self.addParameter(QgsProcessingParameterPoint("OUTLET","Outlet location"))
    def compute(self,g,p,c,f):
        outlet=self.point("OUTLET",g,p,c)
        values=np.zeros(g.size)
        values[outlet]=1.
        for i,u in enumerate(reversed(g.order)):
            if i%4096==0: check_cancel(f)
            if u!=outlet: values[u]=math.fsum(w*values[v] for v,w,_ in g.links(u))
        return values


class DownInfluence(GraphTool):
    unit="fraction"
    def name(self): return "downslope_influence"
    def displayName(self): return "Downstream influence of one source"
    def shortHelpString(self): return "Inject one unit at a source cell; output the fraction passing each valid cell. Splits are propagated and reconverging fractions are added."
    def parameters(self): self.addParameter(QgsProcessingParameterPoint("SOURCE","Seed source location"))
    def compute(self,g,p,c,f):
        values=np.zeros(g.size)
        values[self.point("SOURCE",g,p,c)]=1.
        for i,u in enumerate(g.order):
            if i%4096==0: check_cancel(f)
            for v,w,_ in g.links(u): values[v]+=values[u]*w
        return values


class LongestUpstream(GraphTool):
    unit="m"
    def name(self): return "longest_upstream"
    def displayName(self): return "Longest upstream connected flow path"
    def shortHelpString(self): return "Maximum distance from an upstream valid cell. Any positive fraction is a connected edge; steps use centre-to-centre projected lengths."
    def compute(self,g,p,c,f):
        values=np.zeros(g.size)
        for i,u in enumerate(g.order):
            if i%4096==0: check_cancel(f)
            for v,_,length in g.links(u): values[v]=max(values[v],values[u]+length)
        return values


class ExpectedDistance(GraphTool):
    unit="m"
    def name(self): return "expected_distance"
    def displayName(self): return "Fraction-weighted distance to network exit"
    def shortHelpString(self): return "Expected travel distance inside the valid-angle graph; a branch that leaves the graph contributes zero further distance. Does not include the step to an invalid/outside cell."
    def compute(self,g,p,c,f):
        values=np.zeros(g.size)
        for i,u in enumerate(reversed(g.order)):
            if i%4096==0: check_cancel(f)
            values[u]=math.fsum(w*(length+values[v]) for v,w,length in g.links(u))
        return values


class WeightedAccum(GraphTool):
    unit=""
    def name(self): return "weighted_accumulation"
    def displayName(self): return "D∞ weighted contributing accumulation"
    def shortHelpString(self): return "Route nonnegative weights through the valid-angle grid. Each valid cell contributes its supplied value. Output has the weight raster's units, not specific catchment area."
    def parameters(self): self.add_raster("WEIGHTS","Nonnegative weights, same grid")
    def compute(self,g,p,c,f):
        ds=self.load(p,"WEIGHTS",c)
        same_grid(g.ds,ds)
        v,m=read_grid(ds)
        if not m[g.mask].all() or (v[g.mask]<0).any():
            raise QgsProcessingException("Every valid angle cell needs a nonnegative weight.")
        self.unit=ds.GetRasterBand(1).GetUnitType() or ""
        values=np.where(g.mask,v,0.).ravel()
        with np.errstate(over="ignore",invalid="ignore"):
            for i,u in enumerate(g.order):
                if i%4096==0: check_cancel(f)
                for v,w,_ in g.links(u): values[v]+=values[u]*w
        return values


class SnapOutlets(Post):
    def name(self): return "snap_outlets"
    def displayName(self): return "Snap outlets to high-contributing cells"
    def shortHelpString(self): return "For each point, select the largest valid contributing area above threshold within a circular radius. Tie: nearest, then row and column. Unmatched points keep their original locations."
    def initAlgorithm(self,config=None):
        self.add_raster("AREA","Catchment area raster")
        self.addParameter(QgsProcessingParameterFeatureSource("POINTS","Outlet points",[QgsProcessing.TypeVectorPoint]))
        for k,n,v in (("RADIUS","Maximum search distance (m)",30),("MIN_AREA","Minimum area in raster's declared units",0)):
            self.addParameter(QgsProcessingParameterNumber(k,n,QgsProcessingParameterNumber.Double,v,minValue=0))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Snapped outlets",QgsProcessing.TypeVectorPoint))
        self.addOutput(QgsProcessingOutputNumber("MATCHED","Snapped points"))

    def processAlgorithm(self,p,c,f):
        ds=self.load(p,"AREA",c)
        width=metre_square(ds)
        crs=qcrs(ds)
        a,m=read_grid(ds)
        pts=self.parameterAsSource(p,"POINTS",c)
        if pts is None or not pts.sourceCrs().isValid():
            raise QgsProcessingException("Supply points with a valid CRS.")
        rad=self.parameterAsDouble(p,"RADIUS",c)
        minimum=self.parameterAsDouble(p,"MIN_AREA",c)
        if not all(math.isfinite(x) and x>=0 for x in (rad,minimum)):
            raise QgsProcessingException("Use finite nonnegative parameters.")
        gt=affine(ds)
        inv=gdal.InvGeoTransform(gt)
        flds=fields((("source_id","LongLong"),("row","Int"),("col","Int"),("snap_m","Double"),("area","Double"),("status","QString")))
        sink,dest=self.parameterAsSink(p,"OUTPUT",c,flds,QgsWkbTypes.Point,crs)
        if sink is None:
            raise QgsProcessingException("Could not create output sink.")
        matched=0
        for ft in pts.getFeatures(QgsFeatureRequest().setDestinationCrs(crs,c.transformContext())):
            check_cancel(f)
            geom=ft.geometry()
            if geom.isEmpty() or geom.isMultipart():
                raise QgsProcessingException("Use nonempty single points.")
            pt=geom.asPoint()
            cx,cy=gdal.ApplyGeoTransform(inv,pt.x(),pt.y())
            r=rad/width
            y0,y1=max(0,math.ceil(cy-r-0.5)),min(ds.RasterYSize-1,math.floor(cy+r-0.5))
            x0,x1=max(0,math.ceil(cx-r-0.5)),min(ds.RasterXSize-1,math.floor(cx+r-0.5))
            candidate=None
            if x0<=x1 and y0<=y1:
                s=np.s_[y0:y1+1,x0:x1+1]
                Y,X=np.mgrid[y0:y1+1,x0:x1+1]
                dist=np.hypot(X+0.5-cx,Y+0.5-cy)*width
                good=m[s]&(a[s]>=minimum)&(dist<=rad)
                if np.any(good):
                    vals=a[s][good]; xx=X[good]; yy=Y[good]; dd=dist[good]
                    i=np.lexsort((xx,yy,dd,-vals))[0]
                    candidate=(int(yy[i]),int(xx[i]),float(dd[i]),float(vals[i]))
            if candidate:
                y,x,delta,value=candidate
                gx,gy=gdal.ApplyGeoTransform(gt,x+0.5,y+0.5)
                feature(sink,flds,QgsGeometry.fromPointXY(QgsPointXY(gx,gy)),[ft.id(),y,x,delta,value,"snapped"])
                matched+=1
            else:
                feature(sink,flds,geom,[ft.id(),None,None,None,None,"unmatched"])
        sink.finalize()
        f.setProgress(100)
        return {"OUTPUT":dest,"MATCHED":matched}
