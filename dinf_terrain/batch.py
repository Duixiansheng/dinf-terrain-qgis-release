"""Batch the original paper pipeline with an auditable per-file manifest."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import processing
from qgis.core import (
    QgsProcessingException, QgsProcessingMultiStepFeedback, QgsProcessingOutputNumber,
    QgsProcessingParameterBoolean, QgsProcessingParameterFile, QgsProcessingParameterFolderDestination,
    QgsProcessingParameterString,
)
from .routing_tools import Post


def sha(path,feedback):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            if feedback.isCanceled():
                raise QgsProcessingException("Canceled while hashing.")
            h.update(block)
    return h.hexdigest()


class Batch(Post):
    def name(self): return "batch_run"
    def displayName(self): return "Batch D∞ runs with input and output manifest"
    def shortHelpString(self): return "Process local GeoTIFFs in one folder (not recursive). Track settings, engine and input SHA-256, outputs and failures. One bad DEM does not stop the remaining jobs."
    def initAlgorithm(self,config=None):
        self.addParameter(QgsProcessingParameterFile("INPUT","Folder of input DEMs",behavior=QgsProcessingParameterFile.Folder))
        self.addParameter(QgsProcessingParameterString("BIN","Absolute TauDEM executable folder"))
        self.addParameter(QgsProcessingParameterBoolean("FILL","Fill depressions",True))
        self.addParameter(QgsProcessingParameterBoolean("EDGES","Check edge contamination",True))
        self.addParameter(QgsProcessingParameterFolderDestination("FOLDER","New output folder"))
        self.addOutput(QgsProcessingOutputNumber("PASSED","Successful DEMs"))
        self.addOutput(QgsProcessingOutputNumber("FAILED","Failed DEMs"))

    def processAlgorithm(self,p,c,f):
        from .provider import executable
        inputs=Path(self.parameterAsFile(p,"INPUT",c))
        sources=sorted((a for a in inputs.iterdir() if a.is_file() and a.suffix.lower() in (".tif",".tiff")),key=lambda x:x.name)
        if not 1<=len(sources)<=100:
            raise QgsProcessingException("Batch accepts 1–100 GeoTIFFs in the input folder.")
        dest=Path(self.parameterAsString(p,"FOLDER",c)).absolute()
        if dest.exists():
            raise QgsProcessingException("Choose a new output folder.")
        dest.parent.mkdir(parents=True,exist_ok=True)
        bindir=Path(self.parameterAsString(p,"BIN",c))
        fill=self.parameterAsBool(p,"FILL",c)
        edges=self.parameterAsBool(p,"EDGES",c)
        names=["dinfflowdir","areadinf"]+(["pitremove"] if fill else [])
        engine={n:sha(executable(bindir,n),f) for n in names}
        tracker=QgsProcessingMultiStepFeedback(len(sources),f)
        records=[]
        with tempfile.TemporaryDirectory(prefix=".dinf-batch-",dir=dest.parent) as temp:
            root=Path(temp)/"results"
            root.mkdir()
            for i,dem in enumerate(sources):
                if f.isCanceled():
                    raise QgsProcessingException("Batch canceled; outputs were not published.")
                tracker.setCurrentStep(i)
                folder=root/f"dem_{i+1:03d}"
                row={"input":dem.name}
                try:
                    row["input_sha256"]=sha(dem,f)
                    report=processing.run("dinfterrain:flow_and_area",{"DEM":str(dem),"BIN":str(bindir),"FILL":fill,
                        "EDGES":edges,"FOLDER":str(folder)},context=c,feedback=tracker,is_child_algorithm=True)
                    if row["input_sha256"]!=sha(dem,f):
                        raise QgsProcessingException("DEM changed during this run.")
                    row["outputs"]={k:{"path":str(Path(report[k]).relative_to(root)),
                                   "sha256":sha(Path(report[k]),f)} for k in ("ANGLE","SLOPE","AREA")}
                    row["status"]="passed"
                except (QgsProcessingException,OSError) as error:
                    if f.isCanceled():
                        raise QgsProcessingException("Batch canceled; outputs were not published.") from error
                    if folder.exists():
                        shutil.rmtree(folder)
                    row["status"]="failed"
                    row["error"]=str(error).replace(str(inputs),"<input-folder>").replace(str(root),"<outputs>").replace(str(bindir),"<taudem-bin>")[:1000]
                records.append(row)
            if f.isCanceled():
                raise QgsProcessingException("Batch canceled; outputs were not published.")
            (root/"manifest.json").write_text(json.dumps({"plugin_version":"0.2.0","parameters":{"fill":fill,"edges":edges},
                "engine_sha256":engine,"runs":records},ensure_ascii=False,indent=2)+"\n",encoding="utf8")
            try:
                root.rename(dest)
            except OSError as e:
                raise QgsProcessingException(f"Could not publish results: {e}") from e
        passed=sum(row["status"]=="passed" for row in records)
        f.setProgress(100)
        return {"FOLDER":str(dest),"PASSED":passed,"FAILED":len(records)-passed}
