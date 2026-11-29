"""Recalcula geo_chile_v24.csv y geo_chile_v3.csv (no hace falta: ya vienen calculados).

Necesita, en esta carpeta:
- meta_v24.tflite: BirdNET_GLOBAL_6K_V2.4_MData_Model_V2_FP16.tflite, de
  https://github.com/birdnet-team/BirdNET-Analyzer/tree/v1.5.1/birdnet_analyzer/checkpoints/V2.4
- geo3.onnx: https://github.com/birdnet-team/geomodel/releases/download/v3.0.4/BirdNET+_Geomodel_V3.0.4_Global_14K_FP32.onnx
- pip install "geopandas<1.0" onnxruntime ai-edge-litert   (en Windows, cambiar ai_edge_litert por tensorflow.lite)

Lista Chile con los geomodelos de BirdNET 2.4 y BirdNET+ V3.0.

Recorre una grilla de puntos sobre Chile continental (más islas oceánicas)
y las 48 semanas del año, y guarda para cada especie el puntaje máximo y la
fracción de celdas donde supera el umbral.
"""
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from ai_edge_litert.interpreter import Interpreter
import onnxruntime as ort

STEP = 0.25          # grados
THRESH = 0.03        # umbral por defecto de BirdNET-Analyzer y de birdnet

world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
chile = world[world.name == "Chile"].geometry.iloc[0].buffer(0.15)

pts = []
for lat in np.arange(-56.0, -17.0, STEP):
    for lon in np.arange(-76.0, -66.0, STEP):
        if chile.contains(Point(lon, lat)):
            pts.append((lat, lon, "continental"))

islas = {
    "Juan Fernández": [(-33.64, -78.83), (-33.77, -80.78)],
    "Desventuradas": [(-26.29, -80.08)],
    "Rapa Nui": [(-27.12, -109.35)],
    "Salas y Gómez": [(-26.47, -105.36)],
}
for nombre, lst in islas.items():
    for lat, lon in lst:
        pts.append((lat, lon, nombre))
pts = pd.DataFrame(pts, columns=["lat", "lon", "zona"])


def macrozona(lat, zona):
    if zona != "continental":
        return zona
    if lat > -26: return "Norte Grande"
    if lat > -32: return "Norte Chico"
    if lat > -38: return "Centro"
    if lat > -44: return "Sur"
    return "Austral"


pts["macrozona"] = [macrozona(a, z) for a, z in zip(pts.lat, pts.zona)]
pts.to_csv("grilla_chile.csv", index=False)
print("puntos:", len(pts), pts.macrozona.value_counts().to_dict())

weeks = np.arange(1, 49, dtype=np.float32)

# ---------- BirdNET 2.4 (TFLite) ----------
lab24 = [l.strip() for l in open("v24_labels.txt", encoding="utf-8")]
it = Interpreter("meta_v24.tflite")
inp = it.get_input_details()[0]["index"]
out = it.get_output_details()[0]["index"]
it.resize_tensor_input(inp, [49, 3]); it.allocate_tensors()
S24 = np.zeros((len(pts), len(lab24)), dtype=np.float32)      # máx. semanal
S24yr = np.zeros_like(S24)                                    # semana = -1
for k, (lat, lon) in enumerate(zip(pts.lat, pts.lon)):
    x = np.c_[np.full(49, lat), np.full(49, lon), np.r_[weeks, -1]].astype(np.float32)
    it.set_tensor(inp, x); it.invoke(); p = it.get_tensor(out)
    S24[k] = p[:48].max(0); S24yr[k] = p[48]
np.save("S24_weekmax.npy", S24); np.save("S24_yearround.npy", S24yr)

# ---------- BirdNET+ V3.0 geomodel (ONNX) ----------
lab3 = [l.rstrip("\n").split("\t") for l in open("v3_geo_labels.txt", encoding="utf-8")]
sess = ort.InferenceSession("geo3.onnx")
iname = sess.get_inputs()[0].name
S3 = np.zeros((len(pts), len(lab3)), dtype=np.float32)
for k, (lat, lon) in enumerate(zip(pts.lat, pts.lon)):
    x = np.c_[np.full(48, lat), np.full(48, lon), weeks].astype(np.float32)
    p = sess.run(None, {iname: x})[0]
    S3[k] = p.max(0)
np.save("S3_weekmax.npy", S3)


def resumen(S, labels, prefijo):
    cont = (pts.zona == "continental").values
    df = pd.DataFrame({"label": labels})
    df[f"{prefijo}_max"] = S.max(0)
    df[f"{prefijo}_frac_celdas"] = (S[cont] >= THRESH).mean(0)
    for mz in pts.macrozona.unique():
        m = (pts.macrozona == mz).values
        df[f"{prefijo}_{mz}"] = S[m].max(0)
    return df


r24 = resumen(S24, lab24, "v24")
r24["v24_yr_max"] = S24yr.max(0)
r24[["sci", "com_en"]] = r24.label.str.split("_", n=1, expand=True)
r24.to_csv("geo_v24_todas.csv", index=False)

r3 = resumen(S3, ["\t".join(l) for l in lab3], "v3")
r3["code"] = [l[0] for l in lab3]; r3["sci"] = [l[1] for l in lab3]
r3["com_en"] = [l[2] if len(l) > 2 else "" for l in lab3]
r3.to_csv("geo_v3_todas.csv", index=False)

print("v2.4 especies >= umbral en algún punto/semana:", (r24.v24_max >= THRESH).sum())
print("v2.4 año completo (semana -1):", (r24.v24_yr_max >= THRESH).sum())
print("V3.0 etiquetas >= umbral:", (r3.v3_max >= THRESH).sum())
