"""Zona de cómputo, grilla, DEM y clutter (con respaldo sintético si no se cargan capas reales)."""
import json
import numpy as np
import pyproj
from scipy.ndimage import gaussian_filter
from . import params as P

class Zone:
    def __init__(self, polygon_geojson=None, res_m=P.RES_M, seed=7):
        self.res = res_m
        self.tr = pyproj.Transformer.from_crs(4326, P.EPSG_UTM, always_xy=True)
        self.inv = pyproj.Transformer.from_crs(P.EPSG_UTM, 4326, always_xy=True)
        cx, cy = self.tr.transform(P.CENTER_LON, P.CENTER_LAT)
        self.cx, self.cy = cx, cy
        self.poly = None
        if polygon_geojson:
            from shapely.geometry import shape
            from shapely.ops import transform
            gj = json.load(open(polygon_geojson))
            geom = gj["features"][0]["geometry"] if "features" in gj else gj
            self.poly = transform(lambda x, y, z=None: self.tr.transform(x, y), shape(geom))
            minx, miny, maxx, maxy = self.poly.bounds
        else:
            half = np.sqrt(P.AREA_KM2) * 1000 / 2
            minx, miny, maxx, maxy = cx - half, cy - half, cx + half, cy + half
        self.bounds = (minx, miny, maxx, maxy)
        nx = int(np.ceil((maxx - minx) / res_m)); ny = int(np.ceil((maxy - miny) / res_m))
        self.nx, self.ny = nx, ny
        xs = minx + (np.arange(nx) + 0.5) * res_m
        ys = maxy - (np.arange(ny) + 0.5) * res_m            # fila 0 = norte
        self.XX, self.YY = np.meshgrid(xs, ys)
        if self.poly is not None:
            from shapely import contains_xy
            self.valid = contains_xy(self.poly, self.XX, self.YY)
        else:
            self.valid = np.ones((ny, nx), bool)
        self.X, self.Y = self.XX[self.valid], self.YY[self.valid]
        self.n = self.X.size
        self.area_km2 = self.n * (res_m / 1000) ** 2
        self.rng = np.random.default_rng(seed)
        self.dem2d = np.full((ny, nx), 30.0)               # Chiclayo ≈ 30 msnm (llanura costera)
        self.dem_real = False
        self.clutter2d = None
        self.clutter_real = False

    def to_grid(self, vec, fill=np.nan):
        g = np.full((self.ny, self.nx), fill, dtype=float)
        g[self.valid] = vec
        return g

    def extent_km(self):
        minx, miny, maxx, maxy = self.bounds
        return [(minx - self.cx) / 1000, (maxx - self.cx) / 1000, (miny - self.cy) / 1000, (maxy - self.cy) / 1000]

    def _load_raster(self, path, resampling="nearest"):
        import rasterio
        from rasterio.warp import reproject, Resampling
        from rasterio.transform import from_origin
        minx, miny, maxx, maxy = self.bounds
        dst = np.zeros((self.ny, self.nx), dtype="float32")
        dst_tr = from_origin(minx, maxy, self.res, self.res)
        with rasterio.open(path) as src:
            reproject(source=rasterio.band(src, 1), destination=dst, src_transform=src.transform, src_crs=src.crs,
                      dst_transform=dst_tr, dst_crs=f"EPSG:{P.EPSG_UTM}",
                      resampling=getattr(Resampling, resampling))
        return dst

    def load_dem(self, path):
        self.dem2d = self._load_raster(path, "bilinear").astype(float)
        self.dem_real = True

    def load_clutter(self, path):
        """GeoTIFF con códigos 1..4 (1=urbano denso, 2=urbano, 3=suburbano, 4=abierto)."""
        self.clutter2d = np.clip(np.rint(self._load_raster(path)), 1, 4).astype(int)
        self.clutter_real = True

    def synth_clutter(self):
        """Clutter SINTÉTICO (marcador de posición): anillos concéntricos con borde irregular. Reemplazar por capa real."""
        half = np.sqrt(self.area_km2) * 1000 / 2
        r = np.hypot(self.XX - self.cx, self.YY - self.cy) / half
        noise = gaussian_filter(self.rng.standard_normal(r.shape), 700 / self.res)
        noise = noise / noise.std()
        rr = r + 0.10 * noise
        c = np.where(rr < 0.20, 1, np.where(rr < 0.55, 2, np.where(rr < 0.85, 3, 4)))
        self.clutter2d = c.astype(int)

    def clutter(self):
        if self.clutter2d is None:
            self.synth_clutter()
        return self.clutter2d[self.valid]

    def dem(self):
        return self.dem2d[self.valid]

    def lonlat(self, x, y):
        return self.inv.transform(x, y)
