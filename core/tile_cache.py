"""
卫星地图/电子地图离线瓦片代理与预缓存管理器。
支持 Esri 全球卫星图 (esri_sat)、高德卫星图 (gaode_sat)、OpenStreetMap (osm)。
瓦片缓存在本地 tile_cache/<source>/<z>/<x>/<y>.png，室外无外网时仍可秒级加载缓存湖区卫星图。
"""
import math
import os
import urllib.request
from typing import Dict, Optional, Tuple


TILE_SOURCES = {
    "esri_sat": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    "gaode_sat": "https://webst01.is.autonavi.com/appmaptile?style=6&x={x}&y={y}&z={z}",
    "osm": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
}


def latlon_to_tile_xy(lat: float, lon: float, zoom: int) -> Tuple[int, int]:
    lat_rad = math.radians(max(-85.0511, min(85.0511, lat)))
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


class TileCacheManager:
    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def _tile_path(self, source: str, z: int, x: int, y: int) -> str:
        return os.path.join(self.cache_dir, source, str(z), str(x), f"{y}.png")

    def get_tile_bytes(self, source: str, z: int, x: int, y: int, timeout: float = 5.0) -> Optional[bytes]:
        if source not in TILE_SOURCES or not (1 <= z <= 19):
            return None
        path = self._tile_path(source, z, x, y)
        if os.path.isfile(path) and os.path.getsize(path) > 100:
            with open(path, "rb") as f:
                return f.read()
        url = TILE_SOURCES[source].format(z=z, x=x, y=y)
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "USVFormationGCS/2.0 (Educational Lake Trial)",
                "Accept": "image/png,image/jpeg,*/*",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if data and len(data) > 100:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(data)
                return data
        except Exception:
            return None
        return None

    def prefetch_area(
        self,
        lat: float,
        lon: float,
        source: str = "esri_sat",
        zooms: Tuple[int, ...] = (16, 17, 18),
        radius_tiles: int = 2,
    ) -> Dict[str, int]:
        if source not in TILE_SOURCES:
            raise ValueError(f"不支持的地图源: {source}")
        cached = 0
        downloaded = 0
        failed = 0
        for z in zooms:
            cx, cy = latlon_to_tile_xy(lat, lon, int(z))
            for dx in range(-radius_tiles, radius_tiles + 1):
                for dy in range(-radius_tiles, radius_tiles + 1):
                    tx, ty = cx + dx, cy + dy
                    path = self._tile_path(source, int(z), tx, ty)
                    if os.path.isfile(path) and os.path.getsize(path) > 100:
                        cached += 1
                        continue
                    data = self.get_tile_bytes(source, int(z), tx, ty, timeout=4.0)
                    if data:
                        downloaded += 1
                    else:
                        failed += 1
        return {"cached": cached, "downloaded": downloaded, "failed": failed}

    def stats(self) -> Dict[str, int]:
        total_files = 0
        total_bytes = 0
        for root, _, files in os.walk(self.cache_dir):
            for fn in files:
                if fn.endswith(".png"):
                    total_files += 1
                    total_bytes += os.path.getsize(os.path.join(root, fn))
        return {"cached_tiles": total_files, "size_kb": round(total_bytes / 1024.0, 1)}
