# Planificación 4G/5G de Chiclayo — simulador RF en Python (sustituto de Atoll)

## Qué hace
`run_all.py` ejecuta todo el flujo y deja los resultados en `salida/`:
1. Lee el Excel (`Link_Budget_Chiclayo_4G_5G.xlsx`) y comprueba que el radio de celda de Python coincide con el del Excel.
2. Coloca N sitios (N = sitios finales del Excel) en malla hexagonal sobre la zona de cómputo (85 km²), 3 sectores por sitio.
3. Simula RSRP, RSRQ, SINR y tasa pico DL (4G: COST-231 Hata, 3GPP 38.901 antenas; 5G: 3GPP TR 38.901 UMa NLOS), con sombreado log-normal,
   pérdidas por clutter, difracción con DEM (si hay DEM real) y pérdidas O2I (3GPP baja pérdida).
4. Optimiza tilt y azimut de cada sector (búsqueda local) y evalúa un escenario de densificación.
5. Planifica PCI (sin colisión ni confusión; minimiza mod 3 y mod 30), raíces PRACH Zadoff-Chu con Ncs, y Tracking Areas (TA/TAL).
6. Exporta mapas (PNG), histogramas, GeoTIFF y GeoJSON (abrir en QGIS) y el anexo Excel con la tabla de parámetros de ingeniería.

## Cómo ejecutarlo
    pip install numpy scipy matplotlib openpyxl rasterio pyproj shapely
    python run_all.py                       # usa capas sintéticas (marcador de posición)
    python run_all.py --dem datos/dem_zona.tif --clutter datos/clutter.tif --polygon datos/zona.geojson

## IMPORTANTE: capas reales
Sin `--dem`/`--clutter`/`--polygon` el programa usa DEM plano (30 m), clutter SINTÉTICO y un cuadrado de 85 km² centrado en la Plaza de Armas.
Esos resultados son PRELIMINARES. Para el informe final:
- DEM: SRTM 30 m, tile S07W080 (USGS EarthExplorer / OpenTopography / Copernicus DEM). Guardar como GeoTIFF.
- Clutter: GeoTIFF con códigos 1 = urbano denso, 2 = urbano, 3 = suburbano, 4 = abierto/agrícola (se puede construir en QGIS con ESA WorldCover u OpenStreetMap: edificios y uso de suelo).
- Zona: GeoJSON (WGS84) con el polígono de Chiclayo metropolitano (Chiclayo + José Leonardo Ortiz + La Victoria), ajustado a ≈ 85 km².

## Parámetros editables
Todo está en `rfplan/params.py` (debe coincidir con la hoja `Datos_Entrada` del Excel). Tabla de clutter: `CLUTTER` en el mismo archivo.

## Estructura
- `rfplan/params.py` parámetros · `geo.py` zona/DEM/clutter · `sites.py` malla de sitios · `sim.py` propagación y KPIs
- `rfplan/optimize.py` tilt/azimut · `densify.py` sitios de relleno · `radioplan.py` PCI, PRACH, TA · `report.py` figuras y GIS

## Versión con datos reales (carpeta datos/)
- dem_zona.tif: SRTM 30 m (tile S07W080) recortado a la zona + 4 km de margen (el DEM completo pesa 51 MB y no se incluye; los resultados de PCI/PRACH/TA son idénticos). zona.geojson: huella urbana ≈ 85 km². clutter.tif: clases 1–4 derivadas de ESA WorldCover 2021 (+ edificios OSM como apoyo).
- Ejecución: python run_all.py --dem datos/dem_zona.tif --clutter datos/clutter.tif --polygon datos/zona.geojson
- La carpeta salida/ contiene los resultados de esa corrida (los del informe).
