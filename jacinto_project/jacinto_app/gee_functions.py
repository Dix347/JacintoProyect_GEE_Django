import ee
import os
import pandas as pd
from datetime import datetime
import calendar
import geopandas as gpd
import folium
from django.db import connection, transaction
import matplotlib
matplotlib.use('Agg') # Usar el backend 'Agg' para evitar problemas con el hilo principal de la GUI
import matplotlib.pyplot as plt
import base64
from io import BytesIO
from sklearn.ensemble import RandomForestRegressor # Importar Random Forest Regressor
import numpy as np # Necesario para np.sin y np.cos
from jacinto_app.models import AOI, MonthlyData # Importar los modelos

# Configuración de GEE (se inicializará una vez en Django)
# ee.Authenticate() # Esto no debe ejecutarse en cada solicitud web
# ee.Initialize(project='animated-moon-464300-d0') # Se inicializará en settings o al inicio de la app

OUTPUT_DIR = 'results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

NDVI_LABEL = "índice de vegetación (NDVI)"
NDVI_LABEL_TITLE = "Índice de vegetación (NDVI)"

def ensure_monthly_data_table():
    # Garantiza que la tabla exista incluso si las migraciones no se han aplicado.
    with connection.cursor() as cursor:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS monthly_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                aoi_id INTEGER NOT NULL,
                year INTEGER NOT NULL,
                month INTEGER NOT NULL,
                ndvi_mean REAL,
                temp_mean_c REAL,
                precip_total_mm REAL,
                dewpoint_mean_c REAL,
                date_str TEXT NOT NULL,
                season TEXT,
                UNIQUE(user_id, aoi_id, year, month),
                FOREIGN KEY(user_id) REFERENCES auth_user(id) ON DELETE CASCADE,
                FOREIGN KEY(aoi_id) REFERENCES jacinto_app_aoi(id) ON DELETE CASCADE
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_monthly_data_date_str
            ON monthly_data(date_str)
        """)

ensure_monthly_data_table()

def month_range_bounds(start_year, start_month, end_year, end_month):
    """
    Devuelve las fechas exactas (primer y último día) para el rango de meses solicitado.
    """
    start_date = datetime(start_year, start_month, 1)
    last_day = calendar.monthrange(end_year, end_month)[1]
    end_date = datetime(end_year, end_month, last_day)
    return start_date, end_date

def load_cached_monthly_dataframe(user_id, aoi_id, start_year, start_month, end_year, end_month):
    """
    Recupera los registros almacenados en monthly_data para un usuario/AOI y rango de meses específico.
    """
    start_date, end_date = month_range_bounds(start_year, start_month, end_year, end_month)
    start_str = start_date.strftime('%Y-%m-%d')
    end_str = end_date.strftime('%Y-%m-%d')

    fields = [
        'id', 'user_id', 'aoi_id', 'year', 'month',
        'ndvi_mean', 'temp_mean_c', 'precip_total_mm',
        'dewpoint_mean_c', 'date_str', 'season'
    ]
    queryset = (
        MonthlyData.objects
        .filter(user_id=user_id, aoi_id=aoi_id, date_str__gte=start_str, date_str__lte=end_str)
        .order_by('year', 'month')
        .values(*fields)
    )
    df_results = pd.DataFrame.from_records(queryset)
    if not df_results.empty:
        df_results['date'] = pd.to_datetime(df_results['date_str'])
        if 'season' not in df_results or df_results['season'].isnull().any():
            df_results['season'] = df_results['month'].apply(get_season)
    return df_results

def _clean_numeric(value):
    """
    Convierte valores numéricos a float y reemplaza NaN por None.
    """
    if value is None:
        return None
    if isinstance(value, np.floating):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, np.integer):
        return float(value)
    if isinstance(value, float):
        if np.isnan(value):
            return None
        return value
    if isinstance(value, int):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

FEATURE_COLUMNS = ['ndvi_prev', 'temp_mean_c', 'precip_total_mm', 'month_sin', 'month_cos', 'year_scaled']

def _prepare_training_dataframe(df):
    """
    Prepara el conjunto de entrenamiento agregando características temporales y rezagos.
    """
    if df.empty:
        return pd.DataFrame(), FEATURE_COLUMNS

    df = df.sort_values('date').reset_index(drop=True)
    df['ndvi_prev'] = df['ndvi_mean'].shift(1)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    min_year = df['year'].min()
    max_year = df['year'].max()
    year_range = max(1, max_year - min_year)
    df['year_scaled'] = (df['year'] - min_year) / year_range

    df_model = df.dropna(subset=FEATURE_COLUMNS + ['ndvi_mean']).copy()
    return df_model, FEATURE_COLUMNS

def _simulate_future_climate(df_history, months_ahead=3):
    """
    Genera una proyección simple del clima a partir de promedios recientes.
    """
    if df_history.empty:
        return pd.DataFrame()

    last_date = df_history['date'].max()
    baseline_temp = df_history['temp_mean_c'].tail(12).mean()
    baseline_precip = df_history['precip_total_mm'].tail(12).mean()

    rows = []
    for offset in range(1, months_ahead + 1):
        future_date = last_date + pd.DateOffset(months=offset)
        rows.append({
            'date': future_date,
            'temp_mean_c': baseline_temp,
            'precip_total_mm': baseline_precip,
            'month': future_date.month,
            'year': future_date.year,
        })
    df_future = pd.DataFrame(rows)
    df_future['month_sin'] = np.sin(2 * np.pi * df_future['month'] / 12)
    df_future['month_cos'] = np.cos(2 * np.pi * df_future['month'] / 12)

    min_year = df_history['year'].min()
    max_year = df_history['year'].max()
    year_range = max(1, max_year - min_year)
    df_future['year_scaled'] = (df_future['year'] - min_year) / year_range
    df_future['year_scaled'] = df_future['year_scaled'].clip(lower=0, upper=1)
    return df_future

def _forecast_future_ndvi(model, df_history, months_ahead=3):
    """
    Genera predicciones autoregresivas utilizando el último valor de NDVI como punto de partida.
    """
    if df_history.empty:
        return pd.DataFrame()

    df_future = _simulate_future_climate(df_history, months_ahead=months_ahead)
    if df_future.empty:
        return pd.DataFrame()

    last_ndvi = df_history['ndvi_mean'].dropna()
    if last_ndvi.empty:
        return pd.DataFrame()

    prev_ndvi = last_ndvi.iloc[-1]
    predictions = []
    for _, row in df_future.iterrows():
        feature_row = pd.DataFrame([[
            prev_ndvi,
            row['temp_mean_c'],
            row['precip_total_mm'],
            row['month_sin'],
            row['month_cos'],
            row['year_scaled'],
        ]], columns=FEATURE_COLUMNS)
        predicted = model.predict(feature_row)[0]
        predictions.append({'date': row['date'], 'ndvi_predicted': predicted})
        prev_ndvi = predicted

    return pd.DataFrame(predictions)

def load_aoi(file_path):
    """
    Lee AOI con GeoPandas, lo reproyecta a WGS84 (EPSG:4326) y devuelve ee.Geometry.
    Soporta Polygon o MultiPolygon (usa el primero).
    """
    gdf = gpd.read_file(file_path)
    if gdf.crs is None or gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    geom = gdf.geometry.iloc[0]

    def polygon_from(poly):
        coords = list(poly.exterior.coords)
        return ee.Geometry.Polygon(coords)

    if geom.geom_type == 'Polygon':
        return polygon_from(geom)
    elif geom.geom_type == 'MultiPolygon':
        poly = list(geom.geoms)[0]
        return polygon_from(poly)
    else:
        raise ValueError(f'Tipo de geometría no soportado: {geom.geom_type}')

def mask_clouds_s2_sr(image):
    """ Enmascara nubes en Sentinel-2 SR usando QA60 (bit10 clouds, bit11 cirrus). """
    qa = image.select('QA60')
    cloud_bit_mask  = 1 << 10
    cirrus_bit_mask = 1 << 11
    mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
    return image.updateMask(mask)

def add_indices(image):
    """ Añade NDVI y NDWI. """
    ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
    ndwi = image.normalizedDifference(['B3', 'B8']).rename('NDWI')
    return image.addBands([ndvi, ndwi])

def get_s2_collection(aoi, start_date, end_date):
    """ Colección Sentinel-2 SR filtrada y preprocesada (nubes + índices). """
    col = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
           .filterBounds(aoi)
           .filterDate(start_date, end_date)
           .map(mask_clouds_s2_sr)
           .map(add_indices))
    return col

def get_monthly_climate_stats(aoi, start_year, start_month, end_year, end_month, fast_mode=False):
    """
    Estadísticas mensuales de ERA5-Land:
      - Temperatura media a 2m (°C)
      - Punto de rocío medio a 2m (°C)
      - Precipitación total (mm)
    """
    climate_data = []
    current_system_year = datetime.now().year
    current_system_month = datetime.now().month

    for year in range(start_year, end_year + 1):
        months_to_process = []
        
        # Determinar el mes de inicio para el año actual del bucle
        month_start = 1
        if year == start_year:
            month_start = start_month
        
        # Determinar el mes de fin para el año actual del bucle
        month_end = 12
        if year == end_year:
            month_end = end_month
        
        # Ajustar el mes de fin si el año es el actual del sistema para evitar datos futuros
        if year == current_system_year:
            month_end = min(month_end, current_system_month)
        
        for m in range(month_start, month_end + 1):
            months_to_process.append(m)
        
        if fast_mode:
            months_to_process = [months_to_process[0]] if months_to_process else []

        for m in months_to_process:
            start = ee.Date.fromYMD(year, m, 1)
            end = start.advance(1, 'month')

            era5 = (ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR')
                    .filterBounds(aoi)
                    .filterDate(start, end))

            if era5.size().getInfo() == 0:
                print(f"No hay datos ERA5-Land para {year}-{m:02d}. Omitiendo.")
                continue

            temp_c = era5.select('temperature_2m').mean().subtract(273.15).rename('temp_mean_c')
            dew_c  = era5.select('dewpoint_temperature_2m').mean().subtract(273.15).rename('dewpoint_mean_c')
            precip_mm = era5.select('total_precipitation_sum').mean().multiply(1000).rename('precip_total_mm')

            clim = temp_c.addBands([dew_c, precip_mm])

            stats = clim.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=aoi,
                scale=1000,
                maxPixels=1e13,
                bestEffort=True
            ).getInfo() or {}

            if not all(k in stats for k in ['temp_mean_c','dewpoint_mean_c','precip_total_mm']):
                print(f"No hay clima para {year}-{m:02d}. Omitiendo.")
                continue

            climate_data.append({
                'year': year,
                'month': m,
                'temp_mean_c': stats['temp_mean_c'],
                'precip_total_mm': stats['precip_total_mm'],
                'dewpoint_mean_c': stats['dewpoint_mean_c']
            })
    return climate_data

def get_season(month):
    """Determina la estación del año para el hemisferio sur."""
    if not 1 <= month <= 12:
        return 'Desconocido'
    if month in (12, 1, 2):
        return 'Verano'
    if 3 <= month <= 5:
        return 'Otoño'
    if 6 <= month <= 8:
        return 'Invierno'
    return 'Primavera'

def monthly_composites_stats(col, aoi, start_date, end_date, fast_mode=False, gee_scale=20):
    """
    Calcula estadísticas mensuales (NDVI, temperatura, precipitación) sobre un AOI
    usando colecciones satelitales.
    """
    
    # Crear rango de fechas
    # Para incluir el mes final completo, no restamos 1 a la diferencia de meses.
    months = ee.List.sequence(0, ee.Date(end_date).difference(ee.Date(start_date), 'month'))
    
    def month_comp(m):
        start = ee.Date(start_date).advance(m, 'month')
        end = start.advance(1, 'month')

        # Colección filtrada en ese mes
        comp = col.filterDate(start, end).mean().clip(aoi)

        # Verificar si NDVI existe (server-side)
        band_names = comp.bandNames()
        has_ndvi = band_names.contains('NDVI')

        # Si no tiene NDVI → devolver null (se filtra después)
        return ee.Algorithms.If(
            has_ndvi,
            ee.Feature(None, {
                'date': start.format('YYYY-MM'),
                'ndvi_mean': comp.reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=aoi,
                    scale=gee_scale, # Usar la escala proporcionada
                    maxPixels=1e13
                ).get('NDVI')
            }),
            None
        )
    
    # Mapear sobre meses
    summaries = months.map(month_comp)
    summaries = ee.FeatureCollection(summaries) # No filtrar por notNull aquí, permitir que los meses sin datos tengan ndvi_mean como None
    
    # Convertir a lista de diccionarios Python
    summary_list_ee = summaries.getInfo()
    
    formatted_list = []
    for feature in summary_list_ee['features']:
        if feature and 'properties' in feature:
            props = feature['properties']
            # Convertir la fecha de 'YYYY-MM' a 'YYYY', 'MM'
            if 'date' in props:
                year_month = props['date'].split('-')
                props['year'] = int(year_month[0])
                props['month'] = int(year_month[1])
                del props['date'] # Eliminar la clave 'date' si ya no es necesaria
            formatted_list.append(props)

    return formatted_list

def run_gee_analysis(user_id, aoi_id, start_year, start_month, end_year, end_month, aoi_file, fast_mode=False, gee_scale=20):
    """
    Función principal para ejecutar el análisis de GEE, adaptada para Django.
    """
    extra_conclusions = []
    # Autenticación e inicialización de GEE (asegurarse de que se haga una vez por proceso o de forma segura)
    # ee.Authenticate() # No aquí
    # ee.Initialize(project='animated-moon-464300-d0') # No aquí

    # Fechas
    start_date_str = f"{start_year:04d}-{start_month:02d}-01"
    last_day_end_month = calendar.monthrange(end_year, end_month)[1]
    end_date_str = f"{end_year:04d}-{end_month:02d}-{last_day_end_month:02d}"

    # Cargar AOI
    aoi_obj = AOI.objects.get(id=aoi_id)
    aoi_gee_geometry = load_aoi(aoi_obj.file_path)
    print('AOI cargado.')

    # Colección Sentinel-2
    col = get_s2_collection(aoi_gee_geometry, start_date_str, end_date_str)
    print(f'Colección Sentinel-2 preparada para {start_date_str} a {end_date_str}.')

    # NDVI y Clima
    summary_list = monthly_composites_stats(col, aoi_gee_geometry, start_date_str, end_date_str, fast_mode, gee_scale)
    climate_summary_list = get_monthly_climate_stats(aoi_gee_geometry, start_year, start_month, end_year, end_month, fast_mode=fast_mode)

    df_ndvi = pd.DataFrame(summary_list)
    df_climate = pd.DataFrame(climate_summary_list)

    print(f"df_ndvi antes de merge: {df_ndvi.head()}")
    print(f"df_climate antes de merge: {df_climate.head()}")

    if not df_ndvi.empty and not df_climate.empty:
        df = pd.merge(df_ndvi, df_climate, on=['year','month'], how='left')
    elif not df_ndvi.empty:
        df = df_ndvi.copy()
        print("No se encontraron datos climáticos para el período seleccionado.")
    elif not df_climate.empty:
        df = df_climate.copy()
        print("No se encontraron datos del índice de vegetación para el período seleccionado.")
        extra_conclusions.append(
            f"Advertencia: No se encontraron datos del {NDVI_LABEL} para el período {start_year}-{start_month} a {end_year}-{end_month}. "
            "Tenga en cuenta que Sentinel-2 está disponible desde marzo de 2017 y la disponibilidad de imágenes sin nubes puede ser limitada en los primeros años."
        )
    else:
        df = pd.DataFrame()
        print("No se encontraron datos del índice de vegetación ni climáticos para el período seleccionado.")
        extra_conclusions.append(
            f"Advertencia: No se encontraron datos del {NDVI_LABEL} ni climáticos para el período {start_year}-{start_month} a {end_year}-{end_month}. "
            "Tenga en cuenta que Sentinel-2 está disponible desde marzo de 2017 y la disponibilidad de imágenes sin nubes puede ser limitada en los primeros años."
        )

    print(f"df_merged después de merge: {df.head()}")

    # Orden temporal correcto y guardado en SQLite
    if not df.empty:
        df = df.sort_values(['year','month']).reset_index(drop=True)
        df['date_str'] = df.apply(lambda r: f"{int(r['year']):04d}-{int(r['month']):02d}-01", axis=1)
        df['season'] = df['month'].apply(get_season)

        # Añadir user_id y aoi_id al DataFrame para el guardado
        df['user_id'] = user_id
        df['aoi_id'] = aoi_id

        rows = []
        for record in df.to_dict('records'):
            rows.append(MonthlyData(
                user_id=user_id,
                aoi_id=aoi_id,
                year=int(record['year']),
                month=int(record['month']),
                ndvi_mean=_clean_numeric(record.get('ndvi_mean')),
                temp_mean_c=_clean_numeric(record.get('temp_mean_c')),
                precip_total_mm=_clean_numeric(record.get('precip_total_mm')),
                dewpoint_mean_c=_clean_numeric(record.get('dewpoint_mean_c')),
                date_str=record['date_str'],
                season=record.get('season') or get_season(int(record['month']))
            ))

        start_date, end_date = month_range_bounds(start_year, start_month, end_year, end_month)
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')

        with transaction.atomic():
            (MonthlyData.objects
             .filter(user_id=user_id, aoi_id=aoi_id, date_str__gte=start_str, date_str__lte=end_str)
             .delete())
            if rows:
                MonthlyData.objects.bulk_create(rows, batch_size=500)
    else:
        print("No se generaron datos para el período seleccionado.")

    df_results = load_cached_monthly_dataframe(user_id, aoi_id, start_year, start_month, end_year, end_month)
    if df_results.empty:
        print("No se pudieron recuperar datos de la base de datos para el período seleccionado.")

    return generate_analysis_results_from_df(df_results, aoi_obj, initial_conclusions=extra_conclusions)
def generate_analysis_results_from_df(df_results, aoi_obj, initial_conclusions=None):
    """
    Genera el mapa, gráficos y conclusiones a partir de un DataFrame de resultados.
    """
    conclusions = list(initial_conclusions or [])
    map_html = None
    graphs = {}
    prediction_graph = None
    ndvi_max_image_url = None
    ndvi_min_image_url = None

    # Cargar AOI de GEE
    aoi = load_aoi(aoi_obj.file_path)

    # Generar mapa Folium
    m = folium.Map() # Inicializar sin ubicación ni zoom_start fijos

    # Obtener los límites del AOI para centrar el mapa
    aoi_bounds = aoi.bounds().getInfo()['coordinates'][0]
    min_lon = aoi_bounds[0][0]
    min_lat = aoi_bounds[0][1]
    max_lon = aoi_bounds[2][0]
    max_lat = aoi_bounds[2][1]

    # Ajustar el mapa a los límites del AOI
    m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]])

    folium.GeoJson(aoi.getInfo(), name='AOI').add_to(m)
    map_html = m._repr_html_()

    # Generar gráficos y convertirlos a base64
    if not df_results.empty and 'ndvi_mean' in df_results.columns:
        # Evolución del índice de vegetación
        plt.figure(figsize=(10,5))
        plt.plot(df_results['date'], df_results['ndvi_mean'], marker='o')
        plt.title(f"Evolución del {NDVI_LABEL} en el AOI ({df_results['date'].min().strftime('%Y-%m-%d')} a {df_results['date'].max().strftime('%Y-%m-%d')})")
        plt.xlabel("Fecha"); plt.ylabel(f"{NDVI_LABEL_TITLE}"); plt.grid(True)
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=75)
        plt.close()
        graphs['ndvi_evolution'] = base64.b64encode(buf.getvalue()).decode('utf-8')

        # Cambio mes a mes
        df_results['ndvi_change'] = df_results['ndvi_mean'].diff()

        # Cambio del índice de vegetación vs temperatura
        if 'temp_mean_c' in df_results.columns:
            plt.figure(figsize=(10,5))
            plt.scatter(df_results['temp_mean_c'], df_results['ndvi_change'])
            plt.title(f"Cambio del {NDVI_LABEL} vs temperatura media")
            plt.xlabel("Temperatura media (°C)"); plt.ylabel(f"Δ {NDVI_LABEL} mensual"); plt.grid(True)
            buf = BytesIO()
            plt.savefig(buf, format='png', dpi=75)
            plt.close()
            graphs['ndvi_temp_change'] = base64.b64encode(buf.getvalue()).decode('utf-8')

        # Cambio del índice de vegetación vs precipitación
        if 'precip_total_mm' in df_results.columns:
            plt.figure(figsize=(10,5))
            plt.scatter(df_results['precip_total_mm'], df_results['ndvi_change'])
            plt.title(f"Cambio del {NDVI_LABEL} vs precipitación mensual")
            plt.xlabel("Precipitación (mm)"); plt.ylabel(f"Δ {NDVI_LABEL} mensual"); plt.grid(True)
            buf = BytesIO()
            plt.savefig(buf, format='png', dpi=75)
            plt.close()
            graphs['ndvi_precip_change'] = base64.b64encode(buf.getvalue()).decode('utf-8')

    # Predicción con Random Forest
    if not df_results.empty and {'ndvi_mean', 'temp_mean_c', 'precip_total_mm'}.issubset(df_results.columns):
        df_model, feature_cols = _prepare_training_dataframe(df_results)
        if len(df_model) >= 5:
            model = RandomForestRegressor(n_estimators=200, random_state=42)
            X = df_model[feature_cols]
            y = df_model['ndvi_mean']
            model.fit(X, y)
            df_model['ndvi_predicted'] = model.predict(X)

            history_subset = df_results[['date', 'ndvi_mean', 'temp_mean_c', 'precip_total_mm', 'month', 'year']].dropna()
            df_future_predictions = _forecast_future_ndvi(model, history_subset, months_ahead=3)
            hist_predictions = pd.DataFrame({
                'date': df_model['date'],
                'ndvi': df_model['ndvi_predicted'],
            })
            if not df_future_predictions.empty:
                future_pred_series = df_future_predictions.rename(columns={'ndvi_predicted': 'ndvi'})
                combined_pred = pd.concat([hist_predictions, future_pred_series[['date', 'ndvi']]], ignore_index=True)
            else:
                combined_pred = hist_predictions.copy()

            combined_pred = combined_pred.sort_values('date').reset_index(drop=True)

            plt.figure(figsize=(12, 6))
            plt.plot(df_model['date'], df_model['ndvi_mean'], marker='o', label=f'{NDVI_LABEL_TITLE} observado')
            plt.plot(combined_pred['date'], combined_pred['ndvi'], linestyle='--', marker='x', label=f'{NDVI_LABEL_TITLE} estimado / proyectado')
            plt.title(f'{NDVI_LABEL_TITLE} observado vs proyección Random Forest')
            plt.xlabel('Fecha')
            plt.ylabel(NDVI_LABEL_TITLE)
            plt.grid(True)
            plt.legend()
            buf = BytesIO()
            plt.savefig(buf, format='png', dpi=75)
            plt.close()
            prediction_graph = base64.b64encode(buf.getvalue()).decode('utf-8')

            if not df_future_predictions.empty:
                best_future = df_future_predictions.loc[df_future_predictions['ndvi_predicted'].idxmax()]
                worst_future = df_future_predictions.loc[df_future_predictions['ndvi_predicted'].idxmin()]
                conclusions.append(f"Proyección más favorable del {NDVI_LABEL}: {best_future['date'].strftime('%Y-%m')} ({best_future['ndvi_predicted']:.3f}).")
                conclusions.append(f"Proyección menos favorable del {NDVI_LABEL}: {worst_future['date'].strftime('%Y-%m')} ({worst_future['ndvi_predicted']:.3f}).")
        else:
            conclusions.append(f"No hay suficientes datos para entrenar el modelo de predicción del {NDVI_LABEL}.")
    # Imágenes del índice de vegetación para el período de mayor y menor valor
    if not df_results.empty and 'ndvi_mean' in df_results.columns:
        best_period = df_results.sort_values('ndvi_mean', ascending=False).iloc[0]
        worst_period = df_results.sort_values('ndvi_mean', ascending=True).iloc[0]

        conclusions.append(f"Mes y año con el {NDVI_LABEL} más alto: {int(best_period['month'])}/{int(best_period['year'])} en temporada de {best_period['season']}")
        conclusions.append(f"Mes y año con el {NDVI_LABEL} más bajo: {int(worst_period['month'])}/{int(worst_period['year'])} en temporada de {worst_period['season']}")

        # Generar imagen para el período de mayor índice de vegetación
        best_period_start_date = ee.Date.fromYMD(int(best_period['year']), int(best_period['month']), 1)
        best_period_end_date = best_period_start_date.advance(1, 'month')
        best_ndvi_image = get_s2_collection(aoi, best_period_start_date, best_period_end_date).mean().select('NDVI').clip(aoi)

        # Visualización del NDVI
        ndvi_vis = {'min': -0.2, 'max': 0.9, 'palette': ['red', 'orange', 'yellow', 'green', 'darkgreen']}
        ndvi_max_image_url = best_ndvi_image.getMapId(ndvi_vis)['tile_fetcher'].url_format
        # Generar imagen para el período de menor índice de vegetación
        worst_period_start_date = ee.Date.fromYMD(int(worst_period['year']), int(worst_period['month']), 1)
        worst_period_end_date = worst_period_start_date.advance(1, 'month')
        worst_ndvi_image = get_s2_collection(aoi, worst_period_start_date, worst_period_end_date).mean().select('NDVI').clip(aoi)
        ndvi_min_image_url = worst_ndvi_image.getMapId(ndvi_vis)['tile_fetcher'].url_format

        if 'precip_total_mm' in df_results.columns:
            max_precip_period = df_results.loc[df_results['precip_total_mm'].idxmax()]
            conclusions.append(f"Mes y año con la tasa de lluvias más alta: {int(max_precip_period['month'])}/{int(max_precip_period['year'])} ({max_precip_period['precip_total_mm']:.2f} mm)")
            conclusions.append(f"Lluvias en el período con mayor {NDVI_LABEL}: {best_period['precip_total_mm']:.2f} mm")
            conclusions.append(f"Lluvias en el período con menor {NDVI_LABEL}: {worst_period['precip_total_mm']:.2f} mm")

        if 'temp_mean_c' in df_results.columns:
            conclusions.append(f"Temperatura en el período con mayor {NDVI_LABEL}: {best_period['temp_mean_c']:.2f} °C")
            conclusions.append(f"Temperatura en el período con menor {NDVI_LABEL}: {worst_period['temp_mean_c']:.2f} °C")

        if 'ndvi_change' in df_results.columns and 'season' in df_results.columns:
            season_growth = df_results.groupby('season')['ndvi_change'].mean().dropna()
            if not season_growth.empty:
                best_growth_season = season_growth.idxmax()
                conclusions.append(f"Estación con la mayor tasa de crecimiento del {NDVI_LABEL}: {best_growth_season} (crecimiento promedio: {season_growth.max():.3f})")

    return {
        'df_results': df_results.to_dict('records') if not df_results.empty else [],
        'map_html': map_html,
        'graphs': graphs,
        'prediction_graph': prediction_graph,
        'conclusions': conclusions,
        'ndvi_max_image_url': ndvi_max_image_url,
        'ndvi_min_image_url': ndvi_min_image_url
    }

def get_user_history(user_id):
    """
    Recupera el historial de búsqueda de un usuario.
    """
    fields = [
        'id', 'user_id', 'aoi_id', 'year', 'month',
        'ndvi_mean', 'temp_mean_c', 'precip_total_mm',
        'dewpoint_mean_c', 'date_str', 'season'
    ]
    queryset = (
        MonthlyData.objects
        .filter(user_id=user_id)
        .order_by('-year', '-month')
        .values(*fields)
    )
    df_history = pd.DataFrame.from_records(queryset)
    return df_history.to_dict('records') if not df_history.empty else []

def run_future_predictions():
    """
    Genera predicciones generales usando todos los datos disponibles.
    """
    fields = ['year', 'month', 'ndvi_mean', 'temp_mean_c', 'precip_total_mm', 'date_str']
    queryset = MonthlyData.objects.order_by('year', 'month').values(*fields)
    df_history = pd.DataFrame.from_records(queryset)

    prediction_graph = None
    conclusions = []
    future_predictions_data = []

    if df_history.empty or not {'ndvi_mean', 'temp_mean_c', 'precip_total_mm'}.issubset(df_history.columns):
        conclusions.append("No hay datos históricos suficientes para generar predicciones futuras.")
        return {'prediction_graph': prediction_graph, 'conclusions': conclusions, 'future_predictions': future_predictions_data}

    df_history['date'] = pd.to_datetime(df_history['date_str'])
    df_history['month'] = df_history['month'].astype(int)
    df_history['year'] = df_history['year'].astype(int)

    df_model, feature_cols = _prepare_training_dataframe(df_history)
    if len(df_model) < 5:
        conclusions.append("No hay datos históricos suficientes para entrenar el modelo de predicción (Random Forest).")
        return {'prediction_graph': prediction_graph, 'conclusions': conclusions, 'future_predictions': future_predictions_data}

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(df_model[feature_cols], df_model['ndvi_mean'])
    df_model['ndvi_predicted'] = model.predict(df_model[feature_cols])

    recent_history = df_model.tail(6)
    climate_subset = df_history[['date', 'ndvi_mean', 'temp_mean_c', 'precip_total_mm', 'month', 'year']].dropna()
    df_future_predictions = _forecast_future_ndvi(model, climate_subset, months_ahead=3)

    pred_recent = recent_history[['date', 'ndvi_predicted']].rename(columns={'ndvi_predicted': 'ndvi'})
    if not df_future_predictions.empty:
        future_segment = df_future_predictions[['date', 'ndvi_predicted']].rename(columns={'ndvi_predicted': 'ndvi'})
        combined_pred = pd.concat([pred_recent, future_segment], ignore_index=True)
    else:
        combined_pred = pred_recent.copy()
    combined_pred = combined_pred.sort_values('date').reset_index(drop=True)

    plt.figure(figsize=(12, 6))
    plt.plot(recent_history['date'], recent_history['ndvi_mean'], marker='o', label=f'{NDVI_LABEL_TITLE} observado (reciente)')
    plt.plot(combined_pred['date'], combined_pred['ndvi'], linestyle='--', marker='x', label=f'{NDVI_LABEL_TITLE} estimado / proyectado')
    plt.title(f'Predicción global del {NDVI_LABEL} con Random Forest')
    plt.xlabel('Fecha')
    plt.ylabel(NDVI_LABEL_TITLE)
    plt.grid(True)
    plt.legend()
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=75)
    plt.close()
    prediction_graph = base64.b64encode(buf.getvalue()).decode('utf-8')

    if not df_future_predictions.empty:
        best_future = df_future_predictions.loc[df_future_predictions['ndvi_predicted'].idxmax()]
        worst_future = df_future_predictions.loc[df_future_predictions['ndvi_predicted'].idxmin()]
        conclusions.append(f"Próximo pico del {NDVI_LABEL} esperado para {best_future['date'].strftime('%Y-%m')} ({best_future['ndvi_predicted']:.3f}).")
        conclusions.append(f"Menor valor proyectado del {NDVI_LABEL} para {worst_future['date'].strftime('%Y-%m')} ({worst_future['ndvi_predicted']:.3f}).")
        future_predictions_data = [
            {
                'period': row['date'].strftime('%Y-%m'),
                'ndvi': round(row['ndvi_predicted'], 3)
            }
            for _, row in df_future_predictions.iterrows()
        ]
    else:
        conclusions.append("El modelo no pudo estimar predicciones confiables para los próximos meses.")

    return {'prediction_graph': prediction_graph, 'conclusions': conclusions, 'future_predictions': future_predictions_data}
