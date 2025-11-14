from django.db import models
from django.contrib.auth.models import User

class AOI(models.Model):
    name = models.CharField(max_length=255, unique=True)
    file_path = models.CharField(max_length=255) # Ruta al archivo GeoJSON/KML/SHP
    is_default = models.BooleanField(default=False)

    def __str__(self):
        return self.name

class SearchHistory(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    aoi = models.ForeignKey(AOI, on_delete=models.CASCADE)
    start_date = models.DateField()
    end_date = models.DateField()
    search_date = models.DateTimeField(auto_now_add=True)
    results_data = models.JSONField(null=True, blank=True) # Para guardar un resumen de los resultados
    satisfied = models.BooleanField(null=True, blank=True)  # Feedback opcional del usuario (True/False)
    dissatisfaction_reason = models.CharField(max_length=50, null=True, blank=True)  # Motivo si no esta satisfecho
    dissatisfaction_other = models.TextField(null=True, blank=True)  # Texto libre si el motivo es 'other'

    def __str__(self):
        return f"Búsqueda de {self.user.username} en {self.aoi.name} ({self.start_date} a {self.end_date})"

class MonthlyData(models.Model):
    """
    Representa los datos agregados que se almacenan en la tabla `monthly_data`.
    Es un modelo no administrado porque la tabla se crea mediante una migración
    personalizada y se rellena desde los procesos de análisis de GEE.
    """

    user = models.ForeignKey(User, on_delete=models.CASCADE, db_column='user_id')
    aoi = models.ForeignKey(AOI, on_delete=models.CASCADE, db_column='aoi_id')
    year = models.PositiveIntegerField()
    month = models.PositiveSmallIntegerField()
    ndvi_mean = models.FloatField(null=True, blank=True)
    temp_mean_c = models.FloatField(null=True, blank=True)
    precip_total_mm = models.FloatField(null=True, blank=True)
    dewpoint_mean_c = models.FloatField(null=True, blank=True)
    date_str = models.CharField(max_length=10)
    season = models.CharField(max_length=32, blank=True)

    class Meta:
        db_table = 'monthly_data'
        managed = False
        ordering = ['year', 'month']
        unique_together = ('user', 'aoi', 'year', 'month')
        verbose_name = "Monthly analysis data"
        verbose_name_plural = "Monthly analysis data"

    def __str__(self):
        return f"{self.aoi.name} - {self.year}-{self.month:02d}"
