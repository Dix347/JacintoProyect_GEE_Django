from django.db import migrations


class Migration(migrations.Migration):

    dependencies = [
        ('jacinto_app', '0004_searchhistory_dissatisfaction_other_and_more'),
    ]

    operations = [
        migrations.RunSQL(
            sql="""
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
                );
            """,
            reverse_sql="DROP TABLE IF EXISTS monthly_data;",
        ),
        migrations.RunSQL(
            sql="""
                CREATE INDEX IF NOT EXISTS idx_monthly_data_date_str
                ON monthly_data(date_str);
            """,
            reverse_sql="DROP INDEX IF EXISTS idx_monthly_data_date_str;",
        ),
    ]
