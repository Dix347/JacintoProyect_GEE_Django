from datetime import date, datetime
from types import SimpleNamespace

import numpy as np
from django.contrib.auth import get_user_model
from django.test import TestCase

from jacinto_app import gee_functions, json_utils
from jacinto_app.forms import AnalysisForm, AOIUploadForm
from jacinto_app.models import AOI, MonthlyData


class MonthlyDataFactoryMixin(TestCase):
    """Utilidades para crear registros de monthly_data usando el ORM."""

    def setUp(self):
        super().setUp()
        UserModel = get_user_model()
        self.user = UserModel.objects.create_user(username='tester', password='pass')
        self.other_user = UserModel.objects.create_user(username='other', password='pass')
        self.aoi = AOI.objects.create(name='AOI Test', file_path='dummy.geojson')

    def create_monthly_record(
        self,
        *,
        user=None,
        aoi=None,
        year=2024,
        month=1,
        ndvi_mean=0.5,
        temp_mean_c=20.0,
        precip_total_mm=10.0,
        dewpoint_mean_c=15.0,
    ):
        target_user = user or self.user
        target_aoi = aoi or self.aoi
        return MonthlyData.objects.create(
            user=target_user,
            aoi=target_aoi,
            year=year,
            month=month,
            ndvi_mean=ndvi_mean,
            temp_mean_c=temp_mean_c,
            precip_total_mm=precip_total_mm,
            dewpoint_mean_c=dewpoint_mean_c,
            date_str=f"{year:04d}-{month:02d}-01",
            season=gee_functions.get_season(month),
        )


class GetSeasonTests(TestCase):
    def test_expected_season_mapping(self):
        self.assertEqual(gee_functions.get_season(1), "Verano")
        self.assertEqual(gee_functions.get_season(4), "Oto\u00f1o")
        self.assertEqual(gee_functions.get_season(7), "Invierno")
        self.assertEqual(gee_functions.get_season(10), "Primavera")

    def test_out_of_range_month_returns_unknown(self):
        self.assertEqual(gee_functions.get_season(13), "Desconocido")
        self.assertEqual(gee_functions.get_season(0), "Desconocido")


class GetUserHistoryTests(MonthlyDataFactoryMixin):
    def test_returns_rows_sorted_desc(self):
        self.create_monthly_record(user=self.user, year=2023, month=12, ndvi_mean=0.42)
        self.create_monthly_record(user=self.user, year=2024, month=3, ndvi_mean=0.65)

        history = gee_functions.get_user_history(user_id=self.user.id)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["year"], 2024)
        self.assertEqual(history[0]["month"], 3)
        self.assertEqual(history[1]["year"], 2023)
        self.assertEqual(history[1]["month"], 12)

    def test_returns_empty_list_when_no_data(self):
        history = gee_functions.get_user_history(user_id=self.other_user.id)
        self.assertEqual(history, [])


class AnalysisFormTests(TestCase):
    def test_valid_period_passes_cleaning(self):
        current_year = AnalysisForm.current_year
        start_year = max(AnalysisForm.MIN_YEAR, current_year - 1)
        data = {
            "start_year": start_year,
            "start_month": 1,
            "end_year": current_year,
            "end_month": 2,
        }
        form = AnalysisForm(data=data)
        self.assertTrue(form.is_valid(), form.errors)

    def test_end_date_before_start_adds_error(self):
        current_year = AnalysisForm.current_year
        data = {
            "start_year": current_year,
            "start_month": 6,
            "end_year": current_year,
            "end_month": 5,
        }
        form = AnalysisForm(data=data)
        self.assertFalse(form.is_valid())
        self.assertIn("La fecha de fin no puede ser anterior a la fecha de inicio.", form.non_field_errors())


class AOIUploadFormTests(TestCase):
    def test_file_field_is_optional(self):
        form = AOIUploadForm(data={}, files={})
        self.assertTrue(form.is_valid())


class CustomJSONEncoderTests(TestCase):
    class _InfoWrapper:
        def __init__(self, value):
            self.value = value

        def getInfo(self):
            return self.value

    class _DummyDate:
        def __init__(self, iso_value):
            self.iso_value = iso_value

        class Formatter:
            def __init__(self, value):
                self.value = value

            def getInfo(self):
                return self.value

        def format(self):
            return CustomJSONEncoderTests._DummyDate.Formatter(self.iso_value)

    class _DummyArray:
        def __init__(self, value):
            self.value = value

        def getInfo(self):
            return self.value

    class _DummyImage:
        def __init__(self, image_id):
            self.image_id = image_id

        def id(self):
            if self.image_id is None:
                return None
            return CustomJSONEncoderTests._InfoWrapper(self.image_id)

    class _DummyImageCollection:
        def __init__(self, size):
            self._size = size

        def size(self):
            return CustomJSONEncoderTests._InfoWrapper(self._size)

    def setUp(self):
        super().setUp()
        self._original_ee = json_utils.ee
        self._stub_ee = SimpleNamespace(
            ee_date=SimpleNamespace(Date=self._DummyDate),
            ee_array=SimpleNamespace(Array=self._DummyArray),
            ee_number=SimpleNamespace(Number=self._InfoWrapper),
            ee_list=SimpleNamespace(List=self._DummyArray),
            ee_dictionary=SimpleNamespace(Dictionary=self._DummyArray),
            ee_feature=SimpleNamespace(Feature=self._DummyArray),
            ee_geometry=SimpleNamespace(Geometry=self._DummyArray),
            ee_image=SimpleNamespace(Image=self._DummyImage),
            ee_imagecollection=SimpleNamespace(ImageCollection=self._DummyImageCollection),
        )
        json_utils.ee = self._stub_ee
        self.encoder = json_utils.CustomJSONEncoder()

    def tearDown(self):
        json_utils.ee = self._original_ee
        super().tearDown()

    def test_serializes_datetime_and_date(self):
        dt = datetime(2024, 1, 2, 3, 4, 5)
        self.assertEqual(self.encoder.default(dt), "2024-01-02T03:04:05")
        self.assertEqual(self.encoder.default(date(2024, 1, 2)), "2024-01-02")

    def test_converts_numpy_types(self):
        self.assertEqual(self.encoder.default(np.int64(7)), 7)
        self.assertAlmostEqual(self.encoder.default(np.float64(3.5)), 3.5)
        self.assertEqual(self.encoder.default(np.array([1, 2])), [1, 2])
        self.assertEqual(self.encoder.default(np.bool_(True)), True)

    def test_converts_stubbed_ee_primitives(self):
        number = self._stub_ee.ee_number.Number(11)
        array = self._stub_ee.ee_array.Array([1, 2, 3])
        self.assertEqual(self.encoder.default(number), 11)
        self.assertEqual(self.encoder.default(array), [1, 2, 3])

    def test_image_and_collection_placeholders(self):
        image = self._stub_ee.ee_image.Image("img-123")
        unnamed_image = self._stub_ee.ee_image.Image(None)
        collection = self._stub_ee.ee_imagecollection.ImageCollection(5)

        self.assertEqual(self.encoder.default(image), "<ee.Image object: img-123>")
        self.assertEqual(self.encoder.default(unnamed_image), "<ee.Image object: unnamed>")
        self.assertEqual(self.encoder.default(collection), "<ee.ImageCollection object: 5 images>")
