"""Offline unit tests for EXIF GPS extraction and PlaceVisit proximity plumbing."""

from fractions import Fraction
from pathlib import Path

from PIL import ExifTags, Image
import pytest

from research.proximity_validation.exif_place_visit_demo import (
    compute_dhash,
    compute_exif_proximity_report,
    dhash_similarity,
    extract_exif_metadata,
    scan_exif_folder_to_visits,
)


def _write_geotagged_jpeg(
    path: Path, lat: float, lon: float, dt_str: str = "2026:05:10 14:30:00"
) -> None:
    def _to_dms(val: float):
        aval = abs(val)
        deg = int(aval)
        mins = int((aval - deg) * 60)
        secs = ((aval - deg) * 60 - mins) * 60
        return (Fraction(deg, 1), Fraction(mins, 1), Fraction(round(secs * 1000), 1000))

    img = Image.new("RGB", (8, 8), color=(120, 180, 200))
    exif = Image.Exif()
    exif[306] = dt_str
    exif[ExifTags.IFD.GPSInfo] = {
        1: "S" if lat < 0 else "N",
        2: _to_dms(lat),
        3: "W" if lon < 0 else "E",
        4: _to_dms(lon),
    }
    img.save(path, format="JPEG", exif=exif)


def test_extract_exif_metadata_positive_and_negative_hemispheres(tmp_path):
    p_ne = tmp_path / "kandy.jpg"
    p_sw = tmp_path / "lima.jpg"
    _write_geotagged_jpeg(p_ne, 7.2906, 80.6337)
    _write_geotagged_jpeg(p_sw, -12.0464, -77.0428)

    m_ne = extract_exif_metadata(p_ne)
    m_sw = extract_exif_metadata(p_sw)
    assert m_ne["latitude"] == pytest.approx(7.2906, abs=1e-4)
    assert m_ne["longitude"] == pytest.approx(80.6337, abs=1e-4)
    assert m_sw["latitude"] == pytest.approx(-12.0464, abs=1e-4)
    assert m_sw["longitude"] == pytest.approx(-77.0428, abs=1e-4)


def test_scan_exif_folder_to_visits_and_proximity_report(tmp_path):
    _write_geotagged_jpeg(tmp_path / "a.jpg", 51.50105, -0.12449)
    _write_geotagged_jpeg(tmp_path / "b.jpg", 51.50111, -0.12468)
    _write_geotagged_jpeg(tmp_path / "c.jpg", 47.60621, -122.33207)

    records, visits = scan_exif_folder_to_visits(tmp_path)
    assert len(records) == 3 and len(visits) == 3
    report = compute_exif_proximity_report(records, visits)
    assert "| `a.jpg` | `b.jpg` |" in report
    assert "0.015" in report or "0.014" in report
    assert "dHash Sim" in report


def test_dhash_similarity_distinguishes_same_vs_inverted_gradients(tmp_path):
    img_a = Image.new("L", (16, 16))
    img_b = Image.new("L", (16, 16))
    for x in range(16):
        for y in range(16):
            img_a.putpixel((x, y), x * 16)
            img_b.putpixel((x, y), (15 - x) * 16)
    pa, pb = tmp_path / "a.jpg", tmp_path / "b.jpg"
    img_a.convert("RGB").save(pa, "JPEG")
    img_b.convert("RGB").save(pb, "JPEG")
    ha, hb = compute_dhash(pa), compute_dhash(pb)
    assert dhash_similarity(ha, ha) == 1.0
    assert dhash_similarity(ha, hb) < 0.25
