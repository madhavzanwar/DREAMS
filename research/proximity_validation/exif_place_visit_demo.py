"""Technical EXIF-to-PlaceVisit pipeline check on geotagged JPEG images."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

from PIL import ExifTags, Image

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dreams_app.core.extra.place_emotion_signature import CHIME_DIMENSIONS  # noqa: E402
from dreams_app.core.extra.proximity_calculator import (  # noqa: E402
    normalize_geographic_distance,
)
from dreams_app.core.extra.proximity_trajectory import PlaceVisit  # noqa: E402
from dreams_app.location_proximity import calculate_distance  # noqa: E402
from research.proximity_validation.distances import composite_similarity  # noqa: E402

DEFAULT_IMAGE_CACHE = Path(tempfile.gettempdir()) / "dreams_exif_demo_images"
DEFAULT_EXIF_OUT = _REPO_ROOT / "research" / "results" / "exif_demo_output.md"


@dataclass(frozen=True)
class SamplePhotoSpec:
    filename: str
    url: str
    license_name: str
    place_id: str
    place_type: str
    city: str


SAMPLE_PHOTOS: Tuple[SamplePhotoSpec, ...] = (
    SamplePhotoSpec(
        "elizabeth_tower_2011.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/2/2e/Elizabeth_Tower_-_geograph.org.uk_-_7058573.jpg",
        "CC BY-SA 2.0",
        "elizabeth_tower",
        "civic",
        "London",
    ),
    SamplePhotoSpec(
        "elizabeth_tower_2022.jpg",
        (
            "https://upload.wikimedia.org/wikipedia/commons/6/65/"
            "London_%2C_Westminster_-_Queen_Elizabeth_II_Tower_-_geograph.org.uk_-_7374998.jpg"
        ),
        "CC BY-SA 2.0",
        "elizabeth_tower",
        "civic",
        "London",
    ),
    SamplePhotoSpec(
        "big_ben_2025.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/2/2a/Big_Ben_-_geograph.org.uk_-_8032658.jpg",
        "CC BY-SA 2.0",
        "elizabeth_tower",
        "civic",
        "London",
    ),
    SamplePhotoSpec(
        "san_francisco_waterfront.jpeg",
        "https://upload.wikimedia.org/wikipedia/commons/8/8d/San_Francisco_%28260324227%29.jpeg",
        "CC0",
        "sf_waterfront",
        "beach",
        "San Francisco",
    ),
    SamplePhotoSpec(
        "chinatown_sf.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/3/30/Chinatown_%288706390139%29.jpg",
        "CC BY 2.0",
        "sf_chinatown",
        "restaurant",
        "San Francisco",
    ),
    SamplePhotoSpec(
        "seattle_park_flag.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/e/e2/Flag_%2815062626603%29.jpg",
        "CC BY 2.0",
        "seattle_center_1",
        "park",
        "Seattle",
    ),
    SamplePhotoSpec(
        "seattle_park_horse.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/c/c1/Horse_%2820297485722%29.jpg",
        "CC BY 2.0",
        "seattle_center_2",
        "park",
        "Seattle",
    ),
    SamplePhotoSpec(
        "kandy_buddha_station.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/f/f9/Buddha_at_Kandy_railway_station.JPG",
        "CC BY-SA 3.0",
        "kandy_shrine",
        "temple",
        "Kandy",
    ),
    SamplePhotoSpec(
        "kandy_market.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/b/ba/Market_Kandy.jpg",
        "CC0",
        "kandy_market",
        "cafe",
        "Kandy",
    ),
)


def _dms_to_deg(dms: Sequence[object], ref: str) -> float:
    deg, mins, secs = (float(x) for x in dms)
    val = deg + mins / 60.0 + secs / 3600.0
    return -val if str(ref).strip().upper() in ("S", "W") else val


def extract_exif_metadata(image_path: Path) -> Optional[Dict[str, object]]:
    """Extract GPS latitude, longitude, and capture timestamp from a JPEG's EXIF."""
    with Image.open(image_path) as img:
        exif = img.getexif()
        gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
    gps = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
    if "GPSLatitude" not in gps or "GPSLongitude" not in gps:
        return None
    lat = _dms_to_deg(gps["GPSLatitude"], gps.get("GPSLatitudeRef", "N"))
    lon = _dms_to_deg(gps["GPSLongitude"], gps.get("GPSLongitudeRef", "E"))
    raw_dt = exif_ifd.get(36867) or exif.get(306)
    ts = datetime.now(timezone.utc)
    if isinstance(raw_dt, str) and raw_dt.strip():
        try:
            ts = datetime.strptime(raw_dt.strip(), "%Y:%m:%d %H:%M:%S").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            pass
    return {"latitude": lat, "longitude": lon, "timestamp": ts}


def download_sample_exif_images(cache_dir: Path = DEFAULT_IMAGE_CACHE) -> List[Path]:
    """Download CC-licensed Wikimedia geotagged JPEGs into cache_dir (outside git)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ua = {
        "User-Agent": "DREAMS-ExifDemo/1.0 (https://github.com/KathiraveluLab/DREAMS)"
    }
    paths: List[Path] = []
    for spec in SAMPLE_PHOTOS:
        dest = cache_dir / spec.filename
        if not dest.exists():
            req = urllib.request.Request(spec.url, headers=ua)
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    dest.write_bytes(resp.read())
            except urllib.error.HTTPError as err:
                if err.code != 429:
                    raise
                time.sleep(int(err.headers.get("Retry-After", "5")))
                with urllib.request.urlopen(req, timeout=30) as resp:
                    dest.write_bytes(resp.read())
            time.sleep(1.5)
        paths.append(dest)
    return paths


def compute_dhash(image_path: Path, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) bitmask for a JPEG image."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.LANCZOS
        )
        px = list(gray.getdata())
    bits = 0
    stride = hash_size + 1
    for row in range(hash_size):
        row_off = row * stride
        for col in range(hash_size):
            bits = (bits << 1) | (1 if px[row_off + col] > px[row_off + col + 1] else 0)
    return bits


def dhash_similarity(hash_a: int, hash_b: int, n_bits: int = 64) -> float:
    """Return normalized Hamming similarity in [0, 1] between two dHashes."""
    dist = (hash_a ^ hash_b).bit_count()
    return 1.0 - dist / float(n_bits)


def scan_exif_folder_to_visits(
    image_dir: Path,
    metadata_by_name: Optional[Dict[str, SamplePhotoSpec]] = None,
) -> Tuple[List[Dict[str, object]], List[PlaceVisit]]:
    """Read EXIF GPS and dHash from JPEGs in image_dir and build PlaceVisit objects."""
    records: List[Dict[str, object]] = []
    visits: List[PlaceVisit] = []
    neutral_chime = {dim: 0.2 for dim in CHIME_DIMENSIONS}
    for path in sorted(image_dir.iterdir()):
        if path.suffix.lower() not in (".jpg", ".jpeg"):
            continue
        meta = extract_exif_metadata(path)
        if meta is None:
            continue
        spec = metadata_by_name.get(path.name) if metadata_by_name else None
        place_id = spec.place_id if spec else path.stem
        place_type = spec.place_type if spec else "unknown"
        city = spec.city if spec else "local"
        records.append(
            {
                "filename": path.name,
                "place_id": place_id,
                "name": place_id.replace("_", " "),
                "type": place_type,
                "city": city,
                "latitude": float(meta["latitude"]),
                "longitude": float(meta["longitude"]),
                "timestamp": meta["timestamp"].isoformat(),
                "dhash": compute_dhash(path),
            }
        )
        visits.append(
            PlaceVisit(
                place_type=place_type,
                timestamp=meta["timestamp"],
                chime=dict(neutral_chime),
            )
        )
    return records, visits


def compute_exif_proximity_report(
    records: Sequence[Dict[str, object]],
    visits: Sequence[PlaceVisit],
    max_distance_km: float = 500.0,
) -> str:
    """Compute pairwise Haversine distances and composite proximity across photo records."""
    lines = [
        "# EXIF-to-PlaceVisit Technical Plumbing Check",
        "",
        "Strictly a coordinate/proximity plumbing check on geotagged JPEGs (not scientific evidence).",
        f"Extracted `{len(records)}` geotagged images into `{len(visits)}` `PlaceVisit` records.",
        "",
        "## Extracted Image Locations",
        "",
        "| File | `place_id` | `place_type` | Latitude | Longitude | Timestamp |",
        "|---|---|---|---:|---:|---|",
    ]
    for rec in records:
        lines.append(
            f"| `{rec['filename']}` | `{rec['place_id']}` | `{rec['type']}` | "
            f"{rec['latitude']:.5f} | {rec['longitude']:.5f} | `{rec['timestamp'][:19]}` |"
        )
    lines.extend(
        [
            "",
            "## Pairwise Geo, Visual (dHash) & Composite Proximity",
            "",
            "| Photo A | Photo B | Haversine (km) | Geo Prox | dHash Sim | Category Prox | Composite Prox |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            ra, rb = records[i], records[j]
            km = (
                calculate_distance(
                    ra["latitude"], ra["longitude"], rb["latitude"], rb["longitude"]
                )
                / 1000.0
            )
            geo_p = normalize_geographic_distance(km, max_distance_km=max_distance_km)
            vis_p = (
                dhash_similarity(int(ra["dhash"]), int(rb["dhash"]))
                if "dhash" in ra and "dhash" in rb
                else 0.0
            )
            comp_p = composite_similarity(
                {**ra, "geo_proximity": geo_p}, {**rb, "geo_proximity": geo_p}
            )
            cat_p = 1.0 if ra["type"] == rb["type"] else 0.0
            if km < 20.0 or cat_p > 0.0 or j == i + 1:
                lines.append(
                    f"| `{ra['filename']}` | `{rb['filename']}` | {km:.3f} | "
                    f"{geo_p:.3f} | {vis_p:.3f} | {cat_p:.1f} | {comp_p:.3f} |"
                )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="EXIF GPS to PlaceVisit plumbing check"
    )
    parser.add_argument("--image-dir", type=Path, default=None)
    args = parser.parse_args()
    img_dir = args.image_dir
    by_name = None
    if img_dir is None:
        download_sample_exif_images()
        img_dir = DEFAULT_IMAGE_CACHE
        by_name = {s.filename: s for s in SAMPLE_PHOTOS}
    recs, pvisits = scan_exif_folder_to_visits(img_dir, metadata_by_name=by_name)
    report = compute_exif_proximity_report(recs, pvisits)
    DEFAULT_EXIF_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_EXIF_OUT.write_text(report, encoding="utf-8", newline="\n")
    print(report, end="")
