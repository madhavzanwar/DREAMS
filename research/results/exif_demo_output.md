# EXIF-to-PlaceVisit Technical Plumbing Check

Strictly a coordinate/proximity plumbing check on geotagged JPEGs (not scientific evidence).
Extracted `9` geotagged images into `9` `PlaceVisit` records.

## Extracted Image Locations

| File | `place_id` | `place_type` | Latitude | Longitude | Timestamp |
|---|---|---|---:|---:|---|
| `big_ben_2025.jpg` | `elizabeth_tower` | `civic` | 51.50097 | -0.12387 | `2025-04-19T15:27:38` |
| `chinatown_sf.jpg` | `sf_chinatown` | `restaurant` | 37.77490 | -122.41940 | `2012-04-17T07:01:59` |
| `elizabeth_tower_2011.jpg` | `elizabeth_tower` | `civic` | 51.50105 | -0.12449 | `2011-07-07T11:56:00` |
| `elizabeth_tower_2022.jpg` | `elizabeth_tower` | `civic` | 51.50111 | -0.12468 | `2022-10-20T20:31:03` |
| `kandy_buddha_station.jpg` | `kandy_shrine` | `temple` | 7.28971 | 80.63268 | `2013-05-06T17:53:39` |
| `kandy_market.jpg` | `kandy_market` | `cafe` | 7.29218 | 80.63408 | `2025-02-18T09:20:29` |
| `san_francisco_waterfront.jpeg` | `sf_waterfront` | `beach` | 37.80805 | -122.41135 | `2018-05-22T12:20:09` |
| `seattle_park_flag.jpg` | `seattle_center_1` | `park` | 47.60621 | -122.33207 | `2006-07-03T20:44:30` |
| `seattle_park_horse.jpg` | `seattle_center_2` | `park` | 47.60621 | -122.33207 | `2006-07-02T13:02:00` |

## Pairwise Geo, Visual (dHash) & Composite Proximity

| Photo A | Photo B | Haversine (km) | Geo Prox | dHash Sim | Category Prox | Composite Prox |
|---|---|---:|---:|---:|---:|---:|
| `big_ben_2025.jpg` | `chinatown_sf.jpg` | 8617.138 | 0.000 | 0.375 | 0.0 | 0.000 |
| `big_ben_2025.jpg` | `elizabeth_tower_2011.jpg` | 0.044 | 1.000 | 0.594 | 1.0 | 1.000 |
| `big_ben_2025.jpg` | `elizabeth_tower_2022.jpg` | 0.058 | 1.000 | 0.453 | 1.0 | 1.000 |
| `chinatown_sf.jpg` | `elizabeth_tower_2011.jpg` | 8617.102 | 0.000 | 0.438 | 0.0 | 0.000 |
| `chinatown_sf.jpg` | `san_francisco_waterfront.jpeg` | 3.754 | 0.978 | 0.547 | 0.0 | 0.419 |
| `elizabeth_tower_2011.jpg` | `elizabeth_tower_2022.jpg` | 0.015 | 1.000 | 0.391 | 1.0 | 1.000 |
| `elizabeth_tower_2022.jpg` | `kandy_buddha_station.jpg` | 8734.581 | 0.000 | 0.484 | 0.0 | 0.000 |
| `kandy_buddha_station.jpg` | `kandy_market.jpg` | 0.315 | 0.998 | 0.438 | 0.0 | 0.428 |
| `kandy_market.jpg` | `san_francisco_waterfront.jpeg` | 14459.828 | 0.000 | 0.484 | 0.0 | 0.000 |
| `san_francisco_waterfront.jpeg` | `seattle_park_flag.jpg` | 1089.524 | 0.001 | 0.484 | 0.0 | 0.001 |
| `seattle_park_flag.jpg` | `seattle_park_horse.jpg` | 0.000 | 1.000 | 0.547 | 1.0 | 1.000 |
