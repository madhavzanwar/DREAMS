# Measured Profile of `Reviews.csv` (Zenodo 10073091)

Measured directly from the local MD5-verified `Reviews.csv` file (`da9f4fedb69e063194d0b6bf450be5d4`).

- **Columns (14):** `Location_Name, Located_City, Location, Location_Type, User_ID, User_Location, User_Locale, User_Contributions, Travel_Date, Published_Date, Rating, Helpful_Votes, Title, Text`
- **Rows:** `16156`
- **Distinct destinations (`Location_Name`):** `76`
- **Coordinates / distance columns:** None found (`has_coordinates=False`). Geography uses binary `same_city`/`same_province` flags and is not comparable to the synthetic Haversine distance dimension.
- **Review length (`Title + Text` words):** min `2`, median `56.0`, mean `74.3`, max `1704`

## `Location_Type` Counts

| `Location_Type` | Rows |
|---|---:|
| `Religious Sites` | 3017 |
| `Beaches` | 2110 |
| `Farms` | 1884 |
| `Nature & Wildlife Areas` | 1557 |
| `Museums` | 1525 |
| `Historic Sites` | 1519 |
| `Gardens` | 1354 |
| `National Parks` | 1205 |
| `Waterfalls` | 933 |
| `Bodies of Water` | 839 |
| `Zoological Gardens` | 213 |

## `Rating` Distribution

| `Rating` | Rows |
|---|---:|
| `1` | 487 |
| `2` | 658 |
| `3` | 2166 |
| `4` | 5196 |
| `5` | 7649 |
