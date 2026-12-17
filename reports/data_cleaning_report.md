# Task 01 Data Cleaning Report (Filtered Dataset)

- **Raw Records:** `62,064` -> **Exact Duplicates Removed:** `963` (`1.55%`) -> **Retained:** `61,101`
- **Partition Counts:** Train `42,719` | Validation `9,184` | Test `9,198` (`0` post-clean spec overlaps)
- **Raw Missing Values (`NaN`):** `0` -> **Invalid Non-EV `engineSize == 0.0` Converted to `NaN`:** `155` (`113` Train / `19` Val / `23` Test)
- **Extreme MPG (`< 15` or `> 150`):** `150` listings preserved for NB03 CV study; **Zero road tax:** `5,206` preserved.
