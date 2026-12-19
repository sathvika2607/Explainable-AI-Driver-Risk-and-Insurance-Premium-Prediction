import pandas as pd
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path("Raw/weekly_driving_profiles.csv")


# ============================================================
# 1. CHECK DATASET
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH.resolve()}"
    )


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)


# ============================================================
# 3. BASIC INFORMATION
# ============================================================

print("=" * 75)
print("DRIVER INSURANCE DATASET INSPECTION")
print("=" * 75)

print("\n1. DATASET SHAPE")
print("-" * 75)
print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")


# ============================================================
# 4. COLUMNS
# ============================================================

print("\n2. COLUMNS")
print("-" * 75)

for number, column in enumerate(df.columns, start=1):
    print(f"{number:2}. {column}")


# ============================================================
# 5. DATA TYPES
# ============================================================

print("\n3. DATA TYPES")
print("-" * 75)

print(df.dtypes.to_string())


# ============================================================
# 6. MISSING VALUES
# ============================================================

print("\n4. MISSING VALUES")
print("-" * 75)

missing = df.isna().sum()
missing = missing[missing > 0]

if missing.empty:
    print("No missing values found.")
else:
    print(missing.to_string())


# ============================================================
# 7. DUPLICATES
# ============================================================

print("\n5. DUPLICATE ROWS")
print("-" * 75)

print(f"Duplicate rows: {df.duplicated().sum()}")


# ============================================================
# 8. COLUMN GROUPS
# ============================================================

# These groups are based on the ACTUAL dataset columns.
# They are descriptive groups for inspection only.
# No data is being modified.

driver_columns = [
    "driver_id"
]

time_columns = [
    "week"
]

target_columns = [
    "claims_count"
]

vehicle_columns = [
    "engine_capacity"
]

context_columns = [
    "road_quality_moderate",
    "slope_flat",
    "motorway",
    "rural",
    "more_than_one_lane",
    "clear_weather",
    "congested",
    "speed_limit_mean",
    "weather_temperature_mean",
    "weather_wind_speed_mean",
    "weather_visibility_mean"
]

road_event_columns = [
    "sum_roundabout",
    "sum_traffic_signal",
    "sum_stop_sign",
    "sum_yield_sign",
    "sum_pedestrian_crossing_sign",
    "sum_animal_crossing_sign"
]

driving_behavior_columns = [
    "speeding_serious",
    "harsh_acceleration",
    "harsh_braking",
    "distracted_driver",
    "driver_making_calls",
    "driver_smoking",
    "fatigue_driving"
]

adas_columns = [
    "forward_collision",
    "too_close_distance",
    "lane_departure"
]

exposure_columns = [
    "total_distance"
]


column_groups = {
    "Driver Identifier": driver_columns,
    "Time / Weekly Information": time_columns,
    "Target / Claim": target_columns,
    "Vehicle": vehicle_columns,
    "Context / Environment": context_columns,
    "Road / Infrastructure Events": road_event_columns,
    "Driving Behavior": driving_behavior_columns,
    "ADAS": adas_columns,
    "Exposure": exposure_columns,
}


# ============================================================
# 9. DISPLAY COLUMN GROUPS
# ============================================================

print("\n6. DATASET COLUMN GROUPS")
print("-" * 75)

for group_name, columns in column_groups.items():

    print(f"\n{group_name}:")

    for column in columns:

        if column in df.columns:
            print(f"  - {column}")

        else:
            print(f"  - WARNING: {column} not found")


# ============================================================
# 10. NUMERICAL / STRING COLUMNS
# ============================================================

print("\n7. NUMERICAL COLUMNS")
print("-" * 75)

numerical_columns = df.select_dtypes(
    include=["number"]
).columns.tolist()

for column in numerical_columns:
    print(f"  - {column}")


print("\n8. STRING / CATEGORICAL COLUMNS")
print("-" * 75)

string_columns = df.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

if string_columns:

    for column in string_columns:
        print(f"  - {column}")

else:
    print("None detected.")


# ============================================================
# 11. UNIQUE DRIVERS
# ============================================================

print("\n9. DRIVER INFORMATION")
print("-" * 75)

if "driver_id" in df.columns:

    print(f"Unique drivers: {df['driver_id'].nunique()}")

    print(
        f"Driver ID range: "
        f"{df['driver_id'].min()} - {df['driver_id'].max()}"
    )


# ============================================================
# 12. WEEK INFORMATION
# ============================================================

print("\n10. WEEK INFORMATION")
print("-" * 75)

if "week" in df.columns:

    print(f"Unique weeks: {df['week'].nunique()}")

    print(f"Minimum week: {df['week'].min()}")

    print(f"Maximum week: {df['week'].max()}")


# ============================================================
# 13. CLAIM INFORMATION
# ============================================================

print("\n11. CLAIM INFORMATION")
print("-" * 75)

if "claims_count" in df.columns:

    print(
        f"Total claims: "
        f"{df['claims_count'].sum()}"
    )

    print(
        f"Rows with claims: "
        f"{(df['claims_count'] > 0).sum()}"
    )

    print(
        f"Rows without claims: "
        f"{(df['claims_count'] == 0).sum()}"
    )

    print(
        f"Maximum claims in one weekly profile: "
        f"{df['claims_count'].max()}"
    )


# ============================================================
# 14. NUMERICAL SUMMARY
# ============================================================

print("\n12. NUMERICAL SUMMARY")
print("-" * 75)

print(
    df[numerical_columns]
    .describe()
    .to_string()
)


# ============================================================
# 15. SAMPLE DATA
# ============================================================

print("\n13. FIRST 5 RECORDS")
print("-" * 75)

print(
    df.head().to_string(index=False)
)


# ============================================================
# 16. DATASET VALIDATION
# ============================================================

print("\n14. DATASET VALIDATION")
print("-" * 75)

expected_columns = [
    "driver_id",
    "week",
    "engine_capacity",
    "road_quality_moderate",
    "slope_flat",
    "motorway",
    "rural",
    "more_than_one_lane",
    "clear_weather",
    "congested",
    "speed_limit_mean",
    "weather_temperature_mean",
    "weather_wind_speed_mean",
    "weather_visibility_mean",
    "total_distance",
    "sum_roundabout",
    "sum_traffic_signal",
    "sum_stop_sign",
    "sum_yield_sign",
    "sum_pedestrian_crossing_sign",
    "sum_animal_crossing_sign",
    "speeding_serious",
    "harsh_acceleration",
    "harsh_braking",
    "forward_collision",
    "distracted_driver",
    "too_close_distance",
    "lane_departure",
    "driver_making_calls",
    "driver_smoking",
    "fatigue_driving",
    "claims_count",
]

missing_expected_columns = [
    column
    for column in expected_columns
    if column not in df.columns
]

unexpected_columns = [
    column
    for column in df.columns
    if column not in expected_columns
]

if not missing_expected_columns:
    print("All expected dataset columns are present.")
else:
    print("Missing expected columns:")
    for column in missing_expected_columns:
        print(f"  - {column}")

if unexpected_columns:
    print("\nAdditional columns found:")
    for column in unexpected_columns:
        print(f"  - {column}")
else:
    print("No unexpected columns found.")


# ============================================================
# 17. FINISH
# ============================================================

print("\n" + "=" * 75)
print("DATASET INSPECTION COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nIMPORTANT:")
print("The original CSV was only READ.")
print("No preprocessing or modification was performed.")
print("No machine-learning model was trained.")
print("=" * 75)