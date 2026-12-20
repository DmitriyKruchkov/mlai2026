import pandas as pd

APP_FEATURES = ['year',
 'km_driven',
 'fuel',
 'seller_type',
 'transmission',
 'owner',
 'mileage',
 'engine',
 'max_power',
 'seats']

def parse_cars(frame):
    parsed = frame.drop(columns="torque", errors="ignore").copy()
    for col in ("mileage", "engine", "max_power"):
        number = (
            parsed[col].astype("string")
            .str.extract(r"^\s*(\d+(?:\.\d+)?)", expand=False)
        )
        parsed[col] = pd.to_numeric(number, errors="coerce").astype(float)
    for col in ("year", "km_driven", "seats"):
        parsed[col] = pd.to_numeric(parsed[col], errors="coerce")
    return parsed
