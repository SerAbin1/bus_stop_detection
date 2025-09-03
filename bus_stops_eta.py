import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


# load and prepare the data
def prep_data(path):
    df = pd.read_json(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["timestamp"]).reset_index(drop=True)
    return df


# if speed below the speed threshold for a time equal or greater to the time threshold, it's a stop
def detect_stops(data, speed_threshold=2, time_threshold=60):
    stops = []
    stopped = False
    start_index = None

    for i, row in data.iterrows():
        if row.speed <= speed_threshold:
            if not stopped:
                stopped = True
                start_index = i
        else:
            if stopped:
                start_time = data.loc[start_index, "timestamp"]
                end_time = data.loc[i - 1, "timestamp"]
                stop_duration = (end_time - start_time).total_seconds()
                if stop_duration >= time_threshold:
                    latitude = data.loc[start_index : i - 1, "latitude"].mean()
                    longitude = data.loc[start_index : i - 1, "longitude"].mean()
                    stops.append([start_time, end_time, latitude, longitude])
                stopped = False

    stops = pd.DataFrame(
        stops, columns=["arrival", "departure", "latitude", "longitude"]
    )
    unique_stops = group_bus_stops(stops)
    return stops, unique_stops


def group_bus_stops(stops):
    coords = np.radians(
        stops[["latitude", "longitude"]].to_numpy()
    )  # convert to radians
    eps = 90 / 6371000.0  # radius in radians
    db = DBSCAN(eps=eps, min_samples=1, metric="haversine").fit(coords)

    # assign cluster labels as stop_id
    stops["stop_id"] = db.labels_

    unique_stops = (
        stops.groupby("stop_id")
        .agg(
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            visits=("stop_id", "count"),
        )
        .reset_index()
    )
    return unique_stops


def main():
    data = prep_data("live_locations.json")
    stops, unique_stops = detect_stops(data)
    print(stops)
    print("---")
    print(unique_stops)


if __name__ == "__main__":
    main()
