import pandas as pd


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
    return stops


def main():
    data = prep_data("live_locations.json")
    stops = detect_stops(data)
    print(stops)


if __name__ == "__main__":
    main()
