import pandas as pd


# load and prepare the data
def prep_data(path):
    df = pd.read_json(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["timestamp"]).reset_index(drop=True)
    return df


def main():
    data = prep_data("live_locations.json")
    print(data)


if __name__ == "__main__":
    main()
