# Approach

1. Data Preparation

Data is parsed into a Pandas DataFrame.

Timestamps are normalized to proper datetime.

Sorted by datetime.

2. Stop Detection

A stop is defined as continuous GPS points where:

    Speed ≤ 2 km/h

    Duration ≥ 60 seconds

These conditions filter out short pauses and focus only on true bus stops.

Each stop is represented by its mean latitude/longitude over that slow/stationary period.

3. Stop Clustering

GPS drift means the same physical stop may be logged with slightly different coordinates on different days.

We cluster stops with DBSCAN (haversine distance) using a 50 m radius.

Each cluster becomes a unique stop ID, with centroid coordinates and visit count.

4. ETA Estimation

For each trip, we compute the elapsed time from leaving Stop A to arriving at Stop B.

5. Visualization

The full bus route is drawn from all GPS points (blue color lines).

Stops are marked with red circles.

Each stop’s popup lists:

    Stop ID

    Number of visits

    Average ETA to the next stop

# Usage

1. Install dependencies

```bash
pip install pandas scikit-learn folium
```

2. Place your GPS logs in `live_locations.json`

3. Run the script:

```bash
python bus_stops_eta.py
```

4. Open `bus_map.html` in a browser to explore the route and stops.
