#!/usr/bin/env python3
"""Plot longitude, latitude, density data from an xlsx file on a map of Mercury.

Examples:
    python plot_density.py data/Density_for_Cian.xlsx
    python plot_density.py data/Density_for_Cian.xlsx -o map.pdf --marker-size 10
    python plot_density.py data/Density_for_Cian.xlsx --projection robinson
    python plot_density.py data/Density_for_Cian.xlsx --craters
    python plot_density.py data/Mercury_rock_locations_PROVISIONAL.xlsx --projection north
"""

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")  # write files only, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patheffects import withStroke
from shapely import box
from shapely.geometry import LineString, MultiLineString, Polygon

# IAU 2015 longitude/latitude on a spherical Mercury
MERCURY_CRS = "IAU_2015:19900"
MERCURY_RADIUS = 2440530  # m

# Map projections, all with 0 degrees longitude at the centre (or bottom, for
# north). Equirectangular plots longitude and latitude directly, so it stays in
# MERCURY_CRS. North is a Lambert equal-area map of the northern hemisphere.
PROJECTIONS = {
    "mollweide": f"+proj=moll +lon_0=0 +R={MERCURY_RADIUS} +units=m +type=crs",
    "robinson": f"+proj=robin +lon_0=0 +R={MERCURY_RADIUS} +units=m +type=crs",
    "equirectangular": MERCURY_CRS,
    "north": f"+proj=laea +lat_0=90 +lon_0=0 +R={MERCURY_RADIUS} +units=m +type=crs",
}

GRID_COLOR = "#bbbbbb"
CRATER_COLOR = "#444444"

# Density column to use when a file has several and --column is not given
DEFAULT_DENSITY = "g045"

# Spacing of the data grid in degrees. Points are at the centres of the cells.
CELL_SIZE = 0.5
DEFAULT_MARKER_SIZE = 4  # for data that is not on the grid

# Hall et al. (2020), MIXS Crater Catalogue, University of Leicester, CC0.
# https://doi.org/10.25392/leicester.data.12045216.v1
CRATER_FILE = Path(__file__).resolve().parent / "data" / "MIXS_Crater_Catalogue.csv"


def find_column(df, keyword):
    """Return the first column whose name contains keyword, ignoring case."""
    for column in df.columns:
        if keyword in str(column).lower():
            return column
    raise SystemExit(f"No column containing '{keyword}' in: {list(df.columns)}")


def find_value_column(df, name=None):
    """Return the column to plot, stopping if the choice is unclear.

    name can be a full column name or any part that matches only one column.
    Without it, use the only density column, or the DEFAULT_DENSITY one.
    """
    if name in df.columns:
        return name
    matches = [c for c in df.columns if (name or "density").lower() in str(c).lower()]
    if name is None and len(matches) > 1:
        matches = [c for c in matches if DEFAULT_DENSITY in str(c).lower()] or matches
    if len(matches) == 1:
        return matches[0]
    problem = "Several columns match" if matches else "No column matches"
    choices = "\n  ".join(str(c) for c in matches or df.columns)
    raise SystemExit(
        f"{problem} '{name or 'density'}'. Choose one with --column:\n  {choices}"
    )


def read_data(path, column=None):
    """Read the first sheet of an xlsx file.

    Returns a GeoDataFrame of points with a "value" column, and the name of the
    column that the values came from.
    """
    df = pd.read_excel(path)
    column = find_value_column(df, column)
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise SystemExit(f"Column '{column}' is not numeric")
    columns = [find_column(df, "longitude"), find_column(df, "latitude"), column]
    data = df[columns].set_axis(["longitude", "latitude", "value"], axis=1)

    complete = data.dropna()
    if len(complete) < len(data):
        print(f"Skipping {len(data) - len(complete)} rows with missing values")
    if complete.empty:
        raise SystemExit(f"No data to plot in {path}")
    if not complete["latitude"].between(-90, 90).all():
        raise SystemExit("Found latitudes outside -90 to 90 degrees")

    # Accept either 0 to 360 or -180 to 180 longitudes
    longitude = (complete["longitude"] + 180) % 360 - 180
    gdf = gpd.GeoDataFrame(
        complete[["value"]],
        geometry=gpd.points_from_xy(longitude, complete["latitude"]),
        crs=MERCURY_CRS,
    )
    return gdf, column


def is_gridded(gdf):
    """Return whether every point is at the centre of a CELL_SIZE grid cell."""
    position = np.column_stack([gdf.geometry.x, gdf.geometry.y]) / CELL_SIZE - 0.5
    return np.allclose(position, np.round(position), rtol=0, atol=1e-3)


def points_to_cells(gdf):
    """Replace each point with the grid cell around it."""
    x, y, half = gdf.geometry.x, gdf.geometry.y, CELL_SIZE / 2
    return gdf.set_geometry(
        box(x - half, y - half, x + half, y + half), crs=MERCURY_CRS
    )


def crater_outline(longitude, latitude, diameter_km):
    """Return a circle on the sphere as lines, split where it crosses 180 degrees."""
    radius = diameter_km * 1000 / 2 / MERCURY_RADIUS  # angle from the centre
    bearing = np.linspace(0, 2 * np.pi, 361)
    lon0, lat0 = np.radians([longitude, latitude])
    sin_lat = np.sin(lat0) * np.cos(radius) + np.cos(lat0) * np.sin(radius) * np.cos(
        bearing
    )
    lon = lon0 + np.arctan2(
        np.sin(bearing) * np.sin(radius) * np.cos(lat0),
        np.cos(radius) - np.sin(lat0) * sin_lat,
    )
    lon = (np.degrees(lon) + 180) % 360 - 180
    points = np.column_stack([lon, np.degrees(np.arcsin(np.clip(sin_lat, -1, 1)))])
    breaks = np.flatnonzero(np.abs(np.diff(lon)) > 180) + 1
    return MultiLineString([part for part in np.split(points, breaks) if len(part) > 1])


def read_craters(min_diameter_km):
    """Read the outlines of craters at least min_diameter_km across."""
    df = pd.read_csv(CRATER_FILE)
    df = df[df["Diam_km"] >= min_diameter_km]
    outlines = [
        crater_outline(*row)
        for row in df[["x_coord", "y_coord", "Diam_km"]].itertuples(index=False)
    ]
    return gpd.GeoSeries(outlines, crs=MERCURY_CRS)


def draw_lonlat_axes(ax):
    """Set up whole-globe longitude/latitude axes with a grid."""
    ax.set(
        xlim=(-180, 180),
        ylim=(-90, 90),
        xticks=range(-180, 181, 30),
        yticks=range(-90, 91, 30),
        xlabel="Longitude (°E)",
        ylabel="Latitude (°N)",
    )
    ax.grid(color=GRID_COLOR, linewidth=0.5)
    ax.set_axisbelow(False)  # keep the grid visible on top of data


def draw_projected_globe(ax, crs):
    """Draw the outline of the globe and a labelled 30 degree grid in crs."""
    lats = np.linspace(-90, 90, 181)
    lons = np.linspace(-180, 180, 361)
    meridians = [
        LineString([(lon, lat) for lat in lats]) for lon in range(-150, 151, 30)
    ]
    parallels = [LineString([(lon, lat) for lon in lons]) for lat in range(-60, 61, 30)]
    outline = Polygon(
        [(-180, lat) for lat in lats]
        + [(lon, 90) for lon in lons]
        + [(180, lat) for lat in lats[::-1]]
        + [(lon, -90) for lon in lons[::-1]]
    )
    grid = gpd.GeoSeries(meridians + parallels, crs=MERCURY_CRS).to_crs(crs)
    grid.plot(ax=ax, color=GRID_COLOR, linewidth=0.5, zorder=2.2)
    globe = gpd.GeoSeries([outline], crs=MERCURY_CRS).to_crs(crs)
    globe.boundary.plot(ax=ax, color="black", linewidth=0.8, zorder=3)

    # Latitudes go outside the left edge, longitudes along the equator
    label_lats = range(-60, 61, 30)
    label_lons = range(-120, 121, 60)
    left = gpd.GeoSeries.from_xy([-180] * 5, label_lats, crs=MERCURY_CRS).to_crs(crs)
    equator = gpd.GeoSeries.from_xy(label_lons, [0] * 5, crs=MERCURY_CRS).to_crs(crs)
    style = {"textcoords": "offset points", "fontsize": 9, "zorder": 4}
    for lat, point in zip(label_lats, left):
        text = f"{abs(lat)}°{'N' if lat > 0 else 'S' if lat < 0 else ''}"
        # Shift labels towards the poles to clear the curved outline
        offset = (-5, lat / 10)
        ax.annotate(
            text, (point.x, point.y), xytext=offset, ha="right", va="center", **style
        )
    for lon, point in zip(label_lons, equator):
        text = f"{abs(lon)}°{'E' if lon > 0 else 'W' if lon < 0 else ''}"
        ax.annotate(
            text,
            (point.x, point.y),
            xytext=(0, -4),
            ha="center",
            va="top",
            # White edge keeps the label readable on top of data
            path_effects=[withStroke(linewidth=2.5, foreground="white")],
            **style,
        )
    ax.set_axis_off()


def draw_northern_hemisphere(ax, crs):
    """Draw the equator and a labelled 30 degree grid, seen from above the pole."""
    lons = np.linspace(-180, 180, 721)
    label_lons = range(-150, 181, 30)
    meridians = [LineString([(lon, 0), (lon, 90)]) for lon in label_lons]
    parallels = [LineString([(lon, lat) for lon in lons]) for lat in (30, 60)]
    equator = LineString([(lon, 0) for lon in lons])
    grid = gpd.GeoSeries(meridians + parallels, crs=MERCURY_CRS).to_crs(crs)
    grid.plot(ax=ax, color=GRID_COLOR, linewidth=0.5, zorder=2.2)
    edge = gpd.GeoSeries([equator], crs=MERCURY_CRS).to_crs(crs)
    edge.plot(ax=ax, color="black", linewidth=0.8, zorder=3)

    style = {"textcoords": "offset points", "ha": "center", "fontsize": 9, "zorder": 4}
    points = gpd.GeoSeries.from_xy(label_lons, [0] * 12, crs=MERCURY_CRS).to_crs(crs)
    for lon, point in zip(label_lons, points):
        text = f"{abs(lon)}°{'' if lon in (0, 180) else 'E' if lon > 0 else 'W'}"
        angle = np.arctan2(point.y, point.x)
        offset = (20 * np.cos(angle), 12 * np.sin(angle))
        ax.annotate(text, (point.x, point.y), xytext=offset, va="center", **style)
    # Label the parallels along the 0 degree meridian
    points = gpd.GeoSeries.from_xy([0, 0], [30, 60], crs=MERCURY_CRS).to_crs(crs)
    for lat, point in zip((30, 60), points):
        ax.annotate(
            f"{lat}°N",
            (point.x, point.y),
            xytext=(0, -3),
            va="top",
            path_effects=[withStroke(linewidth=2.5, foreground="white")],
            **style,
        )
    ax.set_axis_off()


def plot_map(
    gdf, column, projection, marker_size=None, craters=None, cmap="viridis"
):
    """Plot values on a map of Mercury, optionally with crater outlines.

    Draws grid cells, or points if marker_size is given.
    """
    crs = PROJECTIONS[projection]
    figsize = (8.5, 7) if projection == "north" else (11, 5.5)
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    if marker_size is None:
        gdf = points_to_cells(gdf)
        # Thin edges in the fill colour hide the seams between cells
        style = {"edgecolor": "face", "linewidth": 0.2}
    else:
        style = {"markersize": marker_size, "linewidth": 0}
    is_density = "density" in column.lower()
    gdf.to_crs(crs).plot(
        ax=ax,
        column="value",
        cmap=cmap,
        zorder=2,
        rasterized=True,  # keeps PDF and SVG files small
        legend=True,
        legend_kwds={
            "label": "Density (kg m$^{-3}$)" if is_density else column,
            "shrink": 0.8,
            "pad": 0.02,
        },
        **style,
    )
    if craters is not None:
        craters.to_crs(crs).plot(ax=ax, color=CRATER_COLOR, linewidth=0.5, zorder=2.6)
    if projection == "equirectangular":
        draw_lonlat_axes(ax)
    elif projection == "north":
        draw_northern_hemisphere(ax, crs)
    else:
        draw_projected_globe(ax, crs)
    # geopandas can stretch longitude/latitude maps based on the data's latitude
    ax.set_aspect("equal")
    ax.set_title("Density on Mercury" if is_density else "Mercury")
    return fig


def main():
    parser = argparse.ArgumentParser(
        description="Plot density data from an xlsx file on a map of Mercury."
    )
    parser.add_argument("input", type=Path, help="xlsx file to plot")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="figure to save, e.g. .png or .pdf (default: <input name>.png in the current folder)",
    )
    parser.add_argument(
        "--column",
        help="column to plot, as a full name or any part that matches only one column "
        f"(default: the density column, or the {DEFAULT_DENSITY} one if there are several)",
    )
    parser.add_argument(
        "--projection",
        choices=PROJECTIONS,
        default="mollweide",
        help="map projection (simple orthogonal grid: equirectangular, northern hemisphere: north, default: %(default)s)",
    )
    parser.add_argument(
        "--cmap",
        default="viridis",
        metavar="NAME",
        help="matplotlib colormap, add _r to a name to reverse it (default: %(default)s)",
    )
    parser.add_argument(
        "--craters",
        action="store_true",
        help="draw crater outlines on top of the data, as circles",
    )
    parser.add_argument(
        "--min-crater-diameter",
        type=float,
        default=100,
        metavar="KM",
        help="smallest crater drawn by --craters, in km (default: %(default)s)",
    )
    parser.add_argument(
        "--marker-size",
        type=float,
        help="draw points with this area in points squared, instead of filled "
        f"{CELL_SIZE} degree grid cells",
    )
    parser.add_argument(
        "--dpi", type=int, default=400, help="figure resolution (default: %(default)s)"
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"file not found: {args.input}")
    if args.cmap not in matplotlib.colormaps:
        parser.error(
            f"unknown colormap '{args.cmap}', see "
            "https://matplotlib.org/stable/gallery/color/colormap_reference.html"
        )
    output = args.output or Path(f"{args.input.stem}.png")

    gdf, column = read_data(args.input, args.column)
    print(f"Plotting column {column}")
    marker_size = args.marker_size
    if marker_size is None and not is_gridded(gdf):
        print(f"Data is not on a {CELL_SIZE} degree grid, so drawing points")
        marker_size = DEFAULT_MARKER_SIZE
    if args.projection == "north":
        northern = gdf[gdf.geometry.y >= 0]
        if northern.empty:
            raise SystemExit("No data in the northern hemisphere")
        if len(northern) < len(gdf):
            print(f"Leaving out {len(gdf) - len(northern)} points south of the equator")
        gdf = northern
    craters = None
    if args.craters:
        if not CRATER_FILE.is_file():
            parser.error(f"crater catalogue not found: {CRATER_FILE}")
        craters = read_craters(args.min_crater_diameter)
        if args.projection == "north":
            craters = craters.intersection(box(-180, 0, 180, 90))
            craters = craters[~craters.is_empty]
        if craters.empty:
            parser.error(f"no craters of {args.min_crater_diameter:g} km or more")
        print(f"Drawing {len(craters)} craters")
    fig = plot_map(
        gdf,
        column,
        args.projection,
        marker_size,
        craters,
        cmap=args.cmap,
    )
    fig.savefig(output, dpi=args.dpi)
    print(f"Plotted {len(gdf)} points to {output}")


if __name__ == "__main__":
    main()
