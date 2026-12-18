#!/usr/bin/env python3
"""Plot longitude, latitude, density data from an xlsx file on a map of Mercury.

Examples:
    python plot_density.py data/Density_for_Cian.xlsx
    python plot_density.py data/Density_for_Cian.xlsx -o map.pdf --marker-size 10
    python plot_density.py data/Density_for_Cian.xlsx --projection robinson
    python plot_density.py data/Density_for_Cian.xlsx --no-craters
    python plot_density.py data/Density_for_Cian.xlsx --basins
    python plot_density.py data/Density_for_Cian.xlsx --basins all
    python plot_density.py data/Density_for_Cian.xlsx --column crystalline --label "Crystalline density (kg m$^{-3}$)"
    python plot_density.py data/Density_for_Cian.xlsx --no-crop
    python plot_density.py data/Density_for_Cian.xlsx --projection equirectangular --lat-stretch 2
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

# Map projections. Equirectangular plots longitude and latitude directly, so it
# stays in MERCURY_CRS. The others are centred on 0 degrees, and to_map shifts
# longitudes by 180 degrees first so that the maps run from 0 to 360.
PROJECTIONS = {
    "mollweide": f"+proj=moll +lon_0=0 +R={MERCURY_RADIUS} +units=m +type=crs",
    "robinson": f"+proj=robin +lon_0=0 +R={MERCURY_RADIUS} +units=m +type=crs",
    "equirectangular": MERCURY_CRS,
}

GRID_COLOR = "#bbbbbb"
CRATER_COLOR = "#444444"
BASIN_COLOR = "#111111"

# Density column to use when a file has several and --column is not given
DEFAULT_DENSITY = "g045"

# Spacing of the data grid in degrees. Points are at the centres of the cells.
CELL_SIZE = 0.5
DEFAULT_MARKER_SIZE = 4  # for data that is not on the grid

# Hall et al. (2020), MIXS Crater Catalogue, University of Leicester, CC0.
# https://doi.org/10.25392/leicester.data.12045216.v1
CRATER_FILE = Path(__file__).resolve().parent / "data" / "MIXS_Crater_Catalogue.csv"

# Orgel et al. (2020), impact basins of 300 km or more, Mendeley Data, CC0.
# https://doi.org/10.17632/vf2sfbdvzr.1
BASIN_FILE = (
    Path(__file__).resolve().parent
    / "data"
    / "Orgel_etal_Mercury basins_data repository file"
    / "Basin_Density"
    / "CRATER_Csilla_Basins_2018_V5_All_Basins.shp"
)
# Line style for each confidence level in the catalogue
BASIN_STYLES = {"Certain": "-", "Probable": "--", "Suggestion": ":"}
BASIN_LABELS = {
    "Certain": "Certain basin",
    "Probable": "Probable basin",
    "Suggestion": "Suggested basin",
}
# Confidence levels drawn by each --basins choice
BASIN_CHOICES = {
    "certain": ["Certain"],
    "probable": ["Certain", "Probable"],
    "all": list(BASIN_STYLES),
}


def to_map(geo, crs):
    """Return a GeoSeries or GeoDataFrame in MERCURY_CRS converted to crs."""
    if crs == MERCURY_CRS:
        return geo
    # PROJ wraps longitudes to -180 to 180 around the centre of the map, which
    # would put 0 and 360 in the same place.
    shifted = geo.geometry.translate(xoff=-180)
    if isinstance(geo, gpd.GeoDataFrame):
        shifted = geo.set_geometry(shifted)
    return shifted.to_crs(crs)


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

    # Accept either 0 to 360 or -180 to 180 longitudes, and plot 0 to 360
    longitude = complete["longitude"] % 360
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
    """Return a circle on the sphere as lines, split where it crosses 0 degrees."""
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
    lon = np.degrees(lon) % 360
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


def read_basins(choice):
    """Read the outlines of basins with the confidence levels for choice.

    Returns a GeoDataFrame with a "confidence" column.
    """
    df = gpd.read_file(BASIN_FILE, ignore_geometry=True)
    df = df[df["Confidence"].isin(BASIN_CHOICES[choice])]
    # Circles from the centres and diameters, like the craters. The published
    # outlines have false edges where they cross the edge of the map.
    outlines = [
        crater_outline(*row)
        for row in df[["x_coord", "y_coord", "Diam_km"]].itertuples(index=False)
    ]
    return gpd.GeoDataFrame(
        {"confidence": df["Confidence"].to_numpy()}, geometry=outlines, crs=MERCURY_CRS
    )


def crop_lines(geo, south, north):
    """Return the parts of the lines in geo between latitudes south and north."""
    cropped = geo.geometry.intersection(box(0, south, 360, north))
    if isinstance(geo, gpd.GeoDataFrame):
        cropped = geo.set_geometry(cropped)
    return cropped[~cropped.is_empty]


def data_latitudes(gdf):
    """Return the latitude range of the data, rounded outwards to 10 degrees."""
    south = min(np.floor(gdf.geometry.y.min() / 10) * 10, 80)
    north = max(np.ceil(gdf.geometry.y.max() / 10) * 10, south + 10)
    return int(south), int(north)


def latitude_lines(south, north):
    """Return round latitudes from south to north for grid lines."""
    step = 30 if north - south > 60 else 10
    return range(-(-south // step) * step, north + 1, step)


def format_lon(lon):
    return f"{lon}°E"


def format_lat(lat):
    return f"{abs(lat)}°{'N' if lat > 0 else 'S' if lat < 0 else ''}"


def draw_lonlat_axes(ax, south, north):
    """Set up longitude/latitude axes with a grid."""
    ax.set(
        xlim=(0, 360),
        ylim=(south, north),
        xticks=range(0, 361, 30),
        yticks=latitude_lines(south, north),
        xlabel="Longitude (°E)",
        ylabel="Latitude (°N)",
    )
    ax.grid(color=GRID_COLOR, linewidth=0.5)
    ax.set_axisbelow(False)  # keep the grid visible on top of data


def map_outline(south, north):
    """Return the edge of the map, with enough points to follow curves."""
    lons = np.linspace(0, 360, 361)
    lats = np.linspace(south, north, 181)
    return Polygon(
        [(0, lat) for lat in lats]
        + [(lon, north) for lon in lons]
        + [(360, lat) for lat in lats[::-1]]
        + [(lon, south) for lon in lons[::-1]]
    )


def draw_projected_map(ax, crs, south, north):
    """Draw the outline of the map and a labelled grid in crs."""
    grid_lons = range(0, 361, 30)
    grid_lats = latitude_lines(south, north)
    lats = np.linspace(south, north, 181)
    meridians = [LineString([(lon, lat) for lat in lats]) for lon in grid_lons]
    # Parallels are straight lines in these projections
    parallels = [LineString([(0, lat), (360, lat)]) for lat in grid_lats]
    grid = to_map(gpd.GeoSeries(meridians + parallels, crs=MERCURY_CRS), crs)
    grid.plot(ax=ax, color=GRID_COLOR, linewidth=0.5, zorder=2.2)
    edge = to_map(gpd.GeoSeries([map_outline(south, north)], crs=MERCURY_CRS), crs)
    edge.boundary.plot(ax=ax, color="black", linewidth=0.8, zorder=3)

    # Latitudes go outside the left edge
    style = {"textcoords": "offset points", "fontsize": 9, "zorder": 4}
    label_lats = [lat for lat in grid_lats if abs(lat) < 90]
    points = gpd.GeoSeries.from_xy([0] * len(label_lats), label_lats, crs=MERCURY_CRS)
    for lat, point in zip(label_lats, to_map(points, crs)):
        ax.annotate(
            format_lat(lat),
            (point.x, point.y),
            # Shift labels towards the poles to clear the curved outline
            xytext=(-5, lat / 10),
            ha="right",
            va="center",
            **style,
        )

    # Longitudes go outside the bottom or top edge, unless those are the poles
    label_lons = range(0, 361, 60)
    above = south == -90 and north < 90
    if south > -90:
        label_lat = south
    elif above:
        label_lat = north
    else:
        label_lat = 0
        label_lons = range(60, 301, 60)
    points = gpd.GeoSeries.from_xy(
        label_lons, [label_lat] * len(label_lons), crs=MERCURY_CRS
    )
    for lon, point in zip(label_lons, to_map(points, crs)):
        ax.annotate(
            format_lon(lon),
            (point.x, point.y),
            xytext=(0, 4 if above else -4),
            ha="center",
            va="bottom" if above else "top",
            # White edge keeps the label readable on top of data
            path_effects=[withStroke(linewidth=2.5, foreground="white")],
            **style,
        )
    ax.set_axis_off()


def plot_map(
    gdf,
    label,
    projection,
    latitudes=(-90, 90),
    marker_size=None,
    craters=None,
    basins=None,
    cmap="viridis",
    lat_stretch=1,
):
    """Plot values on a map of Mercury, optionally with crater and basin outlines.

    label goes on the colour bar.
    Draws grid cells, or points if marker_size is given. The map covers the given
    (south, north) latitudes and all longitudes. lat_stretch is the length of a degree
    of latitude relative to a degree of longitude, for the equirectangular projection.
    """
    crs = PROJECTIONS[projection]
    south, north = latitudes
    # Fit the figure around the map
    outline = to_map(gpd.GeoSeries([map_outline(south, north)], crs=MERCURY_CRS), crs)
    left, bottom, right, top = outline.total_bounds
    height = 9 * lat_stretch * (top - bottom) / (right - left)
    figsize = (11, max(height + 1, 3))
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    if marker_size is None:
        gdf = points_to_cells(gdf)
        # Thin edges in the fill colour hide the seams between cells
        style = {"edgecolor": "face", "linewidth": 0.2}
    else:
        style = {"markersize": marker_size, "linewidth": 0}
    to_map(gdf, crs).plot(
        ax=ax,
        column="value",
        cmap=cmap,
        zorder=2,
        rasterized=True,  # keeps PDF and SVG files small
        legend=True,
        legend_kwds={
            "label": label,
            "shrink": 0.8,
            "pad": 0.02,
        },
        **style,
    )
    if craters is not None:
        to_map(craters, crs).plot(ax=ax, color=CRATER_COLOR, linewidth=0.5, zorder=2.6)
    if basins is not None:
        handles = []
        for confidence, group in basins.groupby("confidence"):
            style = {"color": BASIN_COLOR, "linestyle": BASIN_STYLES[confidence]}
            to_map(group, crs).plot(ax=ax, linewidth=1, zorder=2.7, **style)
            handles.append(plt.Line2D([], [], label=BASIN_LABELS[confidence], **style))
        if len(handles) > 1:
            fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    if projection == "equirectangular":
        draw_lonlat_axes(ax, south, north)
    else:
        draw_projected_map(ax, crs, south, north)
    # geopandas can stretch longitude/latitude maps based on the data's latitude
    ax.set_aspect(lat_stretch)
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
        "--label",
        help="colour bar label (default: the --column argument, or "
        "'Density (kg m^-3)' without it)",
    )
    parser.add_argument(
        "--projection",
        choices=PROJECTIONS,
        default="equirectangular",
        help="map projection (default: %(default)s)",
    )
    parser.add_argument(
        "--lat-stretch",
        type=float,
        default=1,
        metavar="FACTOR",
        help="stretch the latitude axis by this factor, only with the default equirectangular projection "
        "(default: %(default)s, the same scale as longitude)",
    )
    parser.add_argument(
        "--crop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="crop the map to the latitudes of the data, or show the whole globe "
        "with --no-crop (default: crop)",
    )
    parser.add_argument(
        "--cmap",
        default="viridis",
        metavar="NAME",
        help="matplotlib colormap, add _r to a name to reverse it (default: %(default)s)",
    )
    parser.add_argument(
        "--craters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="draw crater outlines on top of the data, as circles, or leave them "
        "out with --no-craters (default: draw them)",
    )
    parser.add_argument(
        "--min-crater-diameter",
        type=float,
        default=100,
        metavar="KM",
        help="smallest crater drawn by --craters, in km (default: %(default)s)",
    )
    parser.add_argument(
        "--basins",
        nargs="?",
        const="certain",
        choices=BASIN_CHOICES,
        help="draw impact basin outlines from Orgel et al. (2020), as circles: "
        "certain basins (the default with no choice), probable to add the probable "
        "ones, or all to add the suggested ones too",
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
    if not 0 < args.lat_stretch < float("inf"):
        parser.error("--lat-stretch must be a number above 0")
    if args.lat_stretch != 1 and args.projection != "equirectangular":
        parser.error("--lat-stretch only works with --projection equirectangular")
    output = args.output or Path(f"{args.input.stem}.png")

    gdf, column = read_data(args.input, args.column)
    print(f"Plotting column {column}")
    marker_size = args.marker_size
    if marker_size is None and not is_gridded(gdf):
        print(f"Data is not on a {CELL_SIZE} degree grid, so drawing points")
        marker_size = DEFAULT_MARKER_SIZE
    south, north = data_latitudes(gdf) if args.crop else (-90, 90)
    print(f"Map covers latitudes {format_lat(south)} to {format_lat(north)}")
    craters = None
    if args.craters:
        if not CRATER_FILE.is_file():
            parser.error(f"crater catalogue not found: {CRATER_FILE}")
        craters = crop_lines(read_craters(args.min_crater_diameter), south, north)
        print(f"Drawing {len(craters)} craters")
        if craters.empty:
            craters = None
    basins = None
    if args.basins:
        if not BASIN_FILE.is_file():
            parser.error(f"basin catalogue not found: {BASIN_FILE}")
        basins = crop_lines(read_basins(args.basins), south, north)
        print(f"Drawing {len(basins)} basins")
        if basins.empty:
            basins = None
    label = args.label or args.column or "Density (kg m$^{-3}$)"
    fig = plot_map(
        gdf,
        label,
        args.projection,
        (south, north),
        marker_size,
        craters,
        basins,
        cmap=args.cmap,
        lat_stretch=args.lat_stretch,
    )
    fig.savefig(output, dpi=args.dpi)
    print(f"Plotted {len(gdf)} points to {output}")


if __name__ == "__main__":
    main()
