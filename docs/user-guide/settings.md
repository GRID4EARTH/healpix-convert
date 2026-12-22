# Conversion settings

:::{note}
This page is a first draft. Each setting is also documented in the source code
of `healpix_convert.settings`.
:::

The conversion settings are a {py:class}`~healpix_convert.ConvertSettings`
object (a [Pydantic](https://docs.pydantic.dev) model), validated when it is
created. Create it from a dictionary or a JSON string, or start from the
predefined settings of a supported product:

```python
import healpix_convert as hc

settings = hc.ConvertSettings.from_dict({"group_settings": {...}})
settings = hc.ConvertSettings.from_json(json_string)
settings = hc.get_settings("era5")  # or "cams-eac4", "climatedt-sfc", "dem-glo30"
```

`to_dict()` and `to_json()` give the settings back, e.g., to store them or to
pass them to other jobs. The settings are also recorded in the metadata of the
output dataset (see {doc}`metadata`).

Settings written as JSON can be checked against the
[JSON schema](https://raw.githubusercontent.com/GRID4EARTH/healpix-convert/main/convert-settings.schema.json)
generated from the model, e.g., to get completion and validation in an editor.

## Top-level settings

- `group_settings`: the conversion settings of each group to convert, keyed by
  the path of the group in the input datasets (e.g.,
  `"measurements/land_cover"`). Every group with spatial data must have
  settings, unless it is excluded.
- `exclude_groups`: the paths of the input groups left out of the output
  dataset.
- `copy_groups`: the non-spatial input groups (groups with data but without
  latitude / longitude, e.g. tables per band and detector) copied unchanged to
  the output dataset, at the same path, keyed by that path (relative to the
  root; a leading `/` is ignored). The arrays of the group (not its subgroups:
  list them too) are copied with Zarr, without CF decoding or encoding: their
  stored values, data types, fill values, dimension names and attributes, and
  the attributes of the group, are written as they are. The fill value of a
  Zarr v2 input array is also written as its `_FillValue` attribute (as xarray
  writes it), so that xarray reads the copy as the input; not for booleans (a
  fill value of a boolean array is not a missing value), and a Zarr v2
  datetime or timedelta array with a fill value is refused. Numeric, complex,
  boolean, datetime and timedelta arrays can be copied; a string array is
  refused (leave it out). Each array is written in one chunk with the default
  codecs, and the group is read whole, once per input: it is meant for tables,
  not for large arrays. Each entry may give `drop_variables`: the variables
  left out of the copy (names or regular expressions matched against the whole
  name). With several input datasets, the group must be the same in all of
  them (same arrays, dimensions, data types, stored values, fill values and
  attributes, and the same attributes of the group). The copied groups are
  read whole from every input and checked by the preparation stage
  (`prepare_healpix_dataset`), before anything is written,
  so a group that cannot be copied stops the conversion before it starts:
  leave the variables at fault out with `drop_variables`. A listed group with
  attributes only (or whose variables are all left out) is written with its
  attributes. A non-spatial group that is not listed is not written (a warning
  is logged); a listed group that the inputs do not have, or that the `groups`
  selection leaves out, gives a warning. A group with latitude / longitude
  cannot be copied, nor a group that is converted, excluded, a multiscale
  group, or below an excluded or a multiscale group. A copied group gets
  consolidated metadata of its own when the HEALPix groups do
  (`metadata.consolidate.healpix_groups`). The values are those of the input,
  in the native byte order (a big-endian input array is written little-endian),
  and a Zarr v2 array without fill value gets the Zarr v3 default (0, NaT).
- `multiscale_settings`: the input groups (`groups`) converted as multiscale
  groups. Their children groups are converted at different refinement levels and
  written as `<group>/<refinement level>` in the output, with metadata following
  the Multiscales Zarr convention. `add_healpix_positioning` (default `False`)
  adds the HEALPix grid of each level to that metadata, which repeats it in
  every item of that level. `asset_type` says what a layout item of that
  metadata refers to: a level group (`"group"`), one array of a level
  (`"array"`), or the level groups where they describe every level and the
  arrays otherwise (`"auto"`, the default; see {doc}`pyramids`).
  `pyramid_groups` gives the pyramid settings of (some of) those groups, see
  below.
- `metadata`: the conventions followed by the output dataset and the STAC
  metadata written in its root group (see {doc}`metadata`).

## Group settings

Each entry of `group_settings` has the following fields.

### `healpix`: output HEALPix grid

| Field               | Default      | Description                                                    |
| ------------------- | ------------ | -------------------------------------------------------------- |
| `refinement_level`  | (required)   | HEALPix refinement level, from 0 to 29 (`None` with `"zuniq"`) |
| `indexing_scheme`   | `"nested"`   | `"nested"`, `"ring"` or `"zuniq"`                              |
| `ellipsoid`         | (sphere)     | `{"name": "wgs84"}` for the WGS84 ellipsoid                    |
| `spatial_dimension` | `"cells"`    | Name of the HEALPix cell dimension                             |
| `coordinate`        | `"cell_ids"` | Name of the cell ids coordinate                                |
| `compression`       | `"none"`     | Cell ids compression: `"compacted"` or `"ranges"`              |

### `chunk`: chunks along the HEALPix cell dimension

`method` selects how the output arrays are chunked along the HEALPix cell
dimension:

- `"no_chunk"`: a single chunk, the whole group is resampled at once.
- `"healpix_cell_dense"`: one chunk per HEALPix cell of a coarser level
  (`healpix`, with the nested indexing scheme), densely filled with all its
  children cells at the output refinement level: $4^{(l - l_c)}$ cells per
  chunk, where $l$ is the output refinement level and $l_c$ the chunk level.
  `chunk_buffer_width` (default: 60) widens each chunk when selecting the
  input data to resample: in CRS units for projected coordinates, in metres
  for longitude / latitude coordinates. For 2-D (curvilinear)
  longitude / latitude coordinates the input points of the chunk are those inside
  it and inside a one-cell ring of HEALPix cells around it, at the finest level
  for which the ring is at least `chunk_buffer_width` wide everywhere on the
  sphere: every input point within `chunk_buffer_width` metres of the chunk is
  selected. The ring is up to about three times wider than requested, and the
  input points per chunk grow accordingly: for a chunk of level 7, the selected
  area is 1.13, 1.27 and 1.56 times the chunk for 900, 1500 and 3000 m
  (1.06, 1.06 and 1.13 times before the ring was made at least as wide as the
  buffer). With a buffer of zero only the points inside the chunk are selected.
  `processing_level` (default: none) splits each chunk into processing cells of
  a finer level that are resampled one at a time, see below.
- `"healpix_cell_sparse"`: one chunk per HEALPix cell of a coarser level
  (`healpix`), holding only the cells that contain input data points (e.g.,
  with the `"cell-point"` resampler), up to `chunk_size` cells per chunk.

Chunks are the unit of parallelism: each one can be converted independently
(see {doc}`dask` and the {doc}`../tutorials/quickstart`).

#### `processing_level`: resample a chunk in parts (memory)

By default a chunk is resampled in one go: all its input points and all its
output cells are in memory for one solve. For a chunk (or a shard, with
`chunk_level_offset`) of millions of output cells and a kernel-based resampler
such as `"psf"`, that one solve can need more memory than a worker has.

With `processing_level` $l_p$ (with $l_c \le l_p \le l$) the chunk is split into
$4^{(l_p - l_c)}$ processing cells. The input points of each one (plus
`chunk_buffer_width` around it) are selected and resampled on their own, so a
resampling task holds the resampler of one processing cell only. With a
distributed dask client each processing cell is a task, and one more task per
chunk writes it once, as a whole, from the values of its processing cells (a
partial write of a shard reads and rewrites the whole shard, and concurrent
partial writes of one shard from several tasks would race). Without a client
the processing cells of a chunk are resampled one after the other.

```python
"chunk": {
    "method": "healpix_cell_dense",
    "healpix": {"indexing_scheme": "nested", "ellipsoid": {"name": "wgs84"}, "refinement_level": 6},
    "chunk_buffer_width": 20_000,
    "processing_level": 8,  # 16 processing cells per chunk
}
```

- It is for memory only, not a way to change the values. The output has the
  same cells, layout, data type and fill value as without it, but its values
  depend on the processing cell: each processing cell is resampled from the
  input points inside it and inside the buffer around it, so near the edge of a
  processing cell a kernel resampler (e.g. `"psf"`) sees less input than in a
  single solve, as it does near the edge of a chunk. The values agree with a
  single solve only if `chunk_buffer_width` is wide (several kernel widths),
  and then only to the accuracy of the (iterative) solver. The tests check this
  for one synthetic smooth field (a buffer of about 8 kernel widths, agreement
  to a relative 1e-3), and check that values near the processing cell edges do
  differ without a buffer. Compare a converted cell with and without the
  setting before relying on it.
- The resampled values of all the processing cells of a chunk are held until
  the chunk is written, so the saving is on the resampler (the sparse matrix
  and its solve), not on the output values of the chunk. A smaller processing
  cell means more tasks, and more input points selected twice (the buffer
  around each cell), so the conversion is slower. For the curvilinear
  (2-D coordinates) selection the whole input is scanned once for each
  processing cell, so the selection cost grows with the number of processing
  cells (and with the size of the input).
- For the curvilinear (2-D coordinates) selection, the buffer is applied around
  each processing cell as a one-cell ring of HEALPix cells, as for a chunk; a
  buffer wider than a processing cell is accepted, but it has a cost: the ring is
  then made of cells coarser than the processing cell, so the input of a
  processing cell is that of the ring around its parent cell (with its
  siblings). A finer `processing_level` then lowers the output of each task
  only, not its input, while the number of tasks and of selection scans of the
  input grows; a warning is logged when the converter is created. Keep the
  buffer narrower than the processing cell (ring level at least the processing
  level) for the input of a task to shrink with a finer `processing_level`.
- Only with `"healpix_cell_dense"`. A `processing_level` coarser than the chunk
  level, finer than the output level, or more than 4 levels finer than the
  chunk level (more than 256 processing cells per chunk) is rejected when the
  settings are read.

:::{note}
The `"healpix_cell_dense"` and `"healpix_cell_sparse"` methods currently need
an `ellipsoid` in both the output and the chunk grids (`healpix`), e.g.,
`{"name": "wgs84"}`. Only `"no_chunk"` works on the sphere.
:::

### `resampler`: resampling method

`name` selects the resampling method of
[healpix-resample](https://grid4earth.eu/healpix-resample/):

| `name`            | healpix-resample class  | Method                                                   |
| ----------------- | ----------------------- | -------------------------------------------------------- |
| `"nearest"`       | `NearestResampler`      | Nearest neighbor (k = 1)                                 |
| `"bilinear"`      | `BilinearResampler`     | Bilinear interpolation (k = 4)                           |
| `"grid-bilinear"` | `GridBilinearResampler` | Bilinear interpolation of a lon/lat grid at cell centres |
| `"k-nearest"`     | `KNeighborsResampler`   | k-nearest neighbors interpolation                        |
| `"psf"`           | `PSFResampler`          | Point spread function (PSF) interpolation                |
| `"cell-point"`    | `CellPointResampler`    | Cell points (refinement level 29 only)                   |

`init_params` are passed to the constructor of the resampler class and
`resample_params` to its `resample()` method. Each value of `resample_params`
is either used for all the data variables of the group, or given per variable
as a dictionary keyed by variable name.

`"grid-bilinear"` is for input groups with rectilinear (1-D) longitude and
latitude coordinates, converted by dense chunks (`healpix_cell_dense`). Each
cell is interpolated from the 4 grid nodes around its centre, so the result is
exact for a field linear in longitude and latitude. The input window of each
chunk is widened by one grid step, whatever `chunk_buffer_width`. Input
datasets with their own longitude axes, one above the other (for example tiles
of different longitude spacing), are interpolated across the gap between them
when it is about one row. Inputs that lie side by side at the same latitudes
(for example neighbouring tiles of a projected product, each with its own
coarse lon/lat grid) are interpolated each on its own, and the cells covered
by several of them get the mean of their values. `init_params` take `min_weight`, the
share of a cell's corner weight that must be on valid (non-NaN) nodes: 0.5 by
default, `{"min_weight": 1.0}` to require all 4 nodes. It needs a
healpix-resample version that provides `GridBilinearResampler`.

With the `"bilinear"`, `"grid-bilinear"` and `"psf"` methods, the resampled
variables are written as `float64`. The other methods keep the data type of the input variables. The
`output_dtype` group setting (below) chooses another floating-point data type.

### Other group settings

- `metadata`: `exclude_attrs` lists the names (or regular expressions matching
  the whole name) of the input attributes not copied to the output, and
  `override_attrs` sets attributes on the output variables (see below).
- `codecs`: the Zarr codecs of the resampled data variables (Zarr's defaults
  if not set). Each codec must be registered with Zarr where the settings are
  created.
- `healpix_coordinate_codecs`: the Zarr codecs of the cell ids coordinate
  (Zarr's defaults if not set).
- `output_dtype`: the floating-point data type of the resampled data variables, e.g.
  `"float16"` or `"float32"` (see above if not set). The results of the
  resampling are cast when they are written, and the derived levels of a
  pyramid have the data type of the converted level.
- `extra_dimensions`: how several input datasets are aligned along a
  non-spatial dimension (see below).

When a group is converted from several input datasets, they must agree on
every non-spatial dimension: same size and, where there is a coordinate, same
labels. A dimension along which they differ, e.g. the detectors that see each
Sentinel-2 tile, needs an entry in `extra_dimensions`, with the `join` used to
align the inputs on the labels of its coordinate:

- `"outer"`, `"inner"`: the union, or the intersection, of their labels;
- `"exact"`: the same labels in every input (error otherwise);
- `"reindex"`: the fixed `labels` given with it, the same for every conversion,
  so that outputs converted from different inputs share their labels:

```python
"extra_dimensions": {
    "detector": {"join": "reindex", "labels": ["d01", "d02", "d03", "d04"]},
}
```

Where an input has no value for a label of the output, its values are missing
(NaN).

`override_attrs` sets attributes on the output variables whose name matches a
pattern (an exact name or a regular expression matched against the whole name),
e.g. for bands that the input stores packed:

```python
"metadata": {
    "exclude_attrs": ["history"],
    "override_attrs": {"b0[1-9]|b8a|b1[0-2]": {"units": "1"}},
}
```

An override wins over `exclude_attrs`, and the last of several matching
patterns wins. The attributes written by `healpix-convert` itself
(`grid_mapping`, `coordinates`) keep precedence.

## Changing the settings of all groups

{py:meth}`~healpix_convert.ConvertSettings.filter_and_replace` applies a
function to the settings of each group (given as dictionaries) and returns new,
validated settings:

```python
def set_level(group, group_settings):
    group_settings["healpix"]["refinement_level"] = 8
    return group_settings


settings = settings.filter_and_replace(set_level)
```

## Pyramid settings

Each entry of `multiscale_settings.pyramid_groups` is the path of a multiscale
group (it must also be listed in `multiscale_settings.groups`) and the settings
of the pyramid derived for it by
{py:func}`~healpix_convert.generate_pyramids` (see {doc}`pyramids`).

| Field            | Default     | Description                                                            |
| ---------------- | ----------- | ---------------------------------------------------------------------- |
| `derived_levels` | (required)  | Refinement levels of the pyramid to generate                           |
| `subgroup_name`  | `None`      | Name of a child group of the multiscale group for the derived levels   |
| `reduce`         | `"mean"`    | `"mean"`, `"min"`, `"max"` or `"sum"`                                  |
| `coarsen_from`   | `"nearest"` | Native level a variable converted at several levels is aggregated from |

```python
settings = hc.ConvertSettings.from_dict(
    {
        "multiscale_settings": {
            "groups": ["measurements/reflectance"],
            "pyramid_groups": {
                "measurements/reflectance": {"derived_levels": [12, 10, 8]},
            },
        },
        "group_settings": {...},
    }
)
```

Each level of `derived_levels` must be coarser than the finest native level of
the group and must not be one of its native levels, which are converted from
the input data.

Every child group of a pyramid multiscale group must be converted with the
`healpix_cell_dense` chunk method: the cells of such a chunk are all the
children of one HEALPix cell, which is what the pyramid stage relies on. The
chunks of the derived levels are HEALPix cells as well, sized by a heuristic
(see {doc}`pyramids`).
