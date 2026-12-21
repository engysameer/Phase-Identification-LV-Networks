import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
import pandapower as pp


# ============================================================
# USER PATHS
# ============================================================
DATA_ROOT = (
    r"C:\Users\Engy\Documents\Engy\PhD\PhD"
    r"\IEEE\European_LV_Test_Feeder_v2\European_LV_CSV"
)

BUSCOORDS_CSV = os.path.join(DATA_ROOT, "Buscoords.csv")
LINECODES_CSV = os.path.join(DATA_ROOT, "LineCodes.csv")
LINES_CSV = os.path.join(DATA_ROOT, "Lines.csv")
TRANSFORMER_CSV = os.path.join(DATA_ROOT, "Transformer.csv")
SOURCE_TXT = os.path.join(DATA_ROOT, "Source.csv")

# OpenDSS file containing `New Load... bus1=...` definitions.
# Set this to its exact path if it is not found automatically.
LOADS_FILE = None  # Optional explicit path to Loads.csv or Loads.dss



# ============================================================
# DEFAULT SOURCE VALUES
# ============================================================
SOURCE_VOLTAGE_KV = 11.0
SOURCE_PU = 1.05
SOURCE_ISC3_A = 3000.0
SOURCE_ISC1_A = 5.0


# ============================================================
# BASIC HELPERS
# ============================================================
def find_file_or_raise(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    return path


def normalize_columns(df):
    df = df.copy()
    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    return df


def line_length_to_km(length_value, units):
    length = float(length_value)
    units = str(units).strip().lower()

    if units in {"m", "meter", "meters"}:
        return length / 1000.0

    if units in {"km", "kilometer", "kilometers"}:
        return length

    if units in {"ft", "feet"}:
        return length * 0.0003048

    if units in {"mi", "mile", "miles"}:
        return length * 1.609344

    raise ValueError(
        f"Unsupported line length unit: {units}"
    )


def ohm_per_unit_to_ohm_per_km(value, units):
    value = float(value)
    units = str(units).strip().lower()

    if units in {"km", "kilometer", "kilometers"}:
        return value

    if units in {"m", "meter", "meters"}:
        return value * 1000.0

    if units in {"ft", "feet"}:
        return value / 0.0003048

    if units in {"mi", "mile", "miles"}:
        return value / 1.609344

    raise ValueError(
        f"Unsupported impedance unit: {units}"
    )


# ============================================================
# READ BUS COORDINATES
# ============================================================
def load_buscoords_csv(path):
    df = normalize_columns(
        pd.read_csv(
            path,
            sep=None,
            engine="python"
        )
    )

    bus_column = None

    possible_bus_columns = {
        "busname",
        "bus",
        "name",
        "bus_name"
    }

    for column in df.columns:
        if column.lower() in possible_bus_columns:
            bus_column = column
            break

    if bus_column is None:
        bus_column = df.columns[0]

    df["bus_name"] = (
        df[bus_column]
        .astype(str)
        .str.strip()
    )

    return (
        df
        .drop_duplicates(subset=["bus_name"])
        .reset_index(drop=True)
    )


# ============================================================
# READ LINE CODES
# ============================================================
def load_linecodes_csv(path):
    df = normalize_columns(
        pd.read_csv(
            path,
            sep=None,
            engine="python"
        )
    )

    required_columns = [
        "Name",
        "nphases",
        "R1",
        "X1",
        "R0",
        "X0",
        "Units",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "LineCodes.csv is missing columns: "
            f"{missing_columns}"
        )

    df["code_name"] = (
        df["Name"]
        .astype(str)
        .str.strip()
    )

    return df.reset_index(drop=True)


# ============================================================
# READ LINES
# ============================================================
def load_lines_csv(path):
    df = normalize_columns(
        pd.read_csv(
            path,
            sep=None,
            engine="python"
        )
    )

    required_columns = [
        "Name",
        "Bus1",
        "Bus2",
        "Phases",
        "Length",
        "Units",
        "LineCode",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Lines.csv is missing columns: "
            f"{missing_columns}"
        )

    df["line_name"] = (
        df["Name"]
        .astype(str)
        .str.strip()
    )

    df["bus1_name"] = (
        df["Bus1"]
        .astype(str)
        .str.strip()
    )

    df["bus2_name"] = (
        df["Bus2"]
        .astype(str)
        .str.strip()
    )

    df["linecode_name"] = (
        df["LineCode"]
        .astype(str)
        .str.strip()
    )

    return df.reset_index(drop=True)


# ============================================================
# READ TRANSFORMER
# ============================================================
def load_transformer_csv(path):
    df = normalize_columns(
        pd.read_csv(
            path,
            sep=None,
            engine="python"
        )
    )

    if len(df) == 0:
        raise ValueError(
            "Transformer.csv is empty."
        )

    if len(df) > 1:
        print(
            "Warning: Transformer.csv contains "
            "multiple rows. Only the first "
            "transformer will be used."
        )

    required_columns = [
        "Name",
        "phases",
        "bus1",
        "bus2",
        "kV_pri",
        "kV_sec",
        "MVA",
        "Conn_pri",
        "Conn_sec",
        "%XHL",
        "% resistance",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Transformer.csv is missing columns: "
            f"{missing_columns}"
        )

    row = df.iloc[0]

    transformer = {
        "name": str(row["Name"]).strip(),
        "phases": int(row["phases"]),
        "bus1": str(row["bus1"]).strip(),
        "bus2": str(row["bus2"]).strip(),
        "kV_pri": float(row["kV_pri"]),
        "kV_sec": float(row["kV_sec"]),
        "MVA": float(row["MVA"]),
        "Conn_pri": str(
            row["Conn_pri"]
        ).strip().lower(),
        "Conn_sec": str(
            row["Conn_sec"]
        ).strip().lower(),
        "x_percent": float(row["%XHL"]),
        "r_percent": float(row["% resistance"]),
    }

    return transformer


# ============================================================
# READ SOURCE
# ============================================================
def load_source_from_text(path):
    source = {
        "Voltage_kV": SOURCE_VOLTAGE_KV,
        "pu": SOURCE_PU,
        "ISC3_A": SOURCE_ISC3_A,
        "ISC1_A": SOURCE_ISC1_A,
    }

    if not os.path.exists(path):
        print(
            "Source.txt was not found. "
            "Default source values will be used."
        )

        return source

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:
        text = file.read()

    voltage_match = re.search(
        r"Voltage\s*=\s*([0-9.]+)\s*kV",
        text,
        flags=re.IGNORECASE,
    )

    if voltage_match:
        source["Voltage_kV"] = float(
            voltage_match.group(1)
        )

    pu_match = re.search(
        r"pu\s*=\s*([0-9.]+)",
        text,
        flags=re.IGNORECASE,
    )

    if pu_match:
        source["pu"] = float(
            pu_match.group(1)
        )

    isc3_match = re.search(
        r"ISC3\s*=\s*([0-9.]+)\s*A",
        text,
        flags=re.IGNORECASE,
    )

    if isc3_match:
        source["ISC3_A"] = float(
            isc3_match.group(1)
        )

    isc1_match = re.search(
        r"ISC1\s*=\s*([0-9.]+)\s*A",
        text,
        flags=re.IGNORECASE,
    )

    if isc1_match:
        source["ISC1_A"] = float(
            isc1_match.group(1)
        )

    return source


# ============================================================
# BUILD BUS SET
# ============================================================
def build_bus_set(
    buscoords_df,
    lines_df,
    transformer
):
    bus_names = set(
        buscoords_df["bus_name"]
        .astype(str)
        .tolist()
    )

    bus_names.update(
        lines_df["bus1_name"]
        .astype(str)
        .tolist()
    )

    bus_names.update(
        lines_df["bus2_name"]
        .astype(str)
        .tolist()
    )

    bus_names.add(
        str(transformer["bus1"])
    )

    bus_names.add(
        str(transformer["bus2"])
    )

    return sorted(
        bus_names,
        key=lambda value: (
            not str(value).isdigit(),
            str(value)
        )
    )


def calculate_short_circuit_power_mva(
    voltage_kv,
    current_a
):
    return (
        np.sqrt(3.0)
        * float(voltage_kv)
        * float(current_a)
        / 1000.0
    )


# ============================================================
# RECONSTRUCT TOPOLOGY
# ============================================================
def reconstruct_topology():
    buscoords_df = load_buscoords_csv(
        find_file_or_raise(BUSCOORDS_CSV)
    )

    linecodes_df = load_linecodes_csv(
        find_file_or_raise(LINECODES_CSV)
    )

    lines_df = load_lines_csv(
        find_file_or_raise(LINES_CSV)
    )

    transformer = load_transformer_csv(
        find_file_or_raise(TRANSFORMER_CSV)
    )

    source = load_source_from_text(
        SOURCE_TXT
    )

    all_bus_names = build_bus_set(
        buscoords_df,
        lines_df,
        transformer
    )

    net = pp.create_empty_network(
        sn_mva=1.0
    )

    bus_lookup = {}

    source_bus_name = str(
        transformer["bus1"]
    )

    # Create high-voltage bus
    hv_bus_index = pp.create_bus(
        net,
        vn_kv=transformer["kV_pri"],
        name=source_bus_name,
        type="b",
    )

    bus_lookup[source_bus_name] = (
        hv_bus_index
    )

    # Create low-voltage buses
    for bus_name in all_bus_names:
        if bus_name == source_bus_name:
            continue

        if bus_name not in bus_lookup:
            bus_index = pp.create_bus(
                net,
                vn_kv=transformer["kV_sec"],
                name=bus_name,
                type="b",
            )

            bus_lookup[bus_name] = bus_index

    # Create external grid
    short_circuit_mva = (
        calculate_short_circuit_power_mva(
            voltage_kv=source["Voltage_kV"],
            current_a=source["ISC3_A"],
        )
    )

    pp.create_ext_grid(
        net,
        bus=bus_lookup[source_bus_name],
        vm_pu=source["pu"],
        va_degree=0.0,
        s_sc_max_mva=short_circuit_mva,
        s_sc_min_mva=short_circuit_mva,
        rx_max=0.1,
        rx_min=0.1,
        r0x0_max=1.0,
        x0x_max=1.0,
        name="Grid",
    )

    # Create transformer
    pp.create_transformer_from_parameters(
        net,
        hv_bus=bus_lookup[
            source_bus_name
        ],
        lv_bus=bus_lookup[
            str(transformer["bus2"])
        ],
        sn_mva=transformer["MVA"],
        vn_hv_kv=transformer["kV_pri"],
        vn_lv_kv=transformer["kV_sec"],
        vk_percent=transformer["x_percent"],
        vkr_percent=transformer["r_percent"],
        pfe_kw=0.0,
        i0_percent=0.0,
        shift_degree=0.0,
        name=transformer["name"],
        vector_group="Dyn",
    )

    # Zero-sequence transformer parameters
    net.trafo["vk0_percent"] = (
        net.trafo["vk_percent"]
        .astype(float)
    )

    net.trafo["vkr0_percent"] = (
        net.trafo["vkr_percent"]
        .astype(float)
    )

    net.trafo["mag0_percent"] = 100.0
    net.trafo["mag0_rx"] = 0.0
    net.trafo["si0_hv_partial"] = 0.9

    # Build line-code lookup
    linecode_lookup = {}

    for _, row in linecodes_df.iterrows():
        code_name = str(
            row["code_name"]
        ).strip()

        units = str(
            row["Units"]
        ).strip()

        linecode_lookup[code_name] = {
            "r1_ohm_per_km":
                ohm_per_unit_to_ohm_per_km(
                    row["R1"],
                    units
                ),

            "x1_ohm_per_km":
                ohm_per_unit_to_ohm_per_km(
                    row["X1"],
                    units
                ),

            "r0_ohm_per_km":
                ohm_per_unit_to_ohm_per_km(
                    row["R0"],
                    units
                ),

            "x0_ohm_per_km":
                ohm_per_unit_to_ohm_per_km(
                    row["X0"],
                    units
                ),
        }

    # Create lines
    for _, row in lines_df.iterrows():
        code_name = str(
            row["linecode_name"]
        ).strip()

        if code_name not in linecode_lookup:
            raise ValueError(
                f"Line code '{code_name}' "
                "was not found in LineCodes.csv."
            )

        parameters = linecode_lookup[
            code_name
        ]

        length_km = line_length_to_km(
            row["Length"],
            row["Units"]
        )

        from_bus_name = str(
            row["bus1_name"]
        ).strip()

        to_bus_name = str(
            row["bus2_name"]
        ).strip()

        pp.create_line_from_parameters(
            net,
            from_bus=bus_lookup[
                from_bus_name
            ],
            to_bus=bus_lookup[
                to_bus_name
            ],
            length_km=length_km,
            r_ohm_per_km=parameters[
                "r1_ohm_per_km"
            ],
            x_ohm_per_km=parameters[
                "x1_ohm_per_km"
            ],
            c_nf_per_km=0.0,
            max_i_ka=1.0,
            r0_ohm_per_km=parameters[
                "r0_ohm_per_km"
            ],
            x0_ohm_per_km=parameters[
                "x0_ohm_per_km"
            ],
            c0_nf_per_km=0.0,
            name=str(row["line_name"]),
        )

    return {
        "net": net,
        "bus_lookup": bus_lookup,
        "buscoords": buscoords_df,
        "lines": lines_df,
        "linecodes": linecodes_df,
        "transformer": transformer,
        "source": source,
    }


# ============================================================
# DETECT REAL COORDINATES
# ============================================================
def get_bus_positions(
    net,
    buscoords_df
):
    x_candidates = [
        "x",
        "X",
        "x_coord",
        "Xcoord",
        "NodeStartX",
        "longitude",
        "lon",
    ]

    y_candidates = [
        "y",
        "Y",
        "y_coord",
        "Ycoord",
        "NodeStartY",
        "latitude",
        "lat",
    ]

    x_column = next(
        (
            column
            for column in x_candidates
            if column in buscoords_df.columns
        ),
        None
    )

    y_column = next(
        (
            column
            for column in y_candidates
            if column in buscoords_df.columns
        ),
        None
    )

    print(
        "\nBuscoords columns:",
        buscoords_df.columns.tolist()
    )

    print(
        "Detected X column:",
        x_column
    )

    print(
        "Detected Y column:",
        y_column
    )

    positions = {}

    if (
        x_column is not None
        and y_column is not None
    ):
        for _, row in buscoords_df.iterrows():
            bus_name = str(
                row["bus_name"]
            ).strip()

            x_value = pd.to_numeric(
                row[x_column],
                errors="coerce"
            )

            y_value = pd.to_numeric(
                row[y_column],
                errors="coerce"
            )

            if (
                pd.notna(x_value)
                and pd.notna(y_value)
            ):
                positions[bus_name] = (
                    float(x_value),
                    float(y_value)
                )

    required_bus_names = set(
        net.bus["name"]
        .astype(str)
        .str.strip()
    )

    available_bus_names = set(
        positions.keys()
    )

    all_buses_have_coordinates = (
        required_bus_names
        .issubset(available_bus_names)
    )

    if (
        len(positions) > 0
        and all_buses_have_coordinates
    ):
        print(
            "Using coordinates from Buscoords.csv."
        )

        return positions

    print(
        "No complete usable X/Y coordinates found. "
        "Using a NetworkX-generated layout."
    )

    return None


# ============================================================
# FIND THE BUSES WITH CONNECTED LOADS
# ============================================================
def find_load_definitions_file():
    """Find load-to-bus mapping; prefer the CSV used by this feeder."""
    if LOADS_FILE is not None:
        if not os.path.isfile(LOADS_FILE):
            raise FileNotFoundError(f"LOADS_FILE does not exist: {LOADS_FILE}")
        return LOADS_FILE

    # Only look inside this feeder dataset, not unrelated scenario folders.
    search_root = os.path.dirname(DATA_ROOT)
    candidates = []
    for root, _, files in os.walk(search_root):
        for filename in files:
            if filename.lower() in {"loads.csv", "loads.dss"}:
                candidates.append(os.path.join(root, filename))

    # Prefer the CSV in DATA_ROOT itself.
    preferred = os.path.join(DATA_ROOT, "Loads.csv")
    if os.path.isfile(preferred):
        return preferred
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError(
            "Multiple load-definition files found. Set LOADS_FILE to one of:\n"
            + "\n".join(candidates)
        )
    raise FileNotFoundError(
        "No Loads.csv or Loads.dss was found under " + search_root +
        ". Set LOADS_FILE to a file containing the load-to-bus mapping. "
        "Do not infer load buses from every network bus."
    )


def get_load_bus_names(path):
    """Return actual load connection buses from CSV or OpenDSS definitions."""
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path, sep=None, engine="python")
        df.columns = [str(c).strip() for c in df.columns]
        bus_column = next(
            (c for c in df.columns if c.lower() in
             {"bus1", "bus", "bus_name", "busname", "load_bus", "loadbus"}),
            None
        )
        if bus_column is None:
            raise ValueError(
                f"{path} has no bus-connection column. "
                f"Available columns: {df.columns.tolist()}"
            )
        values = df[bus_column].dropna().astype(str).str.strip()
        bus_names = {
            v.strip('\"\'').split('.')[0].lower()
            for v in values if v
        }
    else:
        with open(path, "r", encoding="utf-8-sig") as f:
            source = f.read()
        source = re.sub(r"(?m)^\s*~", " ", source)
        bus_names = set()
        for line in source.splitlines():
            line = line.split("!")[0].strip()
            if not re.match(r"^new\s+load\.", line, flags=re.IGNORECASE):
                continue
            match = re.search(r"\bbus1\s*=\s*[\"']?([^\s\"']+)", line,
                              flags=re.IGNORECASE)
            if match:
                bus_names.add(match.group(1).split(".")[0].strip().lower())
    if not bus_names:
        raise ValueError(f"No load connection buses found in {path}")
    return bus_names


# ============================================================
# PLOT TOPOLOGY
# ============================================================
def plot_topology(net, buscoords_df):
    """
    Plot the reconstructed feeder using coordinates from Buscoords.csv
    with clearer, publication-style formatting.
    """

    buscoords_df = buscoords_df.copy()

    # Clean column names
    buscoords_df.columns = [
        str(column).strip()
        for column in buscoords_df.columns
    ]

    required_columns = ["bus_name", "x", "y"]

    missing_columns = [
        column
        for column in required_columns
        if column not in buscoords_df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Buscoords.csv is missing columns: "
            f"{missing_columns}. "
            f"Available columns: {buscoords_df.columns.tolist()}"
        )

    # Clean data types
    buscoords_df["bus_name"] = (
        buscoords_df["bus_name"]
        .astype(str)
        .str.strip()
    )

    buscoords_df["x"] = pd.to_numeric(
        buscoords_df["x"],
        errors="coerce",
    )

    buscoords_df["y"] = pd.to_numeric(
        buscoords_df["y"],
        errors="coerce",
    )

    valid_coordinates = buscoords_df.dropna(
        subset=["x", "y"]
    )

    coordinate_lookup = {
        str(row["bus_name"]).strip(): (
            float(row["x"]),
            float(row["y"]),
        )
        for _, row in valid_coordinates.iterrows()
    }

    # ========================================================
    # BUILD GRAPH
    # ========================================================
    graph = nx.Graph()

    for bus_index, bus_row in net.bus.iterrows():
        graph.add_node(
            int(bus_index),
            name=str(bus_row["name"]).strip(),
        )

    line_edges = []

    for _, line_row in net.line.iterrows():
        from_bus = int(line_row["from_bus"])
        to_bus = int(line_row["to_bus"])

        graph.add_edge(
            from_bus,
            to_bus,
            element="line",
        )

        line_edges.append(
            (from_bus, to_bus)
        )

    transformer_edges = []

    for _, trafo_row in net.trafo.iterrows():
        hv_bus = int(trafo_row["hv_bus"])
        lv_bus = int(trafo_row["lv_bus"])

        graph.add_edge(
            hv_bus,
            lv_bus,
            element="transformer",
        )

        transformer_edges.append(
            (hv_bus, lv_bus)
        )

    # ========================================================
    # ASSIGN POSITIONS
    # ========================================================
    positions = {}
    buses_without_coordinates = []

    for bus_index, bus_row in net.bus.iterrows():
        bus_index = int(bus_index)
        bus_name = str(bus_row["name"]).strip()

        if bus_name in coordinate_lookup:
            positions[bus_index] = coordinate_lookup[bus_name]
        else:
            buses_without_coordinates.append(bus_index)

    print(
        f"Coordinates found for "
        f"{len(positions)} of {len(net.bus)} buses."
    )

    if not positions:
        raise ValueError(
            "No valid coordinates were found in Buscoords.csv."
        )

    # Determine feeder coordinate scale
    x_values = [
        coordinate[0]
        for coordinate in positions.values()
    ]

    y_values = [
        coordinate[1]
        for coordinate in positions.values()
    ]

    x_min = min(x_values)
    x_max = max(x_values)
    y_min = min(y_values)
    y_max = max(y_values)

    coordinate_scale = max(
        x_max - x_min,
        y_max - y_min,
        1.0,
    )

    # Place missing source/HV bus above transformer LV bus
    source_offset = coordinate_scale * 0.06

    for bus_index in buses_without_coordinates:
        position_found = False

        for _, trafo_row in net.trafo.iterrows():
            hv_bus = int(trafo_row["hv_bus"])
            lv_bus = int(trafo_row["lv_bus"])

            if (
                bus_index == hv_bus
                and lv_bus in positions
            ):
                lv_x, lv_y = positions[lv_bus]

                positions[bus_index] = (
                    lv_x,
                    lv_y + source_offset,
                )

                position_found = True
                break

            if (
                bus_index == lv_bus
                and hv_bus in positions
            ):
                hv_x, hv_y = positions[hv_bus]

                positions[bus_index] = (
                    hv_x,
                    hv_y - source_offset,
                )

                position_found = True
                break

        if not position_found:
            positions[bus_index] = (
                x_min,
                y_max + source_offset,
            )

    # ========================================================
    # IDENTIFY BUS TYPES
    # ========================================================
    external_grid_buses = set(
        net.ext_grid["bus"]
        .astype(int)
        .tolist()
    )

    transformer_hv_buses = set(
        net.trafo["hv_bus"]
        .astype(int)
        .tolist()
    )

    transformer_lv_buses = set(
        net.trafo["lv_bus"]
        .astype(int)
        .tolist()
    )

    special_buses = (
        external_grid_buses
        | transformer_hv_buses
        | transformer_lv_buses
    )

    # Show markers only at actual load-connected buses.
    loads_file = find_load_definitions_file()
    load_bus_names = get_load_bus_names(loads_file)
    normal_lv_buses = [
        int(bus_index)
        for bus_index, bus_row in net.bus.iterrows()
        if str(bus_row["name"]).strip().lower() in load_bus_names
        and int(bus_index) not in special_buses
    ]
    print(f"Load definitions: {loads_file}")
    print(f"Load-connected bus names in file: {len(load_bus_names)}")
    print(f"Load buses matched and plotted: {len(normal_lv_buses)}")
    if not normal_lv_buses:
        raise ValueError(
            "No load bus names matched net.bus names. "
            "Check the load-file bus column and the network bus naming convention."
        )

    # Reduce only the VISUALIZATION: iteratively remove unloaded terminal
    # branches, keeping the transformer LV bus and all load-connected buses.
    # The original pandapower network (net) is never modified.
    feeder_graph = nx.Graph()
    feeder_graph.add_edges_from(line_edges)
    protected_buses = set(normal_lv_buses) | transformer_lv_buses
    original_line_count = feeder_graph.number_of_edges()

    while True:
        removable_leaves = [
            node for node, degree in feeder_graph.degree()
            if degree == 1 and node not in protected_buses
        ]
        if not removable_leaves:
            break
        feeder_graph.remove_nodes_from(removable_leaves)

    reduced_line_edges = [
        (u, v) for u, v in line_edges
        if feeder_graph.has_edge(u, v)
    ]
    missing_load_buses = set(normal_lv_buses) - set(feeder_graph.nodes)
    if missing_load_buses:
        raise ValueError(
            f"Reduction disconnected {len(missing_load_buses)} load buses."
        )
    print(f"Feeder lines before visual reduction: {len(line_edges)}")
    print(f"Feeder lines after visual reduction: {len(reduced_line_edges)}")
    print(f"Unloaded terminal lines hidden: {len(line_edges) - len(reduced_line_edges)}")

    # ========================================================
    # JOURNAL FIGURE STYLE — MATCHES THE OPENDSS FIGURE
    # ========================================================
    BUS_MARKER_SIZE = 70
    TRANSFORMER_MARKER_SIZE = 480
    SOURCE_MARKER_SIZE = 650
    FEEDER_LINE_WIDTH = 1.9
    CROP_PADDING_FRACTION = 0.055

    COLOR_BUS = "#0072B2"          # Blue load-connected buses
    COLOR_TRANSFORMER = "#C62828"  # Red transformer bus
    COLOR_SOURCE = "#000000"       # Orange external grid
    COLOR_LINE = "#D55E00"         # Orange feeder lines

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    figure, axis = plt.subplots(figsize=(12, 10), facecolor="white")
    axis.set_facecolor("white")

    nx.draw_networkx_edges(
        graph, positions, edgelist=reduced_line_edges, ax=axis,
        width=FEEDER_LINE_WIDTH, edge_color=COLOR_LINE, alpha=0.9,
    )
    if transformer_edges:
        nx.draw_networkx_edges(
            graph, positions, edgelist=transformer_edges, ax=axis,
            width=2.5, edge_color="#222222",
        )

    if normal_lv_buses:
        nx.draw_networkx_nodes(
            graph, positions, nodelist=normal_lv_buses, ax=axis,
            node_size=BUS_MARKER_SIZE, node_color=COLOR_BUS,
            edgecolors="white", linewidths=0.45,
        )
    if transformer_lv_buses:
        nx.draw_networkx_nodes(
            graph, positions, nodelist=sorted(transformer_lv_buses), ax=axis,
            node_size=TRANSFORMER_MARKER_SIZE, node_color=COLOR_TRANSFORMER,
            node_shape="s", edgecolors="#7A1717", linewidths=0.8,
        )
    if external_grid_buses:
        nx.draw_networkx_nodes(
            graph, positions, nodelist=sorted(external_grid_buses), ax=axis,
            node_size=SOURCE_MARKER_SIZE, node_color=COLOR_SOURCE,
            node_shape="^", edgecolors="#773500", linewidths=0.8,
        )


    legend_items = [
        Line2D([0], [0], marker="o", linestyle="None",
               markerfacecolor=COLOR_BUS, markeredgecolor="white",
               markersize=10, label="Load buses"),
        Line2D([0], [0], marker="s", linestyle="None",
               markerfacecolor=COLOR_TRANSFORMER, markeredgecolor="#7A1717",
               markersize=14, label="LV transformer bus"),
        Line2D([0], [0], marker="^", linestyle="None",
               markerfacecolor=COLOR_SOURCE, markeredgecolor="#773500",
               markersize=16, label="External grid"),
        Line2D([0], [0], color=COLOR_LINE, linewidth=2,
               label="Feeder line"),
    ]

    xy = np.asarray([positions[n] for n in graph.nodes], dtype=float)
    x_min, y_min = xy.min(axis=0)
    x_max, y_max = xy.max(axis=0)
    dx = max(x_max - x_min, 1e-9)
    dy = max(y_max - y_min, 1e-9)
    axis.set_xlim(x_min - CROP_PADDING_FRACTION * dx,
                  x_max + CROP_PADDING_FRACTION * dx)
    axis.set_ylim(y_min - CROP_PADDING_FRACTION * dy,
                  y_max + CROP_PADDING_FRACTION * dy)
    axis.legend(handles=legend_items, loc="lower right", frameon=True,
                framealpha=0.97, edgecolor="#cccccc", fontsize=12)
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")
    figure.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.985)

    output_dir = os.path.join(DATA_ROOT, "paper_figures")
    os.makedirs(output_dir, exist_ok=True)
    for extension in ("pdf", "png"):
        output_path = os.path.join(output_dir, f"ieee_european_lv_topology_reduced.{extension}")
        figure.savefig(
            output_path, bbox_inches="tight", pad_inches=0.04,
            dpi=500 if extension == "png" else None, facecolor="white",
        )
        print(f"Saved figure: {output_path}")

    plt.show()
    return figure, axis
# ============================================================
# RUN
# ============================================================
topology = reconstruct_topology()

net = topology["net"]
bus_lookup = topology["bus_lookup"]

print("\nTopology reconstructed successfully.")
print(f"Number of buses: {len(net.bus)}")
print(f"Number of lines: {len(net.line)}")
print(f"Number of transformers: {len(net.trafo)}")
print(f"Number of external grids: {len(net.ext_grid)}")

print("\nFirst buses:")
print(
    net.bus[
        ["name", "vn_kv"]
    ].head()
)

print("\nFirst lines:")
print(
    net.line[
        [
            "name",
            "from_bus",
            "to_bus",
            "length_km"
        ]
    ].head()
)

plot_topology(
    net=net,
    buscoords_df=topology["buscoords"]
)