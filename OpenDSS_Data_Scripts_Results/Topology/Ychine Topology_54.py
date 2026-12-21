import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from matplotlib.lines import Line2D


# ============================================================
# USER SETTINGS
# ============================================================

# Use the exact master model compiled by the PV-scenario script.
# Do not parse generated/patched copies as independent networks.
DSS_MASTER = r"C:\DSS_WORK\DGrid\DGrid_OpenDSS.dss"
DSS_NETWORK_DIR = os.path.dirname(DSS_MASTER)

# Where figures and diagnostic CSV files will be saved
OUTPUT_DIR = os.path.join(
    DSS_NETWORK_DIR,
    "topology_diagnostics"
)

TOPOLOGY_PNG = os.path.join(
    OUTPUT_DIR,
    "opendss_dgrid_physical_load_buses_clean.png"
)

SHOW_BUS_LABELS = False

# If True, label only customer and transformer buses
SHOW_IMPORTANT_LABELS = False

# If no real coordinates exist, choose:
# "spring", "kamada_kawai", or "graphviz"
AUTOMATIC_LAYOUT = "radial"

# Reproducible automatic layout
LAYOUT_SEED = 42

# Search all subfolders
SEARCH_RECURSIVELY = True


# ============================================================
# GENERAL HELPERS
# ============================================================

def normalize_path(path):
    return os.path.normcase(os.path.abspath(path))


def remove_dss_comment(line):
    """
    Remove OpenDSS comments beginning with !.

    This simple parser assumes ! is not part of a quoted path.
    """
    if "!" in line:
        line = line.split("!", 1)[0]

    return line.strip()


def clean_bus_name(bus_value):
    """
    Convert an OpenDSS terminal-specific bus name to a physical bus.

    Examples
    --------
    bus123.1       -> bus123
    bus123.2.0     -> bus123
    "BUS123.1.2"   -> bus123
    """
    if bus_value is None:
        return None

    value = str(bus_value).strip()
    value = value.strip('"').strip("'")
    value = value.strip("[]()")

    if not value:
        return None

    return value.split(".")[0].strip().lower()


def parse_bus_terminal(bus_value):
    """
    Parse an OpenDSS bus specification into:
        physical bus name
        terminal/node numbers

    Example
    -------
    bus123.1.0 -> ("bus123", [1, 0])
    """
    if bus_value is None:
        return None, []

    value = str(bus_value).strip()
    value = value.strip('"').strip("'")
    value = value.strip("[]()")

    parts = value.split(".")
    bus = parts[0].strip().lower()

    terminals = []

    for item in parts[1:]:
        item = item.strip()

        try:
            terminals.append(int(item))
        except ValueError:
            pass

    return bus, terminals


def terminals_to_phase_text(terminals):
    """
    Convert OpenDSS node numbers into readable phase labels.
    """
    mapping = {
        0: "N",
        1: "A",
        2: "B",
        3: "C",
    }

    if not terminals:
        return "unspecified"

    labels = [
        mapping.get(node, str(node))
        for node in terminals
    ]

    return ".".join(labels)


def extract_property(command, property_name):
    """
    Extract a DSS property from a command.

    Supports examples such as:
        bus1=bus1.1
        buses=[sourcebus, lvbus]
        file="Feeders\\Lines.dss"
    """
    pattern = (
        rf"\b{re.escape(property_name)}\s*=\s*"
        rf"(\[[^\]]*\]|\"[^\"]*\"|'[^']*'|[^\s]+)"
    )

    match = re.search(
        pattern,
        command,
        flags=re.IGNORECASE
    )

    if match is None:
        return None

    return match.group(1).strip()


def extract_object_name(command, object_class):
    """
    Extract the object name from:
        New Line.L1
        Edit Load.LOAD1
    """
    pattern = (
        rf"\b(?:new|edit)\s+"
        rf"{re.escape(object_class)}\.([^\s]+)"
    )

    match = re.search(
        pattern,
        command,
        flags=re.IGNORECASE
    )

    if match is None:
        return None

    return match.group(1).strip().strip('"').strip("'")


def split_dss_list(value):
    """
    Split an OpenDSS list such as:
        [bus1.1.2.3, bus2.1.2.3]
    """
    if value is None:
        return []

    text = str(value).strip()
    text = text.strip("[]()")

    items = re.split(r"[\s,]+", text)

    return [
        item.strip().strip('"').strip("'")
        for item in items
        if item.strip()
    ]


def resolve_relative_path(base_file, referenced_path):
    """
    Resolve Redirect/Compile path relative to the file containing it.
    """
    referenced_path = referenced_path.strip()
    referenced_path = referenced_path.strip('"').strip("'")
    referenced_path = referenced_path.strip("[]")

    if os.path.isabs(referenced_path):
        return os.path.normpath(referenced_path)

    return os.path.normpath(
        os.path.join(
            os.path.dirname(base_file),
            referenced_path
        )
    )


# ============================================================
# DSS FILE DISCOVERY
# ============================================================

def list_all_files(folder):
    """
    Return all files under folder.
    """
    result = []

    if SEARCH_RECURSIVELY:
        for root, _, filenames in os.walk(folder):
            for filename in filenames:
                result.append(
                    os.path.join(root, filename)
                )
    else:
        for filename in os.listdir(folder):
            path = os.path.join(folder, filename)

            if os.path.isfile(path):
                result.append(path)

    return result


def find_master_files(folder):
    """
    Find likely OpenDSS entry files.
    """
    all_files = list_all_files(folder)

    master_candidates = []

    preferred_names = {
        "master.dss",
        "main.dss",
        "source.dss",
        "circuit.dss",
    }

    for path in all_files:
        filename = os.path.basename(path).lower()

        if filename in preferred_names:
            master_candidates.append(path)

    return sorted(master_candidates)


def read_dss_commands(path):
    """
    Read OpenDSS commands, joining continuation lines beginning with ~.
    """
    commands = []
    current = ""

    with open(
        path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:

        for raw_line in file:
            line = remove_dss_comment(raw_line.strip())

            if not line:
                continue

            if line.startswith("~"):
                if current:
                    current += " " + line[1:].strip()
                else:
                    current = line[1:].strip()
            else:
                if current:
                    commands.append(current)

                current = line

    if current:
        commands.append(current)

    return commands


def extract_redirect_path(command):
    """
    Extract the file path from Redirect or Compile commands.

    Examples
    --------
    Redirect Lines.dss
    Compile "Network\\Master.dss"
    Redirect file=Loads.dss
    """
    match = re.match(
        r"^\s*(redirect|compile)\s+(.+?)\s*$",
        command,
        flags=re.IGNORECASE
    )

    if match is None:
        return None

    remaining = match.group(2).strip()

    if remaining.lower().startswith("file="):
        remaining = remaining.split("=", 1)[1].strip()

    remaining = remaining.strip('"').strip("'")

    return remaining


def follow_dss_redirects(entry_files):
    """
    Recursively follow Redirect and Compile commands.
    """
    files_used = []
    missing_references = []
    visited = set()
    pending = list(entry_files)

    while pending:
        current_path = pending.pop(0)
        normalized = normalize_path(current_path)

        if normalized in visited:
            continue

        visited.add(normalized)

        if not os.path.isfile(current_path):
            missing_references.append({
                "referenced_file": current_path,
                "status": "missing entry file",
            })
            continue

        files_used.append(current_path)

        try:
            commands = read_dss_commands(current_path)
        except Exception as exc:
            missing_references.append({
                "referenced_file": current_path,
                "status": f"could not read: {exc}",
            })
            continue

        for command in commands:
            redirect_value = extract_redirect_path(command)

            if redirect_value is None:
                continue

            child_path = resolve_relative_path(
                current_path,
                redirect_value
            )

            if os.path.isfile(child_path):
                pending.append(child_path)
            else:
                missing_references.append({
                    "parent_file": current_path,
                    "redirect_command": command,
                    "referenced_file": child_path,
                    "status": "missing redirected file",
                })

    return files_used, missing_references


def discover_dss_files(folder):
    """Parse the original DGrid master and its actual Redirect/Compile dependencies.

    Excludes _patched_for_python_profiles and unrelated .dss copies, which
    otherwise may duplicate objects or give contradictory source definitions.
    """
    if not os.path.isfile(DSS_MASTER):
        raise FileNotFoundError(f"Original OpenDSS master not found: {DSS_MASTER}")

    referenced_files, missing_references = follow_dss_redirects([DSS_MASTER])
    all_dss_files = sorted(path for path in list_all_files(folder)
                           if path.lower().endswith(".dss"))
    referenced_normalized = {normalize_path(path) for path in referenced_files}
    unreferenced_files = [path for path in all_dss_files
                          if normalize_path(path) not in referenced_normalized]

    print("\nUsing original OpenDSS master:", DSS_MASTER)
    print("Network definition files in master redirect chain:", len(referenced_files))
    if missing_references:
        print("WARNING: Missing Redirect/Compile references:")
        for record in missing_references:
            print("  ", record)
    print("Excluded unrelated or generated DSS files:", len(unreferenced_files))

    return {
        "master_files": [DSS_MASTER],
        "all_dss_files": all_dss_files,
        "referenced_files": referenced_files,
        "unreferenced_files": unreferenced_files,
        "missing_references": missing_references,
        "files_to_parse": referenced_files,
    }


# ============================================================
# COORDINATE FILE DISCOVERY
# ============================================================

def coordinate_filename_score(filename):
    """
    Give likely coordinate files a priority score.
    """
    name = filename.lower()

    score = 0

    if "buscoord" in name:
        score += 100

    if "coordinate" in name:
        score += 50

    if name.endswith(".csv"):
        score += 20

    if name.endswith(".dss"):
        score += 10

    return score


def find_coordinate_candidates(folder):
    """
    Find possible bus-coordinate files recursively.
    """
    candidates = []

    for path in list_all_files(folder):
        filename = os.path.basename(path)
        lower = filename.lower()

        if (
            "buscoord" in lower
            or "bus_coord" in lower
            or "coordinates" in lower
            or "coordinate" in lower
        ):
            candidates.append(path)

    return sorted(
        candidates,
        key=lambda path: coordinate_filename_score(
            os.path.basename(path)
        ),
        reverse=True
    )


def load_coordinates_from_table(path):
    """
    Try reading a coordinate table with or without headers.
    """
    coordinates = {}

    # Try standard CSV with header
    try:
        df = pd.read_csv(path)
        df.columns = [
            str(column).strip().lower()
            for column in df.columns
        ]

        bus_options = [
            "bus",
            "busname",
            "bus_name",
            "name",
            "node",
        ]

        x_options = [
            "x",
            "xcoord",
            "x_coord",
            "longitude",
            "lon",
        ]

        y_options = [
            "y",
            "ycoord",
            "y_coord",
            "latitude",
            "lat",
        ]

        bus_col = next(
            (
                column
                for column in bus_options
                if column in df.columns
            ),
            None
        )

        x_col = next(
            (
                column
                for column in x_options
                if column in df.columns
            ),
            None
        )

        y_col = next(
            (
                column
                for column in y_options
                if column in df.columns
            ),
            None
        )

        if bus_col and x_col and y_col:
            for _, row in df.iterrows():
                bus = clean_bus_name(row[bus_col])
                x = pd.to_numeric(
                    row[x_col],
                    errors="coerce"
                )
                y = pd.to_numeric(
                    row[y_col],
                    errors="coerce"
                )

                if bus and pd.notna(x) and pd.notna(y):
                    coordinates[bus] = (
                        float(x),
                        float(y)
                    )

            if coordinates:
                return coordinates

    except Exception:
        pass

    # Try generic rows without relying on headers
    try:
        with open(
            path,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as file:

            for raw_line in file:
                line = remove_dss_comment(raw_line.strip())

                if not line:
                    continue

                parts = re.split(
                    r"[\s,;\t]+",
                    line
                )

                if len(parts) < 3:
                    continue

                bus = clean_bus_name(parts[0])

                try:
                    x = float(parts[1])
                    y = float(parts[2])
                except ValueError:
                    continue

                if bus:
                    coordinates[bus] = (x, y)

    except Exception:
        pass

    return coordinates


def load_best_bus_coordinates(folder):
    """
    Search all candidate coordinate files and use the one yielding
    the largest number of valid bus coordinates.
    """
    candidates = find_coordinate_candidates(folder)

    if not candidates:
        return {}, None, []

    results = []

    for path in candidates:
        coordinates = load_coordinates_from_table(path)

        results.append({
            "path": path,
            "count": len(coordinates),
            "coordinates": coordinates,
        })

    results.sort(
        key=lambda item: item["count"],
        reverse=True
    )

    best = results[0]

    return (
        best["coordinates"],
        best["path"],
        results
    )


# ============================================================
# OPEN DSS OBJECT EXTRACTION
# ============================================================

def extract_line_objects(dss_files):
    """
    Extract all Line objects.
    """
    rows = []

    for path in dss_files:
        commands = read_dss_commands(path)

        for command in commands:
            if not re.search(
                r"\bnew\s+line\.",
                command,
                flags=re.IGNORECASE
            ):
                continue

            line_name = extract_object_name(
                command,
                "line"
            )

            bus1_raw = extract_property(
                command,
                "bus1"
            )

            bus2_raw = extract_property(
                command,
                "bus2"
            )

            bus1, terminal1 = parse_bus_terminal(bus1_raw)
            bus2, terminal2 = parse_bus_terminal(bus2_raw)

            enabled_raw = extract_property(
                command,
                "enabled"
            )

            enabled = True

            if enabled_raw is not None:
                enabled = (
                    enabled_raw.strip().lower()
                    not in {"no", "false", "0"}
                )

            rows.append({
                "object_name": line_name,
                "source_file": path,
                "bus1_raw": bus1_raw,
                "bus2_raw": bus2_raw,
                "bus1": bus1,
                "bus2": bus2,
                "bus1_terminals": ".".join(
                    map(str, terminal1)
                ),
                "bus2_terminals": ".".join(
                    map(str, terminal2)
                ),
                "enabled": enabled,
                "command": command,
            })

    return pd.DataFrame(rows)


def extract_transformer_objects(dss_files):
    """
    Extract Transformer objects and their terminal buses.
    """
    rows = []

    for path in dss_files:
        commands = read_dss_commands(path)

        for command in commands:
            if not re.search(
                r"\bnew\s+transformer\.",
                command,
                flags=re.IGNORECASE
            ):
                continue

            transformer_name = extract_object_name(
                command,
                "transformer"
            )

            raw_bus_values = []

            buses_raw = extract_property(
                command,
                "buses"
            )

            if buses_raw is not None:
                raw_bus_values = split_dss_list(
                    buses_raw
                )

            # Some files define transformer windings using bus=
            if len(raw_bus_values) < 2:
                bus1_raw = extract_property(
                    command,
                    "bus1"
                )
                bus2_raw = extract_property(
                    command,
                    "bus2"
                )

                if bus1_raw and bus2_raw:
                    raw_bus_values = [
                        bus1_raw,
                        bus2_raw,
                    ]

            physical_buses = []
            terminal_lists = []

            for bus_value in raw_bus_values:
                bus, terminals = parse_bus_terminal(
                    bus_value
                )

                physical_buses.append(bus)
                terminal_lists.append(terminals)

            rows.append({
                "object_name": transformer_name,
                "source_file": path,
                "buses_raw": " | ".join(raw_bus_values),
                "physical_buses": " | ".join(
                    [
                        bus if bus else ""
                        for bus in physical_buses
                    ]
                ),
                "terminal_phases": " | ".join(
                    terminals_to_phase_text(terminals)
                    for terminals in terminal_lists
                ),
                "n_windings_found": len(physical_buses),
                "bus1": (
                    physical_buses[0]
                    if len(physical_buses) >= 1
                    else None
                ),
                "bus2": (
                    physical_buses[1]
                    if len(physical_buses) >= 2
                    else None
                ),
                "command": command,
            })

    return pd.DataFrame(rows)


def extract_load_objects(dss_files):
    """
    Extract every OpenDSS Load object.

    Multiple load objects can occupy the same physical bus.
    """
    rows = []

    for path in dss_files:
        commands = read_dss_commands(path)

        for command in commands:
            if not re.search(
                r"\bnew\s+load\.",
                command,
                flags=re.IGNORECASE
            ):
                continue

            load_name = extract_object_name(
                command,
                "load"
            )

            bus_raw = extract_property(
                command,
                "bus1"
            )

            if bus_raw is None:
                bus_raw = extract_property(
                    command,
                    "bus"
                )

            bus, terminals = parse_bus_terminal(
                bus_raw
            )

            phases_raw = extract_property(
                command,
                "phases"
            )

            kw_raw = extract_property(
                command,
                "kw"
            )

            kvar_raw = extract_property(
                command,
                "kvar"
            )

            pf_raw = extract_property(
                command,
                "pf"
            )

            enabled_raw = extract_property(
                command,
                "enabled"
            )

            enabled = True

            if enabled_raw is not None:
                enabled = (
                    enabled_raw.strip().lower()
                    not in {"no", "false", "0"}
                )

            rows.append({
                "object_name": load_name,
                "source_file": path,
                "bus_raw": bus_raw,
                "physical_bus": bus,
                "terminal_numbers": ".".join(
                    map(str, terminals)
                ),
                "terminal_phases": terminals_to_phase_text(
                    terminals
                ),
                "phases_property": phases_raw,
                "kw_property": kw_raw,
                "kvar_property": kvar_raw,
                "pf_property": pf_raw,
                "enabled": enabled,
                "command": command,
            })

    return pd.DataFrame(rows)


def extract_source_buses(dss_files):
    """Resolve OpenDSS source buses, including Edit Vsource.Source commands.

    A New Circuit creates a default Vsource.Source at sourcebus, but an
    explicit Edit Vsource.Source bus1=... moves that source. Do not keep
    the obsolete default bus as an additional external grid.
    """
    rows = []
    source_objects = {}

    for path in dss_files:
        for command in read_dss_commands(path):
            match = re.search(
                r"\b(new|edit)\s+(circuit|vsource)\.([^\s]+)",
                command, flags=re.IGNORECASE,
            )
            if not match:
                continue
            action, object_type, object_name = (x.lower() for x in match.groups())
            bus_raw = extract_property(command, "bus1")
            if bus_raw is None:
                bus_raw = extract_property(command, "bus")
            bus = clean_bus_name(bus_raw) if bus_raw is not None else None

            if object_type == "circuit":
                # New Circuit creates the built-in Vsource.Source.
                if action == "new":
                    source_objects["source"] = bus if bus is not None else "sourcebus"
                elif bus is not None:
                    source_objects["source"] = bus
                resolved_name = "source"
            else:
                resolved_name = object_name
                if bus is not None:
                    source_objects[resolved_name] = bus
                elif action == "new":
                    source_objects.setdefault(resolved_name, "sourcebus")

            rows.append({
                "object_type": object_type.capitalize(),
                "action": action,
                "object_name": resolved_name,
                "source_file": path,
                "bus_raw": bus_raw,
                "physical_bus": bus,
                "command": command,
            })

    source_buses = set(source_objects.values())
    print("Resolved OpenDSS source objects:", source_objects)
    return source_buses, pd.DataFrame(rows)


# ============================================================
# GRAPH CONSTRUCTION
# ============================================================

def build_topology_graph(
    lines_df,
    transformers_df
):
    """
    Create a NetworkX graph from valid line and transformer objects.
    """
    graph = nx.Graph()

    line_edges = []
    transformer_edges = []

    if not lines_df.empty:
        for row in lines_df.itertuples():
            if not row.enabled:
                continue

            if not row.bus1 or not row.bus2:
                continue

            if row.bus1 == row.bus2:
                continue

            graph.add_edge(
                row.bus1,
                row.bus2,
                element_type="line",
                element_name=row.object_name,
            )

            line_edges.append(
                (row.bus1, row.bus2)
            )

    if not transformers_df.empty:
        for row in transformers_df.itertuples():
            if not row.bus1 or not row.bus2:
                continue

            if row.bus1 == row.bus2:
                continue

            graph.add_edge(
                row.bus1,
                row.bus2,
                element_type="transformer",
                element_name=row.object_name,
            )

            transformer_edges.append(
                (row.bus1, row.bus2)
            )

    return graph, line_edges, transformer_edges


def canonical_edge(bus1, bus2):
    return tuple(sorted((bus1, bus2)))


def find_duplicate_edges(lines_df):
    """
    Find physical bus pairs represented by multiple line objects.
    """
    counter = Counter()

    if lines_df.empty:
        return pd.DataFrame()

    for row in lines_df.itertuples():
        if not row.enabled:
            continue

        if not row.bus1 or not row.bus2:
            continue

        counter[
            canonical_edge(row.bus1, row.bus2)
        ] += 1

    rows = []

    for edge, count in counter.items():
        if count > 1:
            rows.append({
                "bus1": edge[0],
                "bus2": edge[1],
                "number_of_line_objects": count,
            })

    return pd.DataFrame(rows)


# ============================================================
# LAYOUT
# ============================================================

def create_positions(graph, coordinates, source_buses=None):
    """Create a radial, connectivity-preserving schematic feeder layout.

    The source is at the center of each connected component. Downstream buses
    occupy concentric levels, and each branch receives its own angular sector.
    Coordinates are synthetic and do not represent geographical distances.
    """
    if graph.number_of_nodes() == 0:
        return {}, [], "radial schematic layout"

    source_buses = set(source_buses or [])
    positions = {}
    radial_spacing = 2.5  # Increase to separate successive feeder levels
    branch_gap = 0.12      # Angular gap between main branches, in radians
    component_gap = 5.0
    x_offset = 0.0

    components = sorted(
        nx.connected_components(graph),
        key=lambda c: (-len(c), min(map(str, c)))
    )

    for component in components:
        subgraph = graph.subgraph(component)
        roots = sorted(component & source_buses, key=str)
        root = roots[0] if roots else sorted(
            component, key=lambda n: (-graph.degree[n], str(n))
        )[0]

        tree = nx.bfs_tree(
            subgraph, root,
            sort_neighbors=lambda nodes: sorted(nodes, key=str)
        )
        children = {node: list(tree.successors(node)) for node in tree.nodes}
        depth = nx.single_source_shortest_path_length(tree, root)
        weights = {}

        def subtree_weight(node):
            if not children[node]:
                weights[node] = 1
            else:
                weights[node] = sum(subtree_weight(child) for child in children[node])
            return weights[node]

        subtree_weight(root)
        angles = {root: 0.0}

        def assign_angles(node, start, end):
            descendants = children[node]
            if not descendants:
                return
            total = sum(weights[child] for child in descendants)
            usable = end - start
            # Avoid tiny wedges for deeply nested branches.
            gap = min(branch_gap, usable / (5 * max(1, len(descendants))))
            usable_for_children = max(usable - gap * (len(descendants) - 1), 0.0)
            cursor = start
            for child in descendants:
                width = usable_for_children * weights[child] / total
                left, right = cursor, cursor + width
                angles[child] = (left + right) / 2.0
                assign_angles(child, left, right)
                cursor = right + gap

        assign_angles(root, -np.pi, np.pi)
        component_positions = {}
        for node in tree.nodes:
            radius = radial_spacing * depth[node]
            angle = angles[node]
            component_positions[node] = np.array([
                radius * np.cos(angle), radius * np.sin(angle)
            ], dtype=float)

        xs = [xy[0] for xy in component_positions.values()]
        min_x, max_x = min(xs), max(xs)
        for node, xy in component_positions.items():
            positions[node] = (float(xy[0] - min_x + x_offset), float(xy[1]))
        x_offset += (max_x - min_x) + component_gap

    return positions, list(graph.nodes), "radial schematic (generated coordinates)"


# ============================================================
# DIAGNOSTIC REPORTS
# ============================================================

def save_dataframe(df, filename):
    path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    df.to_csv(path, index=False)

    print("Saved:", path)

    return path


def produce_diagnostic_reports(
    discovery,
    lines_df,
    transformers_df,
    loads_df,
    sources_df,
    graph,
    coordinates,
    coordinate_file,
    coordinate_results,
):
    """
    Print and save complete diagnostics.
    """
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    print("\n" + "=" * 80)
    print("OPEN DSS FILE DISCOVERY")
    print("=" * 80)

    print(
        "Total DSS files found recursively:",
        len(discovery["all_dss_files"])
    )

    print(
        "DSS files reached through Redirect/Compile:",
        len(discovery["referenced_files"])
    )

    print(
        "DSS files parsed:",
        len(discovery["files_to_parse"])
    )

    print("\nDSS files parsed:")

    for path in discovery["files_to_parse"]:
        print("  ", path)

    if discovery["unreferenced_files"]:
        print(
            "\nDSS files found but not reached through "
            "Redirect/Compile:"
        )

        for path in discovery["unreferenced_files"]:
            print("  ", path)

    if discovery["missing_references"]:
        print("\nMissing Redirect/Compile references:")

        for item in discovery["missing_references"]:
            print("  ", item)

    print("\n" + "=" * 80)
    print("COORDINATE FILE CHECK")
    print("=" * 80)

    if coordinate_file:
        print("Coordinate file selected:")
        print("  ", coordinate_file)
        print("Valid coordinates loaded:", len(coordinates))
    else:
        print("No usable coordinate file was found.")

    if coordinate_results:
        print("\nCoordinate candidates:")

        for result in coordinate_results:
            print(
                f"  {result['count']:5d} coordinates | "
                f"{result['path']}"
            )

    print("\n" + "=" * 80)
    print("OPEN DSS OBJECT COUNTS")
    print("=" * 80)

    enabled_lines = (
        lines_df[lines_df["enabled"]]
        if not lines_df.empty
        else lines_df
    )

    enabled_loads = (
        loads_df[loads_df["enabled"]]
        if not loads_df.empty
        else loads_df
    )

    unique_load_buses = (
        set(
            enabled_loads[
                "physical_bus"
            ].dropna()
        )
        if not enabled_loads.empty
        else set()
    )

    print("Line objects found:", len(lines_df))
    print("Enabled line objects:", len(enabled_lines))
    print(
        "Transformer objects found:",
        len(transformers_df)
    )
    print("Load objects found:", len(loads_df))
    print("Enabled load objects:", len(enabled_loads))
    print(
        "Unique physical customer buses:",
        len(unique_load_buses)
    )
    print("Source objects found:", len(sources_df))

    print("\n" + "=" * 80)
    print("LOAD-TO-BUS CHECK")
    print("=" * 80)

    if enabled_loads.empty:
        print("No enabled load objects were detected.")
    else:
        loads_per_bus = (
            enabled_loads
            .groupby("physical_bus")
            .size()
            .sort_values(ascending=False)
        )

        print(
            "Average load objects per physical customer bus:",
            len(enabled_loads) / max(
                len(unique_load_buses),
                1
            )
        )

        print("\nLoad objects per physical bus:")
        print(loads_per_bus.to_string())

        print("\nLoad terminal/phase counts:")
        print(
            enabled_loads[
                "terminal_phases"
            ].value_counts(
                dropna=False
            ).to_string()
        )

    print("\n" + "=" * 80)
    print("GRAPH CHECK")
    print("=" * 80)

    print("Graph buses:", graph.number_of_nodes())
    print("Graph connections:", graph.number_of_edges())

    connected_components = list(
        nx.connected_components(graph)
    )

    component_sizes = sorted(
        [
            len(component)
            for component in connected_components
        ],
        reverse=True
    )

    print(
        "Number of connected components:",
        len(connected_components)
    )

    print(
        "Connected-component sizes:",
        component_sizes
    )

    if graph.number_of_nodes() > 0:
        cycle_basis = nx.cycle_basis(graph)

        print("Number of detected cycles:", len(cycle_basis))

        if len(connected_components) == 1:
            expected_radial_edges = (
                graph.number_of_nodes() - 1
            )

            print(
                "Expected connections for one radial tree:",
                expected_radial_edges
            )

            print(
                "Actual connections:",
                graph.number_of_edges()
            )

            if (
                graph.number_of_edges()
                == expected_radial_edges
            ):
                print(
                    "Result: graph is consistent with "
                    "a connected radial topology."
                )
            elif (
                graph.number_of_edges()
                > expected_radial_edges
            ):
                print(
                    "Result: graph contains loops or "
                    "parallel connections."
                )
            else:
                print(
                    "Result: graph may be disconnected or "
                    "missing connections."
                )

    degree_zero = [
        bus
        for bus, degree in graph.degree()
        if degree == 0
    ]

    degree_one = [
        bus
        for bus, degree in graph.degree()
        if degree == 1
    ]

    print("Isolated buses:", len(degree_zero))
    print("Terminal/end buses:", len(degree_one))

    duplicate_edges_df = find_duplicate_edges(
        lines_df
    )

    print(
        "Physical bus pairs with multiple line objects:",
        len(duplicate_edges_df)
    )

    missing_coordinate_buses = sorted(
        set(graph.nodes) - set(coordinates)
    )

    extra_coordinate_buses = sorted(
        set(coordinates) - set(graph.nodes)
    )

    print("\nBuses with no coordinate:", len(
        missing_coordinate_buses
    ))

    print(
        "Coordinate entries not used by graph:",
        len(extra_coordinate_buses)
    )

    # --------------------------------------------------------
    # Save diagnostic data
    # --------------------------------------------------------

    save_dataframe(
        lines_df,
        "detected_line_objects.csv"
    )

    save_dataframe(
        transformers_df,
        "detected_transformer_objects.csv"
    )

    save_dataframe(
        loads_df,
        "detected_load_objects.csv"
    )

    save_dataframe(
        sources_df,
        "detected_source_objects.csv"
    )

    save_dataframe(
        duplicate_edges_df,
        "duplicate_physical_line_edges.csv"
    )

    component_rows = []

    for component_index, component in enumerate(
        sorted(
            connected_components,
            key=len,
            reverse=True
        ),
        start=1
    ):
        for bus in sorted(component):
            component_rows.append({
                "component": component_index,
                "component_size": len(component),
                "bus": bus,
                "degree": graph.degree(bus),
            })

    save_dataframe(
        pd.DataFrame(component_rows),
        "graph_connected_components.csv"
    )

    coordinate_rows = []

    for bus in sorted(graph.nodes):
        coordinate_rows.append({
            "bus": bus,
            "has_coordinate": bus in coordinates,
            "x": (
                coordinates[bus][0]
                if bus in coordinates
                else np.nan
            ),
            "y": (
                coordinates[bus][1]
                if bus in coordinates
                else np.nan
            ),
        })

    save_dataframe(
        pd.DataFrame(coordinate_rows),
        "bus_coordinate_coverage.csv"
    )

    files_rows = []

    referenced_set = {
        normalize_path(path)
        for path in discovery["referenced_files"]
    }

    for path in discovery["all_dss_files"]:
        files_rows.append({
            "path": path,
            "reached_by_redirect": (
                normalize_path(path)
                in referenced_set
            ),
            "parsed": (
                path in discovery["files_to_parse"]
            ),
        })

    save_dataframe(
        pd.DataFrame(files_rows),
        "dss_file_discovery.csv"
    )


# ============================================================
# TOPOLOGY PLOT
# ============================================================

def plot_topology(
    graph,
    line_edges,
    transformer_edges,
    loads_df,
    source_buses,
    coordinates,
    output_path,
):
    """Draw a clean feeder schematic matching the supplied reference figure."""
    if graph.number_of_nodes() == 0:
        raise ValueError("No valid lines or transformers were parsed.")

    # Only mark buses found in Circuit/Vsource definitions (or the OpenDSS
    # default sourcebus). Never relabel a transformer terminal as a source.
    source_nodes = set(source_buses) & set(graph.nodes)
    detached_source_nodes = set(source_buses) - set(graph.nodes)
    if not source_buses:
        print("WARNING: No Circuit/Vsource source bus could be identified.")
    if detached_source_nodes:
        print("WARNING: Source bus(es) missing from the reconstructed graph:",
              sorted(detached_source_nodes))
        print("They will be shown as UNCONNECTED schematic markers, not as verified links.")

    # OpenDSS transformer bus1 is normally the upstream/source side;
    # bus2 is normally the LV side. The diagram uses bus2 as the LV
    # transformer bus, while the source is shown as a separate triangle.
    # If transformer_edges are simple (bus1, bus2) pairs, use the second bus.
    lv_transformer_nodes = {b2 for b1, b2 in transformer_edges if b2 in graph}
    lv_transformer_nodes -= source_nodes
    if not lv_transformer_nodes:
        lv_transformer_nodes = {
            node for pair in transformer_edges for node in pair if node not in source_nodes
        }

    # Identify the actual load-connected buses from the parsed DSS definitions.
    if loads_df.empty or not {"enabled", "physical_bus"}.issubset(loads_df.columns):
        raise ValueError("No usable load definitions found; refusing to prune the topology.")
    load_buses = set(loads_df.loc[loads_df["enabled"], "physical_bus"].dropna())
    matched_load_buses = load_buses & set(graph.nodes)
    unmatched_load_buses = load_buses - set(graph.nodes)
    if unmatched_load_buses:
        print("WARNING: Load buses absent from graph:", sorted(unmatched_load_buses))
    if not matched_load_buses:
        raise ValueError("No load buses matched the reconstructed network.")

    # Remove ONLY unloaded terminal branches from the *display graph*.
    # Protect loads, transformer terminals and source buses. The full graph
    # used for diagnostics and analysis remains unchanged.
    protected = matched_load_buses | lv_transformer_nodes | source_nodes
    display_graph = graph.copy()
    from collections import deque
    leaves = deque(n for n in display_graph if display_graph.degree(n) <= 1 and n not in protected)
    while leaves:
        node = leaves.popleft()
        if node not in display_graph or node in protected or display_graph.degree(node) > 1:
            continue
        neighbors = list(display_graph.neighbors(node))
        display_graph.remove_node(node)
        for neighbor in neighbors:
            if neighbor in display_graph and neighbor not in protected and display_graph.degree(neighbor) <= 1:
                leaves.append(neighbor)

    display_line_edges = [(u, v) for u, v in line_edges
                          if display_graph.has_edge(u, v)]
    display_transformer_edges = [(u, v) for u, v in transformer_edges
                                 if display_graph.has_edge(u, v)]
    lv_buses = sorted(matched_load_buses - source_nodes - lv_transformer_nodes)
    print(f"Load buses identified: {len(load_buses)}")
    print(f"Load buses marked in blue: {len(lv_buses)}")
    print(f"Individual enabled load objects: {len(loads_df.loc[loads_df['enabled']])}")
    print(f"Feeder lines retained for display: {len(display_line_edges)} / {len(line_edges)}")
    print(f"Unloaded terminal branches hidden: {len(line_edges) - len(display_line_edges)}")

    # Generate positions from the reduced display graph, not the full graph.
    positions, missing_positions, layout_method = create_positions(
        display_graph, coordinates, source_nodes & set(display_graph.nodes)
    )
    if detached_source_nodes:
        upstream_candidates = sorted({a for a, b in display_transformer_edges if a in positions})
        anchor = upstream_candidates[0] if upstream_candidates else sorted(positions)[0]
        x0, y0 = positions[anchor]
        for index, bus in enumerate(sorted(detached_source_nodes)):
            positions[bus] = (x0 - 2.5 * (index + 1), y0)
    plotted_source_nodes = (source_nodes & set(display_graph.nodes)) | detached_source_nodes
    print("\nTopology layout method:", layout_method)
    print("Buses using generated schematic positions:", len(missing_positions))

    # Journal-ready figure styling: colorblind-friendly Okabe-Ito palette.
    BUS_MARKER_SIZE = 105
    TRANSFORMER_MARKER_SIZE = 480
    SOURCE_MARKER_SIZE = 650
    FEEDER_LINE_WIDTH = 1.9
    CROP_PADDING_FRACTION = 0.055

    COLOR_BUS = "#0072B2"         # blue
    COLOR_TRANSFORMER = "#C62828" # red
    COLOR_SOURCE = "#000000"      # black
    COLOR_LINE = "#D55E00"        # orange

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "ps.fonttype": 42, "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(12, 10), facecolor="white")
    ax.set_facecolor("white")

    nx.draw_networkx_edges(
        display_graph, positions, edgelist=display_line_edges, ax=ax,
        width=FEEDER_LINE_WIDTH, edge_color=COLOR_LINE, alpha=0.9,
    )
    if display_transformer_edges:
        nx.draw_networkx_edges(
            display_graph, positions, edgelist=display_transformer_edges, ax=ax,
            width=2.5, edge_color="#222222",
        )

    if lv_buses:
        nx.draw_networkx_nodes(
            display_graph, positions, nodelist=lv_buses, ax=ax,
            node_size=BUS_MARKER_SIZE, node_color=COLOR_BUS,
            edgecolors="white", linewidths=0.45,
        )
    if lv_transformer_nodes:
        nx.draw_networkx_nodes(
            display_graph, positions, nodelist=sorted(lv_transformer_nodes & set(display_graph.nodes)), ax=ax,
            node_size=TRANSFORMER_MARKER_SIZE, node_color=COLOR_TRANSFORMER,
            node_shape="s", edgecolors="#184F43", linewidths=0.8,
        )
    if plotted_source_nodes:
        # Matplotlib scatter also accepts identified source buses not in graph.
        ax.scatter(
            [positions[n][0] for n in sorted(plotted_source_nodes)],
            [positions[n][1] for n in sorted(plotted_source_nodes)],
            s=SOURCE_MARKER_SIZE, c=COLOR_SOURCE, marker="^",
            edgecolors="#773500", linewidths=0.8, zorder=5,
        )
   

    if SHOW_BUS_LABELS:
        nx.draw_networkx_labels(display_graph, positions, ax=ax, font_size=7)
    elif SHOW_IMPORTANT_LABELS:
        important = set(lv_transformer_nodes)
        nx.draw_networkx_labels(
            graph, positions, labels={n: n for n in important},
            ax=ax, font_size=9,
        )

    legend_items = [
        Line2D([0], [0], marker="o", linestyle="None",
               markerfacecolor=COLOR_BUS, markeredgecolor="white",
               markersize=10, label="Load buses"),
        Line2D([0], [0], marker="s", linestyle="None",
               markerfacecolor=COLOR_TRANSFORMER, markeredgecolor="#184F43",
               markersize=14, label="LV transformer bus"),
        Line2D([0], [0], marker="^", linestyle="None",
               markerfacecolor=COLOR_SOURCE, markeredgecolor="#773500",
               markersize=16, label="External grid"),
        Line2D([0], [0], color=COLOR_LINE, linewidth=2,
               label="Feeder line"),
    ]
    # Explicit axis limits crop unused whitespace without changing geometry.
    xy = np.asarray([positions[n] for n in positions], dtype=float)
    x_min, y_min = xy.min(axis=0)
    x_max, y_max = xy.max(axis=0)
    dx = max(x_max - x_min, 1e-9)
    dy = max(y_max - y_min, 1e-9)
    ax.set_xlim(x_min - CROP_PADDING_FRACTION * dx,
                x_max + CROP_PADDING_FRACTION * dx)
    ax.set_ylim(y_min - CROP_PADDING_FRACTION * dy,
                y_max + CROP_PADDING_FRACTION * dy)

    ax.legend(
        handles=legend_items,
        loc="lower right",
        bbox_to_anchor=(1.0, -0.03),
        ncol=1,
        frameon=True,
        fontsize=12
    )
    
    ax.set_axis_off()
# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 80)
    print("OPEN DSS TOPOLOGY DIAGNOSTIC")
    print("=" * 80)

    print("Network folder:")
    print("  ", DSS_NETWORK_DIR)

    if not os.path.isdir(DSS_NETWORK_DIR):
        raise FileNotFoundError(
            "The selected network folder does not exist:\n"
            f"{DSS_NETWORK_DIR}"
        )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. Discover all DSS files
    # --------------------------------------------------------

    discovery = discover_dss_files(
        DSS_NETWORK_DIR
    )

    if not discovery["files_to_parse"]:
        raise FileNotFoundError(
            "No .dss files were found in the selected folder "
            "or its subfolders."
        )

    dss_files = discovery["files_to_parse"]

    # --------------------------------------------------------
    # 2. Parse network objects
    # --------------------------------------------------------

    print("\nParsing line objects...")
    lines_df = extract_line_objects(
        dss_files
    )

    print("Parsing transformer objects...")
    transformers_df = extract_transformer_objects(
        dss_files
    )

    print("Parsing load objects...")
    loads_df = extract_load_objects(
        dss_files
    )

    print("Parsing source objects...")
    source_buses, sources_df = extract_source_buses(
        dss_files
    )

    # --------------------------------------------------------
    # 3. Build graph
    # --------------------------------------------------------

    graph, line_edges, transformer_edges = (
        build_topology_graph(
            lines_df,
            transformers_df
        )
    )

    # --------------------------------------------------------
    # 3a. Verify external-grid identification against DSS definitions
    # --------------------------------------------------------
    print("\n" + "=" * 80)
    print("EXTERNAL GRID VERIFICATION")
    print("=" * 80)
    print("Explicit Circuit/Vsource buses:", sorted(source_buses))
    print("Upstream transformer terminals (bus1):",
          sorted({b1 for b1, _ in transformer_edges}))

    verification_rows = []
    upstream_buses = {b1 for b1, _ in transformer_edges}
    for bus in sorted(source_buses | upstream_buses):
        explicitly_defined = bus in source_buses
        in_graph = bus in graph
        upstream = bus in upstream_buses
        verification_rows.append({
            "bus": bus,
            "defined_by_circuit_or_vsource": explicitly_defined,
            "present_in_graph": in_graph,
            "transformer_bus1": upstream,
            "direct_source_transformer_match": explicitly_defined and upstream,
            "drawn_as_external_grid": explicitly_defined,
            "connected_in_reconstructed_graph": explicitly_defined and in_graph,
        })
        print(f"  {bus}: explicit_source={explicitly_defined}, "
              f"in_graph={in_graph}, transformer_bus1={upstream}")
    if not source_buses:
        print("WARNING: No Circuit/Vsource bus was parsed. "
              "Inspect the DSS source definitions.")
    elif not (source_buses & set(graph.nodes)):
        print("WARNING: Explicit source buses are absent from the constructed graph. "
              "Check source-to-transformer connections and DSS definitions.")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_dataframe(pd.DataFrame(verification_rows, columns=[
        "bus", "defined_by_circuit_or_vsource", "present_in_graph",
        "transformer_bus1", "direct_source_transformer_match",
        "drawn_as_external_grid", "connected_in_reconstructed_graph",
    ]), "external_grid_verification.csv")

    # --------------------------------------------------------
    # 3b. Record the exact DSS definitions for source verification.
    # Paths alone cannot establish electrical connectivity.
    # --------------------------------------------------------
    audit_rows = []
    for kind, frame in (("source", sources_df), ("transformer", transformers_df)):
        if frame.empty:
            continue
        for _, record in frame.iterrows():
            audit_rows.append({
                "object_type": kind,
                "object_name": record.get("object_name", record.get("object_type", "")),
                "source_file": record.get("source_file", ""),
                "bus1": record.get("bus1", record.get("physical_bus", "")),
                "bus2": record.get("bus2", ""),
                "command": record.get("command", ""),
            })
    save_dataframe(pd.DataFrame(audit_rows, columns=[
        "object_type", "object_name", "source_file", "bus1", "bus2", "command"
    ]), "source_transformer_dss_definitions.csv")
    print("Source/transformer DSS definitions exported for checking:")
    print("  ", os.path.join(OUTPUT_DIR, "source_transformer_dss_definitions.csv"))

    # --------------------------------------------------------
    # 4. Find and load coordinates
    # --------------------------------------------------------

    coordinates, coordinate_file, coordinate_results = (
        load_best_bus_coordinates(
            DSS_NETWORK_DIR
        )
    )

    # --------------------------------------------------------
    # 5. Print and save checks
    # --------------------------------------------------------

    produce_diagnostic_reports(
        discovery=discovery,
        lines_df=lines_df,
        transformers_df=transformers_df,
        loads_df=loads_df,
        sources_df=sources_df,
        graph=graph,
        coordinates=coordinates,
        coordinate_file=coordinate_file,
        coordinate_results=coordinate_results,
    )

    # --------------------------------------------------------
    # 6. Plot topology
    # --------------------------------------------------------

    plot_topology(
        graph=graph,
        line_edges=line_edges,
        transformer_edges=transformer_edges,
        loads_df=loads_df,
        source_buses=source_buses,
        coordinates=coordinates,
        output_path=TOPOLOGY_PNG,
    )

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)

    print("Physical graph buses:", graph.number_of_nodes())
    print("Physical graph connections:", graph.number_of_edges())
    print("Line objects:", len(lines_df))
    print("Transformer objects:", len(transformers_df))
    print("Load objects:", len(loads_df))

    if not loads_df.empty:
        enabled_loads = loads_df[
            loads_df["enabled"]
        ]

        print(
            "Enabled load objects:",
            len(enabled_loads)
        )

        print(
            "Unique physical load buses:",
            enabled_loads[
                "physical_bus"
            ].nunique()
        )

    print("Coordinates loaded:", len(coordinates))
    print("Diagnostic folder:")
    print("  ", OUTPUT_DIR)


if __name__ == "__main__":
    main()