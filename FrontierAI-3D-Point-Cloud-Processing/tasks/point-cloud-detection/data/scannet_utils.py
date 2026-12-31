"""Data readers required by the upstream ScanNet exporter."""
import csv
import numpy as np
from plyfile import PlyData


def read_label_mapping(filename, label_from="raw_category", label_to="nyu40id"):
    with open(filename, encoding="utf-8-sig", newline="") as data:
        table = csv.DictReader(data, delimiter="\t")
        out = {row[label_from]: int(row[label_to]) for row in table}
    if not out:
        raise ValueError("empty ScanNet label mapping")
    return out


def read_mesh_vertices_rgb(filename):
    vertices = PlyData.read(str(filename))["vertex"]
    points = np.column_stack([vertices[field] for field in
                              ("x", "y", "z", "red", "green", "blue")])
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("invalid ScanNet vertices")
    return points.astype(np.float32)
