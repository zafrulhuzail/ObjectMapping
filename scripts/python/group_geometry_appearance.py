"""Group exact exported mesh/appearance matches before semantic mapping.

Uses only Python's standard library. Does not call Gemma or CLIP.
"""
import argparse
import copy
import csv
import hashlib
import html
import json
from datetime import datetime
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def export_file(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("File points outside the export folder: " + name)
    if not path.is_file():
        raise ValueError("Missing export file: " + name)
    return path


def object_fingerprint(data, folder, texture_hashes):
    """Strict equality, not approximate shape similarity or asset-name equality."""
    for key in ("vertices", "uv0", "submeshes", "materials"):
        if key not in data or not isinstance(data[key], list):
            raise ValueError("Missing or invalid " + key)
    if not data["vertices"] or not data["submeshes"] or not data["materials"]:
        raise ValueError("Empty geometry or materials cannot establish a match")
    if data.get("mesh_readable") is False:
        raise ValueError("Mesh was not readable")
    if data.get("warnings"):
        raise ValueError("Export warnings require review: " + str(data["warnings"]))
    materials = []
    for material in data["materials"]:
        if not material or not material.get("shader") or "properties" not in material:
            raise ValueError("Incomplete material export")
        # Material names are not appearance evidence. Preserve all other exported settings.
        appearance = copy.deepcopy(material)
        appearance.pop("name", None)
        for prop in appearance["properties"]:
            filename = prop.get("texture_file")
            if filename:
                if filename not in texture_hashes:
                    texture_hashes[filename] = hashlib.sha256(export_file(folder, filename).read_bytes()).hexdigest()
                prop["texture_file"] = texture_hashes[filename]
        appearance["properties"].sort(key=lambda prop: prop["name"])
        materials.append(appearance)
    return fingerprint({"vertices": data["vertices"], "uv0": data["uv0"],
                        "submeshes": data["submeshes"], "materials": materials})


def group_objects(folder, categories=None):
    folder = Path(folder).resolve()
    categories = categories or {}
    buckets = {}
    ungrouped = []
    seen_ids = set()
    texture_hashes = {}
    for row in read_json(folder / "manifest.json")["objects"]:
        data = read_json(export_file(folder, row["file"]))
        object_id = str(data.get("runtime_object_id") or data.get("globalObjectID") or row.get("globalObjectID") or "")
        if not object_id or object_id in seen_ids:
            raise ValueError("Missing or repeated object ID: " + object_id)
        seen_ids.add(object_id)
        member = {"object_id": object_id, "object_name": data.get("object_name", row.get("name", "")),
                  "metadata_file": row["file"], "hierarchy_path": data.get("hierarchy_path")}
        try:
            signature = object_fingerprint(data, folder, texture_hashes)
        except ValueError as error:
            ungrouped.append({**member, "reason": str(error)})
            continue
        buckets.setdefault(signature, []).append(member)
    groups = []
    object_to_group = {}
    for signature, members in sorted(buckets.items()):
        members.sort(key=lambda member: member["object_id"])
        group_id = "appearance-" + signature
        supplied = sorted({str(categories[member["object_id"]]).strip() for member in members
                           if categories.get(member["object_id"]) and str(categories[member["object_id"]]).strip().lower() != "unknown"})
        # Never choose between conflicting semantic labels automatically.
        category = supplied[0] if len(supplied) == 1 else None
        groups.append({"group_id": group_id, "count": len(members), "representative_object_id": members[0]["object_id"],
                       "shared_candidate_category": category,
                       "category_status": "conflict" if len(supplied) > 1 else "supplied_candidate" if supplied else "not_generated",
                       "conflicting_categories": supplied if len(supplied) > 1 else [], "members": members})
        for member in members:
            object_to_group[member["object_id"]] = group_id
    duplicate_groups = [group for group in groups if group["count"] > 1]
    return {"schema_version": 1, "metadata_folder": str(folder),
            "summary": {"total_objects": len(seen_ids), "matching_groups": len(duplicate_groups),
                        "objects_in_matching_groups": sum(group["count"] for group in duplicate_groups),
                        "distinct_groups": len(groups), "singletons": sum(group["count"] == 1 for group in groups),
                        "uncomparable_objects": len(ungrouped)},
            "comparison": "Exact local vertices, topology/submesh slots, UV0, exported material settings and texture bytes. Names and world transforms excluded.",
            "limitations": "Grouping supports one shared candidate category, not verified identity, task role or interactions. Unexported shader keywords, property blocks and runtime effects are not checked. Different ordering of equivalent meshes can produce separate groups.",
            "groups": groups, "object_to_group": object_to_group, "uncomparable_objects": ungrouped}


def save_report(result, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "groups.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output / "objects.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group_id", "group_count", "object_id", "object_name", "shared_candidate_category", "category_status", "metadata_file"])
        for group in result["groups"]:
            for member in group["members"]:
                writer.writerow([group["group_id"], group["count"], member["object_id"], member["object_name"],
                                 group["shared_candidate_category"], group["category_status"], member["metadata_file"]])
    rows = []
    for group in sorted(result["groups"], key=lambda group: -group["count"]):
        members = "<br>".join(html.escape(member["object_name"] + " / " + member["object_id"]) for member in group["members"])
        rows.append(f'<tr><td>{group["count"]}</td><td>{members}</td><td>{html.escape(group["shared_candidate_category"] or group["category_status"])}</td></tr>')
    page = '<!doctype html><meta charset="utf-8"><title>Geometry and appearance groups</title><style>body{font:16px system-ui;margin:32px}td,th{padding:10px;border:1px solid #ccc;text-align:left}table{border-collapse:collapse}</style><h1>Geometry and appearance groups</h1>'
    page += '<p>' + html.escape(str(result["summary"])) + '</p><p>' + html.escape(result["limitations"]) + '</p>'
    page += '<table><tr><th>Count</th><th>Object / Unity ID</th><th>Shared candidate category</th></tr>' + ''.join(rows) + '</table>'
    page += '<h2>Objects requiring review</h2><pre>' + html.escape(json.dumps(result["uncomparable_objects"], indent=2)) + '</pre>'
    (output / "report.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path, help="Folder containing runtime manifest.json")
    parser.add_argument("--output", type=Path, help="New experiment output folder")
    parser.add_argument("--categories", type=Path, help='Optional JSON mapping Unity object IDs to candidate category strings')
    args = parser.parse_args()
    output = args.output or args.metadata.parent / "geometry-appearance-groups" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    result = group_objects(args.metadata, read_json(args.categories) if args.categories else None)
    save_report(result, output)
    print(json.dumps(result["summary"], indent=2))
    print("Report:", (output / "report.html").resolve())


if __name__ == "__main__":
    main()
