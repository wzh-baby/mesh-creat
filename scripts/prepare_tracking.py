"""Build a semantic tracking spec from HDF5, optionally binding reviewed prompts.
Bindings JSON maps target_key to an existing single-object prompts JSON path.
Without bindings this writes a target checklist, which must be initialized before tracking.
"""

import argparse
import json
from pathlib import Path
from tracking_spec import semantic_targets, write_json, load_spec


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--bindings", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-key", help="Exact metadata field:index")
    args = parser.parse_args()
    targets = semantic_targets(args.source, args.target_key)
    bindings = json.loads(args.bindings.read_text()) if args.bindings else {}
    extra = set(bindings) - {target["target_key"] for target in targets}
    if extra:
        raise ValueError(f"Bindings contain targets absent from HDF5: {extra}")
    for target in targets:
        target["streams"] = {}
        if target["target_key"] in bindings:
            path = Path(bindings[target["target_key"]])
            if not path.is_absolute():
                path = args.bindings.resolve().parent / path
            _, objects, _ = load_spec(path)
            if len(objects) != 1:
                raise ValueError("Each binding must refer to one reviewed target")
            target["streams"] = objects[0]["streams"]
    document = {
        "schema_version": 2,
        "source": str(args.source.resolve()),
        "objects": targets,
    }
    if args.target_key is not None:
        document["target_key"] = args.target_key
    write_json(args.output, document)
    if bindings:
        load_spec(args.output)
    print(json.dumps(document, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
