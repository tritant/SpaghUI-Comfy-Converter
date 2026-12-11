"""Command line: python convert.py SOURCE(.zip|folder) [-o OUTPUT] [--id NAME] [--zip] [--force]"""
import argparse
import json
import sys

from converter import ConversionError, convert


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert a ComfyUI custom-node pack into a SpaghUI pack.")
    parser.add_argument("source", help="ComfyUI pack (.zip or folder)")
    parser.add_argument("-o", "--output", default=".", help="Output folder (default: current folder)")
    parser.add_argument("--id", help="Pack identifier (default: derived from the pack name)")
    parser.add_argument("--zip", action="store_true", help="Also write a .zip of the converted pack")
    parser.add_argument("--force", action="store_true", help="Replace an existing converted pack")
    args = parser.parse_args(argv)
    try:
        result = convert(args.source, args.output, pack_id=args.id, make_zip=args.zip, force=args.force)
    except (ConversionError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Converted pack: {result['output']}")
    if result["archive"]:
        print(f"Archive: {result['archive']}")
    print(f"Node classes found: {len(result['node_classes_found'])}")
    print("Execution: original-source runtime; API names checked against the bridge.")
    missing = result["host_apis_missing"]
    print(f"ComfyUI APIs used: {result['host_apis_used']}, not bridged yet: {len(missing)}")
    for api, places in list(missing.items())[:40]:
        print(f"  - {api}  ({places[0]})")
    for api, places in result.get("optional_host_modules_unavailable", {}).items():
        print(f"  ? {api}  ({places[0]}) imported inside try/except: the pack may still depend on it")
    for api, info in result.get("host_apis_deferred", {}).items():
        print(f"  ~ {api}  deferred: {info['reason']}")
    if result.get("pending"):
        print("The pack is loaded: the update is staged and applied at the next SpaghUI restart.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
