#!/bin/bash
# Check the consuming target's transitive dependencies, not the entire lockfile.
# SwiftPM still resolves the pinned Xet packages in both configurations.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SANDBOX="$(mktemp -d "${TMPDIR:-/tmp}/afmkit-xet.XXXXXX")"
trap 'find "$SANDBOX" -depth -delete' EXIT
mkdir -p "$SANDBOX/Sources/Consumer"
cp "$ROOT/Package.resolved" "$SANDBOX/Package.resolved"
cat > "$SANDBOX/Sources/Consumer/main.swift" <<'SWIFT'
import AFMKitMLX
import AFMKitMusicMLX
import AFMKitDwarfStar
SWIFT

for mode in default disabled; do
    traits=""
    if [[ "$mode" == disabled ]]; then
        traits=", traits: []"
    fi
    cat > "$SANDBOX/Package.swift" <<SWIFT
// swift-tools-version: 6.1
import PackageDescription
let package = Package(
    name: "TransportConsumer",
    platforms: [.macOS("26.0")],
    dependencies: [.package(name: "AFMKit", path: "$ROOT"$traits)],
    targets: [
        .executableTarget(
            name: "Consumer",
            dependencies: [
                .product(name: "AFMKitMLX", package: "AFMKit"),
                .product(name: "AFMKitMusicMLX", package: "AFMKit"),
                .product(name: "AFMKitDwarfStar", package: "AFMKit")
            ]
        )
    ]
)
SWIFT
    build=(/usr/bin/xcrun --toolchain XcodeDefault swift build --package-path "$SANDBOX"
        --build-system native --disable-automatic-resolution --product Consumer)
    "${build[@]}" --print-manifest-job-graph >/dev/null
    bin_path="$("${build[@]}" --show-bin-path)"
    /usr/bin/python3 - "$bin_path/description.json" "$mode" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as source:
    plan = json.load(source)
mode = sys.argv[2]
enabled = mode == "default"
targets = set(plan["targetDependencyMap"]["Consumer"])
required = {"AFMKitMLX", "AFMKitMusicMLX", "AFMKitDwarfStar", "HuggingFace"}
if required - targets:
    raise SystemExit(f"{mode} missing consumer targets: {sorted(required - targets)}")
if enabled and "Xet" not in targets:
    raise SystemExit("Default consumer lost Xet")
unexpected = {name for name in targets if "BoringSSL" in name or name in {"Xet", "AsyncHTTPClient", "NIOSSL"}}
if not enabled and unexpected:
    raise SystemExit(f"Disabled consumer pulls in {sorted(unexpected)}")

flags = {cmd["moduleName"]: cmd["otherArguments"] for cmd in plan["swiftCommands"].values()}
for module, flag in (("AFMKitMLX", "-DXet"), ("AFMKitDwarfStar", "-DXet"),
                     ("HuggingFace", "-DHUGGINGFACE_ENABLE_XET")):
    if (flag in flags[module]) != enabled:
        raise SystemExit(f"{mode} has incorrect {module} flag {flag}")
print(f"Xet {mode} consumer graph and compiler conditions passed.")
PY
done
