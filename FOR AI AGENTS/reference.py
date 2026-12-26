"""Read AFMKit's checked-in manifest, API baselines and source. No build or network."""
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MATRIX = HERE / "matrix.json"
BASE = ROOT / "docs/api-baselines"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def graph(module):
    return json.loads((BASE / (module + ".symbols.json")).read_text(encoding="utf-8"))["symbols"]


def source(module):
    candidates = [ROOT / "Sources" / module, *ROOT.glob("Packages/*/Sources/" + module)]
    found = [path for path in candidates if path.is_dir()]
    require(len(found) == 1, f"Locate unique source for {module}")
    return found[0]


def extract_initializers(module, name):
    # Capture the source spelling, including nil and required arguments. These
    # selected initializers are simple lists, not arbitrary Swift grammar.
    candidates = []
    for file in source(module).rglob("*.swift"):
        body = file.read_text(encoding="utf-8")
        match = re.search(r"public struct " + name + r"\b.*?\n}", body, re.S)
        if match:
            candidates.append((file, match.group()))
    require(len(candidates) == 1, f"Check Swift declaration for {name}")
    file, decl = candidates[0]
    args = re.search(r"public init\(\s*(.*?)\)\s*\{", decl, re.S)
    require(args, f"Check initializer for {name}")
    settings = {}
    for item in re.split(r",\s*(?=\w+\s*:)", args[1].strip()):
        key, sep, value = item.partition(":")
        require(sep and key.isidentifier(), f"Review parameter {item}")
        settings[key] = value.strip()
    return {"file": file.relative_to(ROOT).as_posix(), "firstInitializer": settings}


def derive(doc):
    manifest = (ROOT / "Package.swift").read_text(encoding="utf-8")
    names = set(re.findall(r'\.library\(name: "(\w+)"', manifest))
    conditional = set(re.findall(r'\.library\(name: "(\w+)"', manifest.split("#if compiler(>=6.4)")[-1]))
    tests = set(re.findall(r'\.testTarget\(\s*name: "(\w+)"', manifest))
    require(names == set(doc["products"]), "Product mismatch with manifest")
    require(names == {p.name.split(".")[0] for p in BASE.glob("*.symbols.json")}, "API baseline mismatch")
    require(tests == {name+"Tests" for name in names if name != "AFMKitMLXImage"}, "Review test target mapping")
    modules = {}
    for name in sorted(names):
        symbols = graph(name)
        public = {s["pathComponents"][0] for s in symbols}
        missing = set(doc["products"][name]["start"]) - public
        require(not missing, f"Review {name} entry points {missing}")
        modules[name] = dict(source=source(name).relative_to(ROOT).as_posix(),
                             symbols=len(symbols), compilerGate="6.4" if name in conditional else None,
                             testTarget=name+"Tests" if name+"Tests" in tests else None)
    mlx = source("AFMKitMLX")
    arch = (mlx / "AFMMLXModelArchitecture.swift").read_text(encoding="utf-8")
    def members(key):
        body = arch.split(key + ": Set<String> = [", 1)[1].split("]", 1)[0]
        result = set(re.findall(r'"([^"]+)"', re.sub(r"//[^\n]*", "", body)))
        require(result, "Empty architecture list " + key)
        return result
    text, vision, blocked = [members(k+"ModelTypes") for k in ("language", "vision", "metalCrash")]
    categories = {key: "blocked" if key in blocked else "dual" if key in text & vision
                  else "visionFactory" if key in vision else "textFactory"
                  for key in sorted(text | vision | blocked)}
    switch = arch.split("func canonicalModelType(", 1)[1].split("default:", 1)[0]
    aliases = {alias: target
               for options, target in re.findall(r'case ([^:]+):\s*return "(\w+)"', switch)
               for alias in re.findall(r'"([^"]+)"', options)}
    require(aliases and set(aliases.values()) <= set(categories), "Review architecture aliases")
    core = (source("AFMKitCore") / "AFMCoreTypes.swift").read_text(encoding="utf-8")
    flags = re.findall(r'public static let (\w+) = Self\(rawValue: 1 <<', core)
    for route, rules in doc["capabilityMatrix"].items():
        declared = set(rules["base"]) | set(rules.get("conditional", {})) | set(rules.get("deepseek_v41Remove", []))
        require(declared <= set(flags), f"Unknown capability for {route}")
    catalog = (mlx / "AFMMLXModelCatalog.swift").read_text(encoding="utf-8")
    curated = {}
    for key in ("textModels", "visionModels"):
        part = catalog.split("let " + key + ":", 1)[1].split("public static", 1)[0]
        curated[key] = re.findall(r'repoID: "([^"]+)"', part)
        require(curated[key], f"Empty catalog {key}")
    runtime = (mlx / "AFMMLXRuntime.swift").read_text(encoding="utf-8")
    keys = {k: t for t, k in re.findall(r'configuration\.(bool|string|integer)\("(\w+)"\)', runtime)}
    audio = (source("AFMKitMLXAudio") / "AFMMLXAudioTypes.swift").read_text(encoding="utf-8")
    families = re.findall(r'case \w+ = "([^"]+)"', audio.split("public struct", 1)[0])
    settings = {key: extract_initializers(module, key) for key, module in doc["settingsSources"].items()}
    return dict(modules=modules, capabilityFlags=flags, mlxAliases=aliases,
                mlxArchitectures=categories, mlxCatalog=curated, mlxProviderKeys=keys,
                audioFamilies=families, settings=settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "refresh", "api"])
    parser.add_argument("module", nargs="?")
    parser.add_argument("match", nargs="?", default="")
    args = parser.parse_args()
    doc = json.loads(MATRIX.read_text(encoding="utf-8"))
    if args.action == "api":
        if args.module and args.module not in doc["products"]:
            parser.error("Unknown product")
        count = 0
        for module in [args.module] if args.module else sorted(doc["products"]):
            for sym in sorted(graph(module), key=lambda s: s["pathComponents"]):
                path = ".".join(sym["pathComponents"])
                if args.match.casefold() in path.casefold():
                    declaration = "".join(f["spelling"] for f in sym.get("declarationFragments", []))
                    print(json.dumps(dict(module=module, path=path, declaration=declaration), ensure_ascii=False))
                    count += 1
        require(count, "No matching public declarations")
        return
    result = derive(doc)
    if args.action == "refresh":
        doc["derived"] = result
        MATRIX.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        require(result == doc["derived"], "Matrix drift. Review source and use refresh, then inspect the diff.")
    print(f'{len(result["modules"])} products, {sum(v["symbols"] for v in result["modules"].values())} symbols, '
          f'{len(result["mlxArchitectures"])} architecture entries, {len(result["settings"])} initializers')


if __name__ == "__main__":
    try:
        main()
    except (ValueError, IndexError, KeyError, OSError) as error:
        sys.exit(f"Reference check failed: {error}")
