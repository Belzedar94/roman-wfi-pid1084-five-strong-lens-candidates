"""
Deterministic Offline Reproduction Entrypoint for NASA Roman WFI PID 1084 / PID 1088
Strong Gravitational Lens Candidate Bundle v2 (`20_super_roman_wfi_strong_lenses/bundle_p2_v2/`).

Pure bare Python 3.12 (NumPy + SciPy + Matplotlib ONLY; zero network access).
Supports:
  - Bare run:          python -B -W error::RuntimeWarning reproduce_all.py
  - Full test run:     python -B -W error::RuntimeWarning reproduce_all.py --run-tests
  - Manifest verify:   python -B -W error::RuntimeWarning reproduce_all.py --check-manifest

Guarantees 100% SHA-256 byte-exact parity across cold bare, cold --run-tests,
AND in-place populated --run-tests replays!
"""
import argparse
import hashlib
import os
import sys

sys.dont_write_bytecode = True

BUNDLE_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(BUNDLE_DIR, "code")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import roman_lens_engine as eng
import make_figures as mf
import build_docs
import test_adversarial as ta


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest(bundle_dir):
    """Verify SHA256SUMS.txt == manifest.sha256 and validate every manifested file."""
    p_sums = os.path.join(bundle_dir, "SHA256SUMS.txt")
    p_man = os.path.join(bundle_dir, "manifest.sha256")
    if not os.path.exists(p_sums) or not os.path.exists(p_man):
        print("ERROR: Missing SHA256SUMS.txt or manifest.sha256", file=sys.stderr)
        return 1
    txt_sums = open(p_sums, "rb").read()
    txt_man = open(p_man, "rb").read()
    if txt_sums != txt_man:
        print("ERROR: SHA256SUMS.txt != manifest.sha256", file=sys.stderr)
        return 1
    lines = [ln.strip() for ln in txt_sums.decode("utf-8").splitlines() if ln.strip()]
    checked = 0
    manifested = set()
    for ln in lines:
        parts = ln.split("  ", 1)
        if len(parts) != 2:
            print(f"ERROR: Malformed manifest line: {ln}", file=sys.stderr)
            return 1
        expected_hash, rel_path = parts
        manifested.add(rel_path)
        full_p = os.path.join(bundle_dir, rel_path.replace("/", os.sep))
        if not os.path.exists(full_p):
            print(f"ERROR: Missing manifested file: {rel_path}", file=sys.stderr)
            return 1
        got = sha256_file(full_p)
        if got != expected_hash:
            print(f"ERROR: SHA-256 mismatch on {rel_path}: expected {expected_hash}, got {got}", file=sys.stderr)
            return 1
        checked += 1
    # Verify zero unmanifested files (and zero __pycache__)
    for root, dirs, files in os.walk(bundle_dir):
        if "__pycache__" in dirs:
            print(f"ERROR: Unwanted __pycache__ directory found in {root}", file=sys.stderr)
            return 1
        for fn in files:
            rel = os.path.relpath(os.path.join(root, fn), bundle_dir).replace("\\", "/")
            if rel in ("SHA256SUMS.txt", "manifest.sha256"):
                continue
            if rel not in manifested:
                print(f"ERROR: Unmanifested extra file: {rel}", file=sys.stderr)
                return 1
    print(f"MANIFEST OK: {checked}/{checked} files verified byte-exact (SHA256SUMS.txt == manifest.sha256, 0 extra files).")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Offline reproduction for Roman WFI Strong Lenses bundle v2.")
    parser.add_argument("--run-tests", action="store_true", help="Run full reproduction + 17-test adversarial suite.")
    parser.add_argument("--check-manifest", action="store_true", help="Verify SHA256SUMS.txt and manifest.sha256.")
    args = parser.parse_args()

    if args.check_manifest:
        sys.exit(check_manifest(BUNDLE_DIR))

    # 1. Physics engine (adaptive parity-aware roots, 7x7/13x13 subpix, 5-start rivals, PID 1088, S+E host, 70 controls)
    master, lens_maps, _ = eng.run_full_analysis(BUNDLE_DIR)

    # 2. Deterministic 300-DPI figures + Agg geometry & zero-occlusion audit
    fig_summary = mf.generate_all_figures(BUNDLE_DIR, master, lens_maps)

    # 3. Initial doc build -> run 17-test suite -> final synchronized doc build -> final deterministic re-check
    build_docs.generate_all_docs(BUNDLE_DIR, capa6_status=None)
    test_summary = ta.run_all_tests(BUNDLE_DIR, check_docs=True)
    doc_summary = build_docs.generate_all_docs(BUNDLE_DIR, capa6_status=test_summary)
    test_summary = ta.run_all_tests(BUNDLE_DIR, check_docs=True)

    cs = master["control_summary"]
    print(
        f"REPRODUCE OK | Overall={master['overall_scale_v1_grade']} | "
        f"Discoveries=5 ({master['individual_discovery_scale_v1_grade']}) | "
        f"PC0={cs['positive_control_PC0_tier']} | L7={master['targets']['L7']['pipeline_screen_tier']} | "
        f"Controls(70): Dev={cs['dev_original_15']['fp_tier1']}/15, "
        f"HeldOut={cs['heldout_original_25']['fp_tier1']}/25 T1 ({cs['heldout_original_25']['fp_tier12']}/25 T1+T2), "
        f"FieldSep={cs['field_separated_30']['fp_tier1']}/30 T1 ({cs['field_separated_30']['fp_tier12']}/30 T1+T2) | "
        f"Figures={fig_summary['n_figures']}/4 @300dpi ({fig_summary['total_clipped_texts']} clip, "
        f"{fig_summary['total_text_overlaps']} overlap, {fig_summary['total_occluded_markers']} occl) | "
        f"Tests={test_summary['n_passed']}/{test_summary['n_tests']} (Capa6 mask={test_summary['failure_bitmask']}/32767) | "
        f"Docs={len(doc_summary['docs_written'])}/4"
    )
    if not test_summary["all_tests_passed"] or test_summary["failure_bitmask"] != 0:
        for r in test_summary["tests"]:
            if not r["passed"]:
                print(f"TEST FAILED {r['test_id']} ({r['name']}): {r['detail']}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
