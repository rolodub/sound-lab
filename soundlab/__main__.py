"""python -m soundlab inventory --root DIR [--root DIR ...] --catalog FILE
python -m soundlab report --catalog FILE
python -m soundlab checksum --root DIR [--root DIR ...] --catalog FILE   (full BLAKE2b)
python -m soundlab pmf2wav IN.pmf OUT.wav   (Pyramix media to WAV, same rate, bits and tracks)
python -m soundlab registry-import --db FILE --catalog FILE [--verify FILE]   (decision 0016, once)
python -m soundlab rescan --db FILE --storage NAME --root DIR [--root DIR ...]
python -m soundlab propose-ucs --db FILE [--report CSV]   (UCS proposals per folder, decision 0016 step 2)
python -m soundlab review --db FILE --library DIR [--port 8795]   (review screen, FR/EN)
python -m soundlab registry-status --db FILE
python -m soundlab embed-bench --db FILE --library DIR --proxies DIR --lancedb DIR --out DIR   (phase 3 model benchmark, GPU)"""
import argparse
import logging
import sys

from . import checksum, inventory, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m soundlab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    inv = sub.add_parser("inventory", help="read-only inventory of shares into the catalog")
    inv.add_argument("--root", action="append", required=True, help="a mounted share (repeatable)")
    inv.add_argument("--catalog", required=True)
    inv.add_argument("--workers", type=int, default=8)
    rep = sub.add_parser("report", help="Markdown report from the catalog")
    rep.add_argument("--catalog", required=True)
    rep.add_argument("--top", type=int, default=25)
    ck = sub.add_parser("checksum", help="full-content fingerprint of every catalogued file (slow, resumable)")
    ck.add_argument("--root", action="append", required=True)
    ck.add_argument("--catalog", required=True)
    ck.add_argument("--workers", type=int, default=2)
    vf = sub.add_parser("verify", help="re-hash the NEW copy and compare with the catalog fingerprints (NAS migration)")
    vf.add_argument("--root", action="append", required=True, help="a share of the new NAS, named like the old one")
    vf.add_argument("--catalog", required=True)
    vf.add_argument("--db", required=True, help="results (SQLite, separate from the catalog)")
    vf.add_argument("--problems", help="CSV of every file that is not identical")
    vf.add_argument("--renamed", help="CSV old name -> new name of the files found identical under another name")
    vf.add_argument("--workers", type=int, default=4)
    pw = sub.add_parser("pmf2wav", help="convert a Pyramix .pmf to WAV (the original is only read)")
    pw.add_argument("src")
    pw.add_argument("dst")
    ri = sub.add_parser("registry-import", help="seed the asset registry from the catalog and the migration proof")
    ri.add_argument("--db", required=True)
    ri.add_argument("--catalog", required=True)
    ri.add_argument("--verify", help="migration proof (verify.sqlite)")
    rs = sub.add_parser("rescan", help="record moves, new and missing files of one storage in the registry")
    rs.add_argument("--db", required=True)
    rs.add_argument("--storage", required=True, help="e.g. truenas")
    rs.add_argument("--root", action="append", required=True)
    rs.add_argument("--workers", type=int, default=4)
    pu = sub.add_parser("propose-ucs", help="propose folder roles, kinds of sound and UCS CatIDs (labels 'proposed')")
    pu.add_argument("--db", required=True)
    pu.add_argument("--storage", default="truenas")
    pu.add_argument("--report", help="CSV, one row per folder")
    rv = sub.add_parser("review", help="web screen to accept or correct the proposals (REVIEW_PASSWORD in the environment)")
    rv.add_argument("--db", required=True)
    rv.add_argument("--library", required=True, help="where the storage's shares are mounted (read-only)")
    rv.add_argument("--port", type=int, default=8795)
    rv.add_argument("--proxies", default="/proxies", help="where the proxies are (read-only here)")
    wk = sub.add_parser("worker", help="event dispatcher + media job workers (proxies), forever")
    wk.add_argument("--db", required=True)
    wk.add_argument("--library", required=True)
    wk.add_argument("--proxies", required=True)
    wk.add_argument("--threads", type=int, default=2)
    js = sub.add_parser("jobs", help="counts of jobs by kind and state")
    js.add_argument("--db", required=True)
    eb = sub.add_parser("embed-bench", help="audio embedding benchmark: sample, embed per model, LanceDB, neighbours (GPU)")
    eb.add_argument("--db", required=True)
    eb.add_argument("--library", required=True)
    eb.add_argument("--proxies", required=True)
    eb.add_argument("--lancedb", required=True, help="LanceDB folder (rebuildable)")
    eb.add_argument("--out", required=True, help="folder of the reports (embed-latest.json is what /bench shows)")
    eb.add_argument("--models", help="comma-separated keys of embed.MODELS (default: all)")
    eb.add_argument("--corpus", type=int, default=4000)
    eb.add_argument("--queries", type=int, default=200)
    eb.add_argument("--device", default="cuda")
    st = sub.add_parser("registry-status", help="counts of assets, instances, events, labels")
    st.add_argument("--db", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    if a.cmd == "inventory":
        totals = inventory.run(a.root, a.catalog, workers=a.workers)
        logging.info("done: %s", totals)
    elif a.cmd == "checksum":
        logging.info("done: %s", checksum.run(a.root, a.catalog, workers=a.workers))
    elif a.cmd == "verify":
        from . import verify
        logging.info("done: %s", verify.run(a.root, a.catalog, a.db, workers=a.workers))
        if a.problems:
            logging.info("%d files not identical, listed in %s", verify.export_problems(a.db, a.problems), a.problems)
        if a.renamed:
            logging.info("%d files identical under another name, listed in %s", verify.export_renamed(a.db, a.renamed),
                         a.renamed)
    elif a.cmd == "review":
        from . import review
        review.serve(a.db, a.library, a.port, proxies_root=a.proxies)
    elif a.cmd == "worker":
        from . import jobs
        jobs.serve(a.db, a.library, a.proxies, threads=a.threads)
    elif a.cmd == "embed-bench":
        from . import embed
        logging.info("report: %s", embed.run(a.db, a.library, a.proxies, a.lancedb, a.out,
                                             a.models.split(",") if a.models else None, a.corpus, a.queries, a.device))
    elif a.cmd == "jobs":
        from . import jobs
        import json
        print(json.dumps(jobs.stats(a.db), indent=1))
    elif a.cmd == "propose-ucs":
        from . import registry
        logging.info("done: %s", registry.propose_ucs(a.db, a.storage, a.report))
    elif a.cmd in ("registry-import", "rescan", "registry-status"):
        from . import registry
        if a.cmd == "registry-import":
            logging.info("done: %s", registry.import_existing(a.db, a.catalog, a.verify))
        elif a.cmd == "rescan":
            logging.info("done: %s", registry.rescan(a.db, a.storage, a.root, workers=a.workers))
        else:
            import json
            print(json.dumps(registry.status(a.db), indent=1, ensure_ascii=False))
    elif a.cmd == "pmf2wav":
        from .pyramix import to_wav
        info = to_wav(a.src, a.dst)
        logging.info("written %s: %s", a.dst, info)
    else:
        print(report.build(a.catalog, a.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
