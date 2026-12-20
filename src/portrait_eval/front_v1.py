"""FrontCamera V1 — local, no GPU or review service required."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .v1_input import from_folders, from_records
from .v1_review import Boxes, Reveal, Review, Swap, Vote, blinded, edit, mark_exposure, record
from .v1_workflow import collect, encode, publish


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def create_app(directory: Path, raw_root: Path | None = None) -> FastAPI:
    out = directory.resolve()
    state = out / "run.json"
    config = load(out / "sources.json")
    if raw_root is not None:
        config["root"] = str(raw_root.resolve())
    elif not Path(config["root"]).is_absolute():
        config["root"] = str((out / config["root"]).resolve())
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )
    lock = Lock()

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method == "POST" and (
            request.headers.get("content-type", "").split(";")[0] != "application/json"
            or (origin and origin != str(request.base_url).rstrip("/"))
        ):
            return JSONResponse({"detail": "请在本机页面提交"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    def active(run: dict) -> dict:
        return {k: v for k, v in run.items() if k not in {"history", "exposures"}}

    @app.get("/")
    def workstation():
        return FileResponse(Path(__file__).parent / "static" / "front_v1.html")

    @app.get("/report")
    def report():
        return FileResponse(out / "report.html", media_type="text/html")

    @app.get("/api/run")
    def snapshot():
        return active(load(state))

    @app.get("/api/blind")
    def anonymous():
        return blinded(load(state), config["seed"])[0]

    def serve_file(relative: str):
        path = (out / relative).resolve()
        if (
            not path.is_relative_to(out / "media")
            or path.suffix not in {".jpg", ".png"}
            or not path.is_file()
        ):
            raise HTTPException(404)
        return FileResponse(path)

    @app.get("/blindmedia/{token}")
    def anonymous_media(token: str):
        mapping = blinded(load(state), config["seed"])[1]
        return serve_file(mapping.get("blindmedia/" + token, ""))

    @app.get("/media/{folder}/{name}")
    def media(folder: str, name: str):
        relative = f"media/{folder}/{name}"
        for scene in load(state)["scenes"]:
            for slot in scene["slots"]:
                if relative == slot.get("preview") or any(
                    relative == f["crop"] for f in slot["faces"]
                ):
                    return serve_file(relative)
        raise HTTPException(404)

    def update(patch: Boxes | Swap | Vote | Review | Reveal):
        with lock:
            run = load(state)
            try:
                if isinstance(patch, Reveal):
                    mark_exposure(run, patch)
                elif isinstance(patch, (Boxes, Swap)):
                    edit(run, patch, config, out)
                else:
                    record(run, patch, config["seed"])
                publish(run, out)
            except ValueError as ex:
                raise HTTPException(400, detail=str(ex)) from ex
            except RuntimeError as ex:
                raise HTTPException(409, detail=str(ex)) from ex
            return {"saved": True} if isinstance(patch, (Vote, Reveal)) else active(run)

    @app.post("/api/boxes")
    def boxes(patch: Boxes):
        return update(patch)

    @app.post("/api/swap")
    def swap(patch: Swap):
        return update(patch)

    @app.post("/api/blind")
    def vote(patch: Vote):
        return update(patch)

    @app.post("/api/reveal")
    def reveal(patch: Reveal):
        return update(patch)

    @app.post("/api/review")
    def review(patch: Review):
        return update(patch)

    return app


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="command", required=True)
    batch = subs.add_parser("evaluate", help="测量、比较并生成独立报告")
    batch.add_argument("--root", type=Path, required=True, help="包含设备子目录的原片根目录")
    batch.add_argument(
        "--records", type=Path, help="Camera0717 记录 ZIP，仅导入配对、图像校验和区域"
    )
    batch.add_argument("--scenes", help="S01,S08,S23")
    batch.add_argument("--pair", nargs=2, metavar=("REFERENCE", "TARGET"), help="主对照设备目录名")
    batch.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    batch.add_argument("--out", type=Path, required=True)
    server = subs.add_parser("serve", help="启动本地工作台")
    server.add_argument("--run", type=Path, required=True)
    server.add_argument("--port", type=int, default=8151)
    verify = subs.add_parser("verify", help="核验快照、区域、对照和报告")
    verify.add_argument("--run", type=Path, required=True)
    for command in (server, verify):
        command.add_argument(
            "--root", type=Path, help="移动项目后，指定用于原片复核或重画的设备目录根路径"
        )
    args = cli.parse_args(argv)
    if args.command == "serve":
        import uvicorn

        uvicorn.run(create_app(args.run, args.root), host="127.0.0.1", port=args.port)
    elif args.command == "verify":
        from .v1_verify import verify_run

        print(encode(verify_run(args.run, args.root)))
    else:
        ids = [s.strip() for s in args.scenes.split(",")] if args.scenes else None
        data = from_records(args.records, ids) if args.records else from_folders(args.root)
        if ids and not args.records:
            groups = {s["id"]: s for s in data["scenes"]}
            if len(set(ids)) != len(ids) or not set(ids) <= groups.keys():
                cli.error("场景编号重复或不存在")
            data["scenes"] = [groups[s] for s in ids]
        if args.pair:
            if len(set(args.pair)) != 2 or not set(args.pair) <= set(data["devices"]):
                cli.error("主对照应为两台不同的现有设备")
            data["devices"] = args.pair + [d for d in data["devices"] if d not in args.pair]
            for scene in data["scenes"]:
                scene["slots"].sort(key=lambda s: data["devices"].index(s["device"]))
        run = collect(data, args.root, args.out, args.workers)
        publish(run, args.out, initial=True)
        print(run["summary"]["headline"])
        print(args.out / "report.html")


if __name__ == "__main__":
    main()
