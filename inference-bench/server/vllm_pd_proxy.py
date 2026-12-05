"""OpenAI-compatible front end for vLLM prefill/decode disaggregation over the NixlConnector.

Each /v1/completions or /v1/chat/completions request runs twice:
  1. on a prefill instance, with max_tokens = 1, no streaming, and
     kv_transfer_params = {"do_remote_decode": true}: the instance prefills the prompt, keeps the
     KV / Mamba state for a remote reader, and returns its location in the response's
     kv_transfer_params;
  2. on a decode instance, unchanged except for those kv_transfer_params: the instance pulls the
     state over NIXL and generates. Its response (streamed or not) goes back to the client.
Instances are picked round-robin. Every other path (/v1/models, /health, /metrics, /tokenize,
/start_profile, ...) is forwarded to the first decode instance.

    python3 inference-bench/server/vllm_pd_proxy.py --port 5000 \\
        --prefill localhost:8100 --decode localhost:8200
"""

import argparse
import copy
import itertools
import json
import uuid

import aiohttp
from aiohttp import web

# Prefill responses come back after one token; decode streams can run for hours.
TIMEOUT = aiohttp.ClientTimeout(total=6 * 60 * 60)
HOP_BY_HOP = {"content-length", "transfer-encoding", "connection", "content-encoding", "host"}


def prefill_body(body):
    """The prefill pass: one token, no streaming, and the request to hold its state for decode."""
    body = copy.deepcopy(body)
    body["max_tokens"] = 1
    if "max_completion_tokens" in body:
        body["max_completion_tokens"] = 1
    body.pop("min_tokens", None)
    body["stream"] = False
    body.pop("stream_options", None)
    body["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    return body


class Proxy:
    def __init__(self, prefill, decode):
        self.prefill = itertools.cycle(prefill)
        self.decode = itertools.cycle(decode)
        self.default_decode = decode[0]
        self.session = None

    async def start(self, _app):
        self.session = aiohttp.ClientSession(timeout=TIMEOUT)

    async def stop(self, _app):
        await self.session.close()

    async def generate(self, request):
        body = await request.json()
        # One id for both passes, so the two instances' logs line up.
        headers = {"X-Request-Id": request.headers.get("X-Request-Id", uuid.uuid4().hex)}
        prefill = next(self.prefill)
        async with self.session.post(
            f"http://{prefill}{request.path}", json=prefill_body(body), headers=headers
        ) as resp:
            if resp.status != 200:
                return web.Response(status=resp.status, body=await resp.read(),
                                    content_type="application/json")
            kv_params = (await resp.json()).get("kv_transfer_params")
        if not kv_params:
            return web.json_response(
                {"error": "prefill instance returned no kv_transfer_params "
                          "(is it running with the NixlConnector?)"}, status=502)
        body["kv_transfer_params"] = kv_params
        return await self.forward(request, next(self.decode), json.dumps(body).encode(), headers)

    async def forward(self, request, instance, data=None, headers=None):
        """Send the request to `instance` and relay its response, streaming it as it arrives."""
        if data is None:
            data = await request.read()
        out_headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
        out_headers.update(headers or {})
        async with self.session.request(
            request.method, f"http://{instance}{request.path_qs}", data=data, headers=out_headers
        ) as resp:
            reply = web.StreamResponse(
                status=resp.status,
                headers={k: v for k, v in resp.headers.items() if k.lower() not in HOP_BY_HOP},
            )
            await reply.prepare(request)
            async for chunk in resp.content.iter_any():
                await reply.write(chunk)
            await reply.write_eof()
            return reply

    async def passthrough(self, request):
        return await self.forward(request, self.default_decode)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--prefill", nargs="+", required=True, help="host:port of each prefill instance")
    ap.add_argument("--decode", nargs="+", required=True, help="host:port of each decode instance")
    args = ap.parse_args()

    proxy = Proxy(args.prefill, args.decode)
    app = web.Application(client_max_size=1 << 30)
    app.on_startup.append(proxy.start)
    app.on_cleanup.append(proxy.stop)
    app.router.add_post("/v1/completions", proxy.generate)
    app.router.add_post("/v1/chat/completions", proxy.generate)
    app.router.add_route("*", "/{tail:.*}", proxy.passthrough)
    print(f"PD proxy on :{args.port}: prefill {args.prefill}, decode {args.decode}", flush=True)
    web.run_app(app, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
